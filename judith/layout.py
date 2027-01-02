"""The parts of Judith that need no deep-learning framework: question options, the packed input layout,
calibration, answers and the public predict calls. A backend (PyTorch in core.py, ONNX Runtime in onnx_backend.py)
supplies the tokenizer, the window size and _forward(built, types) -> logits per state per question per option.

Two model formats (judith.json, "format_version"). In both, the options of a question share positions and cannot see
each other, and neither can the questions of a call, so their order does not matter. The text sees all of them, though, and
every question reads the text: what else is asked changes an answer a little. With separate=True the text is read once
per question.
  1  [CLS] type question: text  [MASK] option ... [SEP]  state [SEP]
     An option's score comes from the mean of its tokens. Texts up to 2,048 tokens; longer ones in windows.
  2  [BOS] [Q] text  [O] option ... [SEP_SCHEMA]  [SEG_user] state [EOS]
     An option's score comes from its marker, compared with the question's marker and the state (the readout of
     vela3.1-fast). Texts up to 16,384 tokens are read in one piece."""
import json
from typing import Any, Dict, List, Union

import numpy as np

TYPE = {"choice": 0, "noul": 1, "score": 2}
FORMATS = (1, 2)
BATCH_TOKENS = 16_384
SHORT = 150       # tokens of text up to which, on a GPU, each question reads the text on its own unless told otherwise


def _lsm(z):
    return z - np.log(np.exp(z - z.max()).sum()) - z.max()


def _softmax(z, t):
    z = np.asarray(z, float) / t
    e = np.exp(z - z.max())
    return e / e.sum()


def _options(q):
    """(keys, texts) of a question's options; a ValueError says what is wrong with the question."""
    if not isinstance(q, dict):
        raise ValueError(f'a question is a dict such as {{"type": "noul", "instructions": "..."}}, not {q!r}')
    crit, kind = q.get("criteria"), q.get("type")
    if kind not in TYPE:
        raise ValueError(f"unknown question type {kind!r}; use choice, noul or score")
    if kind == "choice":
        if isinstance(crit, (list, tuple)):             # options without descriptions
            if len({str(k) for k in crit}) < len(crit):
                raise ValueError("a choice question names an option twice")
            crit = {k: "" for k in crit}
        if not crit or not isinstance(crit, dict) or any(k is None or not str(k).strip() for k in crit):
            raise ValueError("a choice question needs criteria: {option: description}, or a list of options")
        return list(crit), [f"{k}: {v}" if v else str(k) for k, v in crit.items()]
    if kind == "noul":
        if crit and not (isinstance(crit, dict) and {"false", "true"} <= set(crit)):
            raise ValueError('a yes/no question takes criteria for both answers, {"false": "...", "true": "..."}, or none')
        return ["false", "true"], ([f"false: {crit['false']}", f"true: {crit['true']}"] if crit else ["false", "true"])
    if not crit or not isinstance(crit, (list, tuple)):
        raise ValueError("a score question needs criteria: a list of level descriptions")
    return [str(i) for i in range(len(crit))], [f"level {i} of {len(crit) - 1}: {c}" for i, c in enumerate(crit)]


def _text(state):
    """The state as the model reads it."""
    if state is None:
        raise ValueError("there is no text: the state is None")
    if isinstance(state, str):
        return state
    try:
        return json.dumps(state, ensure_ascii=False)
    except TypeError as e:
        raise ValueError(f"the state must be a string or JSON data: {e}") from None


def _blank(state):
    """Whether a state has nothing to read: no text, only spaces, or fields that are all empty."""
    if isinstance(state, str):
        return not state.strip()
    if isinstance(state, dict):
        state = list(state.values())
    return state is None or isinstance(state, (list, tuple)) and all(map(_blank, state))


def batch_layout(built, pad_id):
    """The packed sequences as padded arrays [batch, length]: ids, position ids, option number (0 = none), question
    slot (-1 = state), and the lengths."""
    n, B = max(len(b[0]) for b in built), len(built)
    ids = np.full((B, n), pad_id, dtype=np.int64)
    pos, opt, qs = np.zeros((B, n), np.int64), np.zeros((B, n), np.int64), np.full((B, n), -1, np.int64)
    for i, b in enumerate(built):
        m = len(b[0])
        ids[i, :m], (pos[i, :m], opt[i, :m], qs[i, :m]) = b[0], b[2]
    return ids, pos, opt, qs, np.array([len(b[0]) for b in built])


def encoder_inputs(built, pad_id, window):
    """Batch the packed sequences: ids, position ids, and the two attention masks (bool [B, 1, n, n]): options of
    one question do not see each other, and a question's block (its text and options) does not see the other questions'
    blocks. Blocks share positions, so without that wall two yes/no questions of equal length are indistinguishable.
    The sliding mask also keeps |position distance| <= window. Only the questions, which come first, are restricted
    among each other, so the pairwise rule is worked out for that part alone (a long state would make it gigabytes)."""
    ids, pos, opt, qs, length = batch_layout(built, pad_id)
    n = ids.shape[1]
    h = int(np.flatnonzero((qs >= 0).any(0))[-1]) + 1
    full = np.repeat((np.arange(n)[None] < length[:, None])[:, None, :], n, axis=1)
    q, o = qs[:, :h].astype(np.int16), opt[:, :h].astype(np.int32)
    qa, qb, oa, ob = q[:, :, None], q[:, None, :], o[:, :, None], o[:, None, :]
    full[:, :h, :h] &= (qa < 0) | (qb < 0) | ((qa == qb) & ((oa == 0) | (ob == 0) | (oa == ob)))
    p = pos.astype(np.int16 if n < 32_000 else np.int32)
    near = np.abs(p[:, :, None] - p[:, None, :]) <= window
    near &= full
    return ids, pos, full[:, None], near[:, None]


def split_logits(z, built):
    """Flat option logits back to [state][question] -> array."""
    out, k = [], 0
    for b in built:
        per = []
        for d_spans in b[1]:
            per.append(np.asarray(z[k:k + len(d_spans)]))
            k += len(d_spans)
        out.append(per)
    return out


def split_vectors(text, question, option, built):
    """[state][question] -> (vector of the text, of the question's marker, [options, size] of the options' markers)."""
    out, q, k = [], 0, 0
    for b, x in enumerate(built):
        per = []
        for spans in x[1]:
            per.append((text[b], question[q], option[k:k + len(spans)]))
            q, k = q + 1, k + len(spans)
        out.append(per)
    return out


class Base:
    """Shared by every backend. Subclasses set self.tok, self._window and implement _forward."""

    def _init_common(self, cfg):
        if cfg.get("format_version") not in FORMATS:
            raise ValueError(f"model folder has format {cfg.get('format_version')}, this package reads {FORMATS}")
        self.cfg, self.format = cfg, cfg["format_version"]
        self.max_len = cfg["max_len"]
        self.temps, self.alpha = cfg["temperatures"], cfg.get("calibration_strength", {})
        self._cache, self._null = {}, {}

    # ------------------------------------------------------------------ input layout
    def _toks(self, text):
        if text not in self._cache:
            if len(self._cache) > 50_000:
                self._cache.clear()
            self._cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self._cache[text]

    def _build2(self, rows, state_ids):
        """Format 2. Returns ids, option spans, layout, dropped state tokens, question marker positions, state span."""
        m, tok = self.cfg["markers"], self.tok
        ids, pos, opt, qslot = [tok.bos_token_id], [0], [0], [-1]
        spans, qmarks, end, next_opt = [], [], 1, 1

        def add(tokens, start, option, question):
            ids.extend(tokens)
            pos.extend(range(start, start + len(tokens)))
            opt.extend([option] * len(tokens))
            qslot.extend([question] * len(tokens))
        for qi, r in enumerate(rows):
            text = [m["[Q]"]] + self._toks(r["ins"])
            qmarks.append(len(ids))
            add(text, 1, 0, qi)
            s, start, longest = [None] * len(r["options"]), 1 + len(text), 0
            order = range(len(s))
            if r["type"] == "choice" and self.cfg.get("sort_options"):      # rounding in lite models: same input for any order
                order = sorted(order, key=r["options"].__getitem__)
            for i in order:
                o = r["options"][i]
                if r["type"] == "noul":            # this format says no / yes
                    name = o.split(":", 1)[0]
                    o = {"false": "no", "true": "yes"}[name] + o[len(name):]
                t = [m["[O]"]] + self._toks(o)
                s[i] = (len(ids), len(ids) + len(t))
                add(t, start, next_opt, qi)
                longest = max(longest, len(t))
                next_opt += 1
            add([m["[SEP_SCHEMA]"]], start + longest, 0, qi)
            spans.append(s)
            end = max(end, start + longest + 1)
        room = self.max_len - len(ids) - 2
        if room <= 64:
            raise ValueError("the questions alone fill the context window; ask fewer at once")
        s0 = len(ids)
        add([m["[SEG_user]"]] + list(state_ids[:room]) + [tok.eos_token_id], end, 0, -1)
        layout = (np.asarray(pos), np.asarray(opt), np.asarray(qslot))
        return np.asarray(ids), spans, layout, max(0, len(state_ids) - room), qmarks, (s0, len(ids) - 1)

    def _build(self, rows, state_ids, q_order, opt_orders):
        """Same layout as training (packed_train.py --qparallel): question blocks share positions, options of a
        question share positions, the state follows the longest block. The third layout array is the question a token
        belongs to, -1 for [CLS] and the state."""
        if self.format == 2:
            return self._build2(rows, state_ids)
        tok = self.tok
        ids, pos, opt, qslot = [tok.cls_token_id], [0], [0], [-1]
        p, next_opt, block_start, block_end = 1, 1, 1, 1
        spans = [None] * len(rows)

        def add(tokens, option=0, question=-1, positions=None):
            nonlocal p
            ids.extend(tokens)
            opt.extend([option] * len(tokens))
            qslot.extend([question] * len(tokens))
            if positions is None:
                pos.extend(range(p, p + len(tokens)))
                p += len(tokens)
            else:
                pos.extend(positions)

        for qi in q_order:
            r = rows[qi]
            p = block_start
            add(self._toks(f"{r['type']} question: {r['ins']}"), question=qi)
            s = [None] * len(r["options"])
            start_pos, longest = p, 0
            for oi in opt_orders[qi]:
                t = [tok.mask_token_id] + self._toks(" " + r["options"][oi])
                start = len(ids)
                add(t, next_opt, qi, range(start_pos, start_pos + len(t)))
                longest = max(longest, len(t))
                next_opt += 1
                s[oi] = (start, len(ids))
            p = start_pos + longest
            add([tok.sep_token_id], question=qi)
            spans[qi] = s
            block_end = max(block_end, p)
        p = block_end
        room = self.max_len - len(ids) - 1
        if room <= 64:
            raise ValueError("the questions alone fill the context window; ask fewer at once")
        add(state_ids[:room] + [tok.sep_token_id])
        layout = (np.asarray(pos), np.asarray(opt), np.asarray(qslot))
        return np.asarray(ids), spans, layout, max(0, len(state_ids) - room)

    def _batches(self, states, batch_size, size=len):
        """Runs of at most batch_size states; format 2 reads long texts whole, so its batches also stay within
        BATCH_TOKENS padded tokens (a single text may be longer)."""
        part, longest = [], 0
        for s in states:
            longest = max(longest, size(s))
            if part and (len(part) == batch_size or self.format == 2 and longest * (len(part) + 1) > BATCH_TOKENS):
                yield part
                part, longest = [], size(s)
            part.append(s)
        if part:
            yield part

    def _raw(self, rows, states, batch_size, two_orders=True, vectors=None, separate=False):
        """Logits per state per question, averaged over the given and the reversed order (or the given order only).
        states: texts, or lists of token ids (used by predict_long). vectors: see _forward. separate: each question
        reads the text on its own; True, False or a list with one of them per state."""
        if isinstance(separate, list):
            if len(set(separate)) > 1:
                res, dropped, vecs = ([None] * len(states) for _ in range(3))
                for way in (False, True):
                    at, v = [i for i, x in enumerate(separate) if x == way], None if vectors is None else []
                    for k, i in enumerate(at):
                        if not k:
                            z, d = self._raw(rows, [states[i] for i in at], batch_size, two_orders, v, way)
                        res[i], dropped[i], vecs[i] = z[k], d[k], v[k] if v else None
                if vectors is not None:
                    vectors += vecs
                return res, dropped
            separate = separate[0] if separate else False
        if separate and len(rows) > 1:
            return self._raw_separate(rows, states, batch_size, two_orders, vectors)
        n, two_orders = len(rows), two_orders and self.format == 1
        given = (list(range(n)), [list(range(len(r["options"]))) for r in rows])
        rev = (given[0][::-1], [o[::-1] for o in given[1]])
        types = [TYPE[r["type"]] for r in rows]
        res, dropped = [], []
        states = [t if isinstance(t, list) else self._toks(t) for t in states]
        for part in self._batches(states, batch_size):
            acc = None
            for q_order, o_orders in ((given, rev) if two_orders else (given,)):
                built = [self._build(rows, s, q_order, o_orders) for s in part]
                z = self._forward(built, [types] * len(built), **({} if vectors is None else {"vectors": vectors}))
                acc = z if acc is None else [[a + b for a, b in zip(x, y)] for x, y in zip(acc, z)]
            k = 2 if two_orders else 1
            res += [[a / k for a in x] for x in acc]
            dropped += [b[3] for b in built]
        return res, dropped

    def _raw_separate(self, rows, states, batch_size, two_orders, vectors):
        """_raw with one sequence per text and question; they share batches."""
        states = [t if isinstance(t, list) else self._toks(t) for t in states]
        res, dropped, vecs = [[] for _ in states], [0] * len(states), [[] for _ in states]
        orders = (False, True) if two_orders and self.format == 1 else (False,)
        todo = [(i, j) for i in range(len(states)) for j in range(len(rows))]
        for part in self._batches([(i, j, states[i]) for i, j in todo], max(batch_size, 16), lambda x: len(x[2])):
            z = [0.0] * len(part)
            for turned in orders:
                built = [self._build([rows[j]], s, [0], [list(range(len(rows[j]["options"])))[::-1 if turned else 1]])
                         for _, j, s in part]
                v = [] if vectors is not None else None
                out = self._forward(built, [[TYPE[rows[j]["type"]]] for _, j, _ in part], **({} if v is None else {"vectors": v}))
                z = [a + b[0] / len(orders) for a, b in zip(z, out)]
            for k, (i, _, _) in enumerate(part):
                res[i].append(z[k])
                dropped[i] = max(dropped[i], built[k][3])
                if v is not None:
                    vecs[i] += v[k]
        if vectors is not None:
            vectors += vecs
        return res, dropped

    @staticmethod
    def _prepare(questions):
        if not isinstance(questions, dict):
            raise ValueError("questions are a dict {name: question}")
        qids, rows, keys = list(questions), [], []
        for qid in qids:
            q = questions[qid]
            try:
                k, opts = _options(q)
                ins = q.get("instructions")
                if not isinstance(ins, str) or not ins.strip():
                    raise ValueError('"instructions" are missing: the question in words')
            except ValueError as e:
                raise ValueError(f"question {qid!r}: {e}") from None
            rows.append({"type": q["type"], "ins": ins, "options": opts})
            keys.append(k)
        return qids, rows, keys

    def _way(self, separate, thresholds, heads, rows, sizes):
        """For texts of these sizes: does each question read the text on its own? If the caller does not say (None): as the
        cutoffs or heads were made, else for short texts on a GPU, where it takes hardly any longer."""
        if separate is None and isinstance(thresholds, dict) and "questions" in thresholds:
            separate = bool(thresholds.get("separate"))
        if separate is None and heads is not None:
            separate = heads.separate
        if separate is None and isinstance(thresholds, dict):
            separate = False
        if separate is None:
            return [len(rows) > 1 and self.format == 2 and str(self.device).startswith("cuda") and n <= SHORT for n in sizes]
        return [bool(separate) and len(rows) > 1] * len(sizes)

    def _null_logits(self, rows, calibrate, separate=False):
        if not calibrate or not any(self.alpha.get(r["type"], 0) for r in rows):
            return None
        sig = json.dumps([rows, separate], sort_keys=True)
        if sig not in self._null:
            self._null[sig] = self._raw(rows, [self.cfg.get("null_state", "N/A")], 1, separate=separate)[0][0]  # both orders, cached
        return self._null[sig]

    def _probs(self, zs, rows, null, calibrate, n_state=0):
        """Probabilities per question. n_state: tokens of state read (format 2 shifts yes/no by the text's length)."""
        out = []
        for j, r in enumerate(rows):
            z = np.asarray(zs[j], float)
            if null is not None:
                z = z - self.alpha.get(r["type"], 0.0) * _lsm(np.asarray(null[j], float))
            t = self.temps[r["type"]] if calibrate else 1.0
            if calibrate and r["type"] == "choice":        # format 2: the temperature may depend on the number of options
                t *= (len(z) / 4) ** self.cfg.get("options_exponent", 0.0)
            if calibrate and r["type"] == "noul" and "yes_shift" in self.cfg:
                c = self.cfg["yes_shift"]      # full long-text shift from c["tokens"] on, none below a third of that
                a = min(1.0, max(0.0, (n_state - c["tokens"] / 3) / (c["tokens"] * 2 / 3)))
                z = z + t * np.array([0.0, (1 - a) * c["short"] + a * c["long"]])
            out.append(_softmax(z, t))
        return out

    @staticmethod
    def _answer(r, k, q, p, min_confidence):
        best = int(np.argmax(p))
        a = {"type": r["type"], "confidence": round(float(p[best]), 4)}
        if r["type"] == "noul":
            a.update(noul=round(float(p[1]), 4), answer=bool(best == 1))
        elif r["type"] == "choice":
            a.update(choice=k[best], probabilities={x: round(float(v), 4) for x, v in zip(k, p)})
        else:
            a.update(score=round(float(np.dot(np.arange(len(p)), p)), 4), level=best,
                     legend={str(i): c for i, c in enumerate(q["criteria"])},
                     probabilities={x: round(float(v), 4) for x, v in zip(k, p)})
        if min_confidence is not None:
            a["abstain"] = bool(p[best] < min_confidence)
        return a

    def _thresholds(self, thresholds, separate=None):
        if isinstance(thresholds, str):
            if thresholds != "default":
                raise ValueError('thresholds must be a dict, None or "default"')
            if not self.cfg.get("thresholds"):
                raise ValueError("this model folder ships no thresholds; fit them with model.fit_thresholds(...)")
            return self.cfg["thresholds"]
        if thresholds is not None and "questions" in thresholds and thresholds.get("model") != self._name():
            raise ValueError(f"these cutoffs were measured on {thresholds.get('model')}, this model is {self._name()}")
        if separate is not None and "questions" in (thresholds or ()) and bool(thresholds.get("separate")) != separate:
            raise ValueError(f"these cutoffs were measured with separate={not separate}: use the same here, or run the check again")
        return thresholds

    @staticmethod
    def _decide(state, answers, questions, thresholds, escalate):
        """Add "decision" (and "prediction_set") per answer; hand "escalate" (or, without thresholds, "abstain") answers to
        escalate()."""
        from .check import cutoffs_for
        from .decide import decision, for_type, prediction_set
        own = thresholds is not None and "questions" in thresholds          # from a check: one cutoff per question
        for qid, a in answers.items():
            th = cutoffs_for(thresholds, qid, questions[qid], a.get("fitted")) if own else for_type(thresholds, a["type"])
            if th is not None:
                a["decision"] = decision(a["confidence"], th)
                if "set" in th:
                    a["prediction_set"] = prediction_set(a, th["set"])
            hand_over = a.get("decision") == "escalate" if th is not None else a.get("abstain", False)
            if escalate is not None and hand_over:
                new = escalate(state, qid, questions[qid], dict(a))
                if new is not None:
                    answers[qid] = dict(new, escalated=True, judith_answer=a)
        return answers

    # ------------------------------------------------------------------ public API
    def predict_batch(self, states: List[Union[str, dict, list]], questions: Dict[str, Dict[str, Any]],
                      batch_size: int = 4, calibrate: bool = True, fast: bool = False,
                      min_confidence: float = None, thresholds=None, escalate=None, heads=None,
                      separate: bool = None) -> List[Dict[str, Any]]:
        """Answer the same questions for many states. Returns one result per state, in Laya's layout.

        fast=True (format 1 models) reads each state once (given order) instead of twice (given and reversed,
        averaged): about half the time; answers change on well under 1% of questions (measured on validation: 0.3%).
        Format 2 models always read once.
        min_confidence: answers below it get "abstain": True, so the caller can hand them to a person or a larger
        model (the answer itself is still given).
        thresholds: cutoffs from check or fit_thresholds (one dict, or one per question type; "default" = the model folder's
        own); each answer then gets "decision": "accept", "verify" or "escalate", and "prediction_set", the options it
        could still be.
        escalate: a function (state, question_id, question, answer) -> answer dict or None, called for answers whose
        decision is "escalate" (or, without thresholds, that abstain); its answer replaces Judith's, marked
        "escalated": True, with Judith's own kept under "judith_answer".
        heads: what model.fit learned from labelled examples; the questions it has a head for are answered with it and
        marked "fitted": True.
        separate: True: each question reads the text on its own, as if it were the only one. False: one pass for all; the
        questions cannot see each other, but the text sees them all, so they influence each other a little. None (default):
        True for texts of up to 150 tokens on a GPU, else False; with cutoffs or heads, the way they were made. Results read
        question by question have "separate": True in their usage.
        A state with nothing to read (empty, or only empty fields) gets the same probability for every option and
        "empty": True in its usage; None is an error."""
        given, thresholds = thresholds, self._thresholds(thresholds, separate)
        vectors, calibrate = self._heads(heads), calibrate or heads is not None
        if not questions:
            return [{"model": "judith", "answers": {}, "usage": {"input_tokens": 0}} for _ in states]
        qids, rows, keys = self._prepare(questions)
        texts = [_text(s) for s in states]
        way = self._way(separate, given, heads, rows, [len(self._toks(t)) for t in texts])
        logits, dropped = self._raw(rows, texts, batch_size, two_orders=not fast, vectors=vectors, separate=way)
        null = self._null_logits(rows, calibrate, bool(separate))
        out = []
        for i, (zs, drop, text, state) in enumerate(zip(logits, dropped, texts, states)):
            n_state = len(self._toks(text))
            ps, fitted = self._probs(zs, rows, null, calibrate, n_state - drop), ()
            empty = _blank(state)
            if empty:
                ps = [np.full(len(k), 1 / len(k)) for k in keys]
            elif heads is not None:
                ps, fitted = heads.apply(rows, ps, vectors[i])
            answers = {qid: self._answer(r, k, questions[qid], p, min_confidence)
                       for qid, r, k, p in zip(qids, rows, keys, ps)}
            for j in fitted:
                answers[qids[j]]["fitted"] = True
            if thresholds is not None or escalate is not None:
                answers = self._decide(state, answers, questions, thresholds, escalate)
            out.append({"model": "judith", "answers": answers,
                        "usage": {"state_tokens": n_state, "state_tokens_dropped": drop,
                                  "truncated": drop > 0, **({"empty": True} if empty else {}),
                                  **({"separate": True} if way[i] else {})}})
        return out

    def predict(self, state: Union[str, dict, list], questions: Dict[str, Dict[str, Any]],
                calibrate: bool = True, fast: bool = False, min_confidence: float = None, thresholds=None,
                escalate=None, heads=None, separate: bool = None) -> Dict[str, Any]:
        """Answer typed questions about one state: every question in one encoder pass (format 1 models: run in the
        given and the reversed order and averaged; fast=True: given order only). thresholds / escalate / heads /
        separate: see predict_batch."""
        return self.predict_batch([state], questions, batch_size=1, calibrate=calibrate, fast=fast, heads=heads, separate=separate,
                                  min_confidence=min_confidence, thresholds=thresholds, escalate=escalate)[0]

    def _long_noul(self, p):
        """[P(false), P(true)] for a whole document from its windows' P(true). The most confident window alone drifts
        up with the number of windows, so a model folder can carry "long_noul", a logistic map fitted on held-out long
        documents: max * (largest log-odds) + log_windows * log(windows) + mean * (mean log-odds) + bias."""
        cal, p = self.cfg.get("long_noul"), np.asarray(p, float)
        if not cal or len(p) == 1:
            return np.array([1 - p.max(), p.max()])
        z = np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(1 - p, 1e-6, 1))
        v = cal["max"] * z.max() + cal["log_windows"] * np.log(len(z)) + cal["mean"] * z.mean() + cal["bias"]
        yes = float(1 / (1 + np.exp(-v)))
        return np.array([1 - yes, yes])

    def predict_long(self, state: Union[str, dict, list], questions: Dict[str, Dict[str, Any]],
                     window: int = None, stride: int = None, aggregate: str = "auto", batch_size: int = 4,
                     calibrate: bool = True, fast: bool = False, min_confidence: float = None, thresholds=None,
                     escalate=None, heads=None, separate: bool = None) -> Dict[str, Any]:
        """Answer questions about a long state. A format 2 model reads up to its context (16,384 tokens) in one piece,
        so this is the same as predict until a text is longer than that. Otherwise the state is read in overlapping
        windows (shared batches) and the answers are combined per question.

        aggregate="auto": yes/no takes the window most sure it is true (the statement holds if any part supports
        it), corrected for the number of windows if the model folder has a fit for that ("long_noul"); choice and
        score take the single most confident window, so one decisive passage is not outvoted by the many neutral
        ones. aggregate="mean" averages the windows' probabilities instead.
        window (tokens of state per window) defaults to everything that fits for a format 2 model and to 512 (or less
        if the questions leave less room) for format 1, which was trained on texts of a few hundred tokens: one
        decisive sentence is diluted in a very long window (a phishing sentence hidden in a 5,000-token report:
        P(true) 0.90 with 512-token windows, 0.84 with 2,000; 0.09 for the report without it). stride defaults to
        3/4 of the window.
        Each answer carries "window": the deciding window's index and token range, and the window count. Except for
        yes/no with "long_noul", the deciding window's confidence is not calibrated for the whole document.
        thresholds / escalate / heads / separate: see predict_batch (escalate gets the whole state; heads answer per window)."""
        given, thresholds = thresholds, self._thresholds(thresholds, separate)
        vectors, calibrate = self._heads(heads), calibrate or heads is not None
        if aggregate not in ("auto", "mean"):
            raise ValueError('aggregate must be "auto" or "mean"')
        if not questions:
            return {"model": "judith", "answers": {}, "usage": {"input_tokens": 0}}
        qids, rows, keys = self._prepare(questions)
        if _blank(state) and state is not None:
            return self.predict(state, questions, calibrate, fast, min_confidence, thresholds, escalate, separate=separate)
        text = _text(state)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        n0 = len(rows)
        head = len(self._build(rows, [], list(range(n0)), [list(range(len(r["options"]))) for r in rows])[0])
        room = self.max_len - head - 1
        window = min(window or (room if self.format == 2 else 512), room)
        stride = stride or max(1, window * 3 // 4)
        starts = list(range(0, max(1, len(ids) - window + 1), stride))
        if starts[-1] + window < len(ids):
            starts.append(len(ids) - window)
        spans = [(s, min(len(ids), s + window)) for s in starts]
        way = self._way(separate, given, heads, rows, [len(ids)])[0]
        logits, _ = self._raw(rows, [ids[a:b] for a, b in spans], batch_size, two_orders=not fast, vectors=vectors,
                              separate=way)
        null = self._null_logits(rows, calibrate, way)
        per = [self._probs(zs, rows, null, calibrate, b - a) for zs, (a, b) in zip(logits, spans)]   # [window][question]
        fitted = ()
        if heads is not None:
            per, fitted = zip(*(heads.apply(rows, ps, v) for ps, v in zip(per, vectors)))
            fitted = fitted[0]
        answers = {}
        for j, (qid, r, k) in enumerate(zip(qids, rows, keys)):
            ps = np.array([w[j] for w in per])
            if aggregate == "mean":
                p, win = ps.mean(0), int(np.argmax(ps.max(1)))
            elif r["type"] == "noul":
                win = int(np.argmax(ps[:, 1]))
                p = self._long_noul(ps[:, 1]) if calibrate else ps[win]
            else:
                win = int(np.argmax(ps.max(1)))
                p = ps[win]
            a = self._answer(r, k, questions[qid], p, min_confidence)
            a["window"] = {"index": win, "token_start": spans[win][0], "token_end": spans[win][1],
                           "count": len(spans)}
            if j in fitted:
                a["fitted"] = True
            answers[qid] = a
        if thresholds is not None or escalate is not None:
            answers = self._decide(state, answers, questions, thresholds, escalate)
        return {"model": "judith", "answers": answers,
                "usage": {"state_tokens": len(ids), "windows": len(spans), "window_tokens": window,
                          "truncated": False, **({"separate": True} if way else {})}}

    def _heads(self, heads):
        """Checks that the heads belong to this model; returns the list the encoder's vectors go into (or None)."""
        if heads is None:
            return None
        if heads.model != self._name():
            raise ValueError(f"these heads were fitted on {heads.model}, this model is {self._name()}")
        return []

    def _name(self):
        return f"{self.cfg.get('name', 'judith')} {self.cfg.get('weights_sha256', '')[:12]}".strip()

    def fit(self, examples, batch_size: int = 8, min_examples: int = 20, separate: bool = False):
        """Learn from labelled examples in seconds, without training: a small head per question on top of this model's
        vectors, kept only where cross-validation shows it answers better than the model alone (see judith/fit.py).

        examples: [(state, questions, gold)] as for fit_thresholds; gold may leave questions out. From about 30 per
        question on it can help, a few hundred are better. Returns judith.fit.Heads: print it for the measured gain,
        pass it as heads= to the predict calls and to fit_thresholds, keep it with heads.save(path) and
        judith.load_heads(path). separate: as in the predict
        calls, which then ask the same way. Format 2 models only."""
        from .fit import Heads, order, signature
        if self.format == 1:
            raise ValueError("fit needs a format 2 model")
        groups, data = {}, {}
        for state, questions, gold in examples:
            text = _text(state)
            groups.setdefault(json.dumps(questions, ensure_ascii=False), (questions, []))[1].append((text, gold))
        for questions, items in groups.values():
            qids, rows, keys = self._prepare(questions)
            items.sort(key=lambda x: len(x[0]))                 # texts of similar length share a batch
            for a in range(0, len(items), 256):
                part, vectors = items[a:a + 256], []
                logits, dropped = self._raw(rows, [t for t, _ in part], batch_size, vectors=vectors, separate=separate)
                for (text, gold), zs, drop, vs in zip(part, logits, dropped, vectors):
                    ps = self._probs(zs, rows, None, True, len(self._toks(text)) - drop)
                    for qid, r, k, p, (text_v, question_v, option_v) in zip(qids, rows, keys, ps, vs):
                        if qid in gold:
                            o = order(r)
                            right = int(np.flatnonzero(o == self._right(r, k, gold[qid]))[0])
                            data.setdefault(signature(r), []).append((p[o], text_v, question_v, option_v[o], right))
        return Heads.fitted(self._name(), data, min_examples, separate)

    @staticmethod
    def _right(r, keys, gold):
        """Index of the right option: the option key for choice, True/False for noul, the level number for score."""
        if r["type"] == "noul" and isinstance(gold, (bool, np.bool_)):
            return int(gold)
        if r["type"] == "score" and not isinstance(gold, bool) and str(gold) in keys:
            return keys.index(str(gold))
        if r["type"] == "choice" and gold in keys:
            return keys.index(gold)
        raise ValueError(f"{gold!r} is not an answer to the {r['type']} question {r['ins']!r}")

    def check(self, examples, target_accuracy: float = 0.9, heads=None, learn: bool = False, batch_size: int = 4,
              separate: bool = None):
        """Test this model on your own labelled examples: how much of each question can run without a person, if the accepted
        answers should be right at least target_accuracy of the time on new texts (see judith/check.py).

        examples: [(state, questions, gold)] as for fit, a few hundred are best. heads: from fit, on other examples than these.
        learn=True learns from a random half of the examples and checks on the other half. Returns a Report: print it, pass
        report.thresholds as thresholds= to the predict calls (with learn=True also heads=report.heads), keep it with
        report.save(path) and judith.load_cutoffs(path). separate: as in the predict calls, which then
        ask the same way; by default as the heads were made, else one pass."""
        from .check import check
        return check(self, examples, target_accuracy, heads, learn, batch_size, separate)

    def fit_thresholds(self, examples, target_accuracy: float = 0.9, max_escalate_accuracy: float = 1 / 3,
                       fast: bool = False, batch_size: int = 4, heads=None,
                       coverage: float = 0.9, separate: bool = None) -> Dict[str, Dict[str, float]]:
        """Fit accept / escalate cutoffs per question type on labelled examples like your traffic, and the cutoff "set" of
        the prediction sets, which then hold the right answer in `coverage` of such cases. The accept cutoff just reaches the
        target on these examples, so on new texts it often falls a little short: check() is the careful way.

        examples: [(state, questions, gold)], gold = {question_id: right answer} (the option key for choice,
        True/False for noul, the level number for score). Returns {type: {"accept", "escalate", "set", "n", ...}}; pass
        it as thresholds= to predict. Types with fewer than 30 examples are left out (too few to fit)."""
        from .decide import fit_set, fit_thresholds
        conf, right, p_right = {}, {}, {}
        separate = bool(heads and heads.separate) if separate is None else separate
        for state, questions, gold in examples:
            out = self.predict_batch([state], questions, batch_size, fast=fast, heads=heads, separate=separate)[0]["answers"]
            for qid, g in gold.items():
                a = out[qid]
                got = a.get("choice", a.get("answer", a.get("level")))
                if a["type"] == "noul":
                    g = bool(g)
                elif a["type"] == "score":
                    g = int(g)
                p = (a["noul"] if g else 1 - a["noul"]) if a["type"] == "noul" else a["probabilities"][str(g)]
                p_right.setdefault(a["type"], []).append(p)
                conf.setdefault(a["type"], []).append(a["confidence"])
                right.setdefault(a["type"], []).append(got == g)
        return {t: {**fit_thresholds(conf[t], right[t], target_accuracy, max_escalate_accuracy),
                    "set": fit_set(p_right[t], coverage)} for t in conf if len(conf[t]) >= 30}

    def predict_audio(self, audio, questions, language: str = None, sampling_rate: int = None, listener=None, **kw) -> Dict[str, Any]:
        """Write down a recording (path, bytes or waveform), then predict_long on its words; adds "transcript". Raises
        audio.NoSpeech (a ValueError) if nothing is said. See judith/audio.py; needs judith[audio]."""
        from .audio import predict_audio
        return predict_audio(self, audio, questions, language, sampling_rate, listener, **kw)

    def predict_image(self, image, questions, look: bool = True, viewer=None, **kw) -> Dict[str, Any]:
        """Answer questions about a picture (path, bytes, PIL image or RGB array) from its text and, unless look=False, from what a
        small picture model sees in it; adds "picture". See judith/images.py; needs judith[images]."""
        from .images import predict_image
        return predict_image(self, image, questions, look, viewer, **kw)

    def predict_video(self, path, questions, look: bool = True, frames: int = 4, language: str = None, viewer=None, listener=None,
                      **kw) -> Dict[str, Any]:
        """Like predict_image for a video file: `frames` still pictures, their text and the speech; adds "video". Needs
        judith[images,audio] and ffmpeg."""
        from .images import predict_video
        return predict_video(self, path, questions, look, frames, language, viewer, listener, **kw)

    system_one = predict  # Laya's name for the same call
