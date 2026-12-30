"""The parts of Judith that need no deep-learning framework: question options, the packed input layout,
calibration, answers and the public predict calls. A backend (PyTorch in core.py, ONNX Runtime in onnx.py) supplies
the tokenizer, the window size and _forward(built, types) -> logits per state per question per option."""
import json
from typing import Any, Dict, List, Union

import numpy as np

TYPE = {"choice": 0, "noul": 1, "score": 2}
FORMAT_VERSION = 1


def _lsm(z):
    return z - np.log(np.exp(z - z.max()).sum()) - z.max()


def _softmax(z, t):
    z = np.asarray(z, float) / t
    e = np.exp(z - z.max())
    return e / e.sum()


def _options(q):
    crit, kind = q.get("criteria"), q["type"]
    if kind == "choice":
        if not crit:
            raise ValueError("a choice question needs criteria: {option: description}")
        keys = list(crit)
        return keys, [f"{k}: {v}" if v else k for k, v in crit.items()]
    if kind == "noul":
        keys = ["false", "true"]
        return keys, ([f"false: {crit['false']}", f"true: {crit['true']}"] if crit else ["false", "true"])
    if kind == "score":
        if not crit or not isinstance(crit, (list, tuple)):
            raise ValueError("a score question needs criteria: a list of level descriptions")
        return [str(i) for i in range(len(crit))], [f"level {i} of {len(crit) - 1}: {c}" for i, c in enumerate(crit)]
    raise ValueError(f"unknown question type {kind!r}; use choice, noul or score")


def encoder_inputs(built, pad_id, window):
    """Batch the packed sequences: ids, position ids, and the two attention masks (bool [B, 1, n, n]): options of
    one question do not see each other, and a question's block (its text and options) does not see the other questions'
    blocks. Blocks share positions, so without that wall two yes/no questions of equal length are indistinguishable.
    The sliding mask also keeps |position distance| <= window."""
    n, B = max(len(b[0]) for b in built), len(built)
    ids = np.full((B, n), pad_id, dtype=np.int64)
    mask = np.zeros((B, n), dtype=bool)
    pos = np.zeros((B, n), dtype=np.int64)
    opt = np.zeros((B, n), dtype=np.int64)
    qs = np.full((B, n), -1, dtype=np.int64)
    for i, (s, _, lay, _) in enumerate(built):
        ids[i, :len(s)], mask[i, :len(s)] = s, True
        pos[i, :len(s)], opt[i, :len(s)], qs[i, :len(s)] = lay
    other = (opt[:, :, None] > 0) & (opt[:, None, :] > 0) & (opt[:, :, None] != opt[:, None, :]) \
        & (qs[:, :, None] == qs[:, None, :])
    wall = (qs[:, :, None] >= 0) & (qs[:, None, :] >= 0) & (qs[:, :, None] != qs[:, None, :])
    full = mask[:, None, :] & ~other & ~wall
    near = np.abs(pos[:, :, None] - pos[:, None, :]) <= window
    return ids, pos, full[:, None], (full & near)[:, None]


def split_logits(z, built):
    """Flat option logits back to [state][question] -> array."""
    out, k = [], 0
    for _, sp, _, _ in built:
        per = []
        for d_spans in sp:
            per.append(np.asarray(z[k:k + len(d_spans)]))
            k += len(d_spans)
        out.append(per)
    return out


class Base:
    """Shared by every backend. Subclasses set self.tok, self._window and implement _forward."""

    def _init_common(self, cfg):
        if cfg.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"model folder has format {cfg.get('format_version')}, this package reads {FORMAT_VERSION}")
        self.cfg = cfg
        self.max_len = cfg["max_len"]
        self.temps, self.alpha = cfg["temperatures"], cfg["calibration_strength"]
        self._cache, self._null = {}, {}

    # ------------------------------------------------------------------ input layout
    def _toks(self, text):
        if text not in self._cache:
            if len(self._cache) > 50_000:
                self._cache.clear()
            self._cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self._cache[text]

    def _build(self, rows, state_ids, q_order, opt_orders):
        """Same layout as training (packed_train.py --qparallel): question blocks share positions, options of a
        question share positions, the state follows the longest block. The third layout array is the question a token
        belongs to, -1 for [CLS] and the state."""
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

    def _raw(self, rows, states, batch_size, two_orders=True):
        """Logits per state per question, averaged over the given and the reversed order (or the given order only).
        states: texts, or lists of token ids (used by predict_long)."""
        n = len(rows)
        given = (list(range(n)), [list(range(len(r["options"]))) for r in rows])
        rev = (given[0][::-1], [o[::-1] for o in given[1]])
        types = [TYPE[r["type"]] for r in rows]
        res, dropped = [], []
        for i in range(0, len(states), batch_size):
            part = [t if isinstance(t, list) else self._toks(t) for t in states[i:i + batch_size]]
            acc = None
            for q_order, o_orders in ((given, rev) if two_orders else (given,)):
                built = [self._build(rows, s, q_order, o_orders) for s in part]
                z = self._forward(built, [types] * len(built))
                acc = z if acc is None else [[a + b for a, b in zip(x, y)] for x, y in zip(acc, z)]
            k = 2 if two_orders else 1
            res += [[a / k for a in x] for x in acc]
            dropped += [b[3] for b in built]
        return res, dropped

    @staticmethod
    def _prepare(questions):
        qids, rows, keys = list(questions), [], []
        for qid in qids:
            q = questions[qid]
            k, opts = _options(q)
            rows.append({"type": q["type"], "ins": q.get("instructions", ""), "options": opts})
            keys.append(k)
        return qids, rows, keys

    def _null_logits(self, rows, calibrate):
        if not calibrate or not any(self.alpha.get(r["type"], 0) for r in rows):
            return None
        sig = json.dumps([rows], sort_keys=True)
        if sig not in self._null:
            self._null[sig] = self._raw(rows, [self.cfg.get("null_state", "N/A")], 1)[0][0]  # both orders, cached
        return self._null[sig]

    def _probs(self, zs, rows, null, calibrate):
        out = []
        for j, r in enumerate(rows):
            z = np.asarray(zs[j], float)
            if null is not None:
                z = z - self.alpha.get(r["type"], 0.0) * _lsm(np.asarray(null[j], float))
            out.append(_softmax(z, self.temps[r["type"]] if calibrate else 1.0))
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

    def _thresholds(self, thresholds):
        if isinstance(thresholds, str):
            if thresholds != "default":
                raise ValueError('thresholds must be a dict, None or "default"')
            if not self.cfg.get("thresholds"):
                raise ValueError("this model folder ships no thresholds; fit them with model.fit_thresholds(...)")
            return self.cfg["thresholds"]
        return thresholds

    @staticmethod
    def _decide(state, answers, questions, thresholds, escalate):
        """Add "decision" per answer; hand "escalate" (or, without thresholds, "abstain") answers to escalate()."""
        from .decide import decision, for_type
        for qid, a in answers.items():
            th = for_type(thresholds, a["type"])
            if th is not None:
                a["decision"] = decision(a["confidence"], th)
            hand_over = a.get("decision") == "escalate" if th is not None else a.get("abstain", False)
            if escalate is not None and hand_over:
                new = escalate(state, qid, questions[qid], dict(a))
                if new is not None:
                    answers[qid] = dict(new, escalated=True, judith_answer=a)
        return answers

    # ------------------------------------------------------------------ public API
    def predict_batch(self, states: List[Union[str, dict, list]], questions: Dict[str, Dict[str, Any]],
                      batch_size: int = 4, calibrate: bool = True, fast: bool = False,
                      min_confidence: float = None, thresholds=None, escalate=None) -> List[Dict[str, Any]]:
        """Answer the same questions for many states. Returns one result per state, in Laya's layout.

        fast=True reads each state once (given order) instead of twice (given and reversed, averaged): about half
        the time; answers change on well under 1% of questions (measured on validation: 0.3%).
        min_confidence: answers below it get "abstain": True, so the caller can hand them to a person or a larger
        model (the answer itself is still given).
        thresholds: cutoffs from fit_thresholds (one dict, or one per question type; "default" = the model folder's
        own); each answer then gets "decision": "accept", "verify" or "escalate".
        escalate: a function (state, question_id, question, answer) -> answer dict or None, called for answers whose
        decision is "escalate" (or, without thresholds, that abstain); its answer replaces Judith's, marked
        "escalated": True, with Judith's own kept under "judith_answer"."""
        thresholds = self._thresholds(thresholds)
        if not questions:
            return [{"model": "judith", "answers": {}, "usage": {"input_tokens": 0}} for _ in states]
        qids, rows, keys = self._prepare(questions)
        texts = [s if isinstance(s, str) else json.dumps(s, ensure_ascii=False) for s in states]
        logits, dropped = self._raw(rows, texts, batch_size, two_orders=not fast)
        null = self._null_logits(rows, calibrate)
        out = []
        for zs, drop, text, state in zip(logits, dropped, texts, states):
            ps = self._probs(zs, rows, null, calibrate)
            answers = {qid: self._answer(r, k, questions[qid], p, min_confidence)
                       for qid, r, k, p in zip(qids, rows, keys, ps)}
            if thresholds is not None or escalate is not None:
                answers = self._decide(state, answers, questions, thresholds, escalate)
            out.append({"model": "judith", "answers": answers,
                        "usage": {"state_tokens": len(self._toks(text)), "state_tokens_dropped": drop,
                                  "truncated": drop > 0}})
        return out

    def predict(self, state: Union[str, dict, list], questions: Dict[str, Dict[str, Any]],
                calibrate: bool = True, fast: bool = False, min_confidence: float = None, thresholds=None,
                escalate=None) -> Dict[str, Any]:
        """Answer typed questions about one state: every question in one encoder pass, run in the given and the
        reversed order and averaged (fast=True: given order only). thresholds / escalate: see predict_batch."""
        return self.predict_batch([state], questions, batch_size=1, calibrate=calibrate, fast=fast,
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
                     escalate=None) -> Dict[str, Any]:
        """Answer questions about a state longer than the window: read it in overlapping windows (shared batches)
        and combine the answers per question.

        aggregate="auto": yes/no takes the window most sure it is true (the statement holds if any part supports
        it), corrected for the number of windows if the model folder has a fit for that ("long_noul"); choice and
        score take the single most confident window, so one decisive passage is not outvoted by the many neutral
        ones. aggregate="mean" averages the windows' probabilities instead.
        window (tokens of state per window) defaults to 512 (or less if the questions leave less room): the model
        was trained on texts of a few hundred tokens, and one decisive sentence is diluted in a very long window
        (a phishing sentence hidden in a 5,000-token report: P(true) 0.90 with 512-token windows, 0.84 with 2,000;
        0.09 for the report without it). stride defaults to 3/4 of the window.
        Each answer carries "window": the deciding window's index and token range, and the window count. Except for
        yes/no with "long_noul", the deciding window's confidence is not calibrated for the whole document.
        thresholds / escalate: see predict_batch (escalate gets the whole state)."""
        thresholds = self._thresholds(thresholds)
        if aggregate not in ("auto", "mean"):
            raise ValueError('aggregate must be "auto" or "mean"')
        if not questions:
            return {"model": "judith", "answers": {}, "usage": {"input_tokens": 0}}
        qids, rows, keys = self._prepare(questions)
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        n0 = len(rows)
        head = len(self._build(rows, [], list(range(n0)), [list(range(len(r["options"]))) for r in rows])[0])
        room = self.max_len - head - 1
        window = min(window or 512, room)
        stride = stride or max(1, window * 3 // 4)
        starts = list(range(0, max(1, len(ids) - window + 1), stride))
        if starts[-1] + window < len(ids):
            starts.append(len(ids) - window)
        spans = [(s, min(len(ids), s + window)) for s in starts]
        logits, _ = self._raw(rows, [ids[a:b] for a, b in spans], batch_size, two_orders=not fast)
        null = self._null_logits(rows, calibrate)
        per = [self._probs(zs, rows, null, calibrate) for zs in logits]   # [window][question] -> probs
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
            answers[qid] = a
        if thresholds is not None or escalate is not None:
            answers = self._decide(state, answers, questions, thresholds, escalate)
        return {"model": "judith", "answers": answers,
                "usage": {"state_tokens": len(ids), "windows": len(spans), "window_tokens": window,
                          "truncated": False}}

    def fit_thresholds(self, examples, target_accuracy: float = 0.9, max_escalate_accuracy: float = 1 / 3,
                       fast: bool = False, batch_size: int = 4) -> Dict[str, Dict[str, float]]:
        """Fit accept / escalate cutoffs per question type on labelled examples like your traffic.

        examples: [(state, questions, gold)], gold = {question_id: right answer} (the option key for choice,
        True/False for noul, the level number for score). Returns {type: {"accept", "escalate", "n", ...}}; pass
        it as thresholds= to predict. Types with fewer than 30 examples are left out (too few to fit)."""
        from .decide import fit_thresholds
        conf, right = {}, {}
        for state, questions, gold in examples:
            out = self.predict_batch([state], questions, batch_size=batch_size, fast=fast)[0]["answers"]
            for qid, g in gold.items():
                a = out[qid]
                got = a.get("choice", a.get("answer", a.get("level")))
                if a["type"] == "noul":
                    g = bool(g)
                elif a["type"] == "score":
                    g = int(g)
                conf.setdefault(a["type"], []).append(a["confidence"])
                right.setdefault(a["type"], []).append(got == g)
        return {t: fit_thresholds(conf[t], right[t], target_accuracy, max_escalate_accuracy)
                for t in conf if len(conf[t]) >= 30}

    system_one = predict  # Laya's name for the same call
