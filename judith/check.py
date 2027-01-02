"""How much can be automated? A test on your own labelled examples, with cutoffs that should hold on new texts.

    report = model.check(examples, target_accuracy=0.9)        # [(state, questions, gold), ...], a few hundred are best
    print(report)                                              # per question: the share that can run alone, and what goes wrong
    report.save("cutoffs.json")
    model.predict(state, questions, thresholds=judith.load_cutoffs("cutoffs.json"))    # "accept" or "verify" per answer

A cutoff that just reaches the target on the examples often misses it on new texts: it was picked because it looked good
there. Here a cutoff must do better than that. It is used only if answers that are right less often than the
target would rarely look this good (exact binomial test). If no cutoff passes, nothing is accepted, and the report says
whether more examples could change that. In simulations of the worst case (every cutoff exactly at the target) a wrong cutoff
passed in at most 10% of the tests.

This is about new texts of the same kind as the examples, over all accepted answers of a question. It says nothing about a
single answer, and it ends when the texts, the wording of the question or the model change.
"""
import json
import math
from collections import Counter

FORMAT = 1
TRIES = 5             # cutoffs tried per question: the surest 20%, 40%, ... 100% of the answers
LEVEL = 0.04          # of each single test; with five tries on the same answers a wrong cutoff passes in at most 10%
FEWEST = 20           # examples per question below which there is no verdict
SHOWN = 3             # sure but wrong answers listed per question


def tail(right, n, p):
    """The chance of at least `right` right answers among n if each is right with probability p."""
    if right <= 0:
        return 1.0
    a, b, top = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    return min(1.0, math.fsum(math.exp(top - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * a + (n - k) * b)
                              for k in range(right, n + 1)))


def cuts(conf, right):
    """[(cutoff, answers at or above it, right ones among them)] for the cutoffs tried. Equal confidences stay together."""
    pairs = sorted(zip(conf, right), key=lambda x: -x[0])
    n, out, total, done = len(pairs), [], 0, 0
    for i in range(1, TRIES + 1):
        k = math.ceil(n * i / TRIES)
        while k < n and pairs[k][0] == pairs[k - 1][0]:
            k += 1
        if k > done:
            total += sum(bool(r) for _, r in pairs[done:k])
            done = k
            out.append((0.0 if k == n else float(pairs[k - 1][0]), k, total))
    return out


def find_cutoff(conf, right, target):
    """The lowest cutoff that passes: (cutoff, answers accepted, right ones among them), or None."""
    passed = [c for c in cuts(conf, right) if tail(c[2], c[1], target) <= LEVEL]
    return passed[-1] if passed else None


def examples_needed(conf, right, target):
    """Roughly how many examples would let a cutoff pass if the answers stay as good as these; None: over 5 times as many."""
    for times in (1.25, 1.5, 2, 3, 4, 5):
        if any(tail(round(r * times), round(k * times), target) <= LEVEL for _, k, r in cuts(conf, right) if r / k > target):
            return math.ceil(len(conf) * times / 10) * 10
    return None


def same_question(a, b):
    """The same type, wording and options. The order of a choice's options does not matter."""
    return all(a.get(k) == b.get(k) for k in ("type", "instructions")) and (a.get("criteria") or None) == (b.get("criteria") or None)


def cutoffs_for(thresholds, qid, question, fitted):
    """The cutoffs for one question of a prediction, or None if it was not in the check."""
    own = thresholds["questions"].get(qid)
    if own is None:
        return None
    if not same_question(own["question"], question):
        raise ValueError(f"the cutoffs for {qid!r} were measured with another wording or other options: run the check again")
    if own["learned"] != bool(fitted):
        raise ValueError(f"the cutoffs for {qid!r} were measured {'with' if own['learned'] else 'without'} heads: "
                         f"{'pass the same heads=' if own['learned'] else 'leave heads= out'}, or run the check again")
    return own


def name(q, answer):
    """An answer in words."""
    if q["type"] == "noul":
        return "yes" if answer else "no"
    return f"{answer} ({_short(q['criteria'][answer], 40)})" if q["type"] == "score" else answer


def answer_of(a):
    return a["choice"] if a["type"] == "choice" else a["answer"] if a["type"] == "noul" else a["level"]


class Report:
    """What a check found. `questions`: {question id: numbers}; `thresholds`: for predict; `heads`: what was learned, if asked."""

    def __init__(self, model, target, questions, repeated=0, cut=0, heads=None, learned_from=0, separate=False):
        self.model, self.target, self.questions = model, target, questions
        self.repeated, self.cut, self.heads, self.learned_from = repeated, cut, heads, learned_from
        self.separate = separate

    @property
    def thresholds(self):
        keep = ("question", "accept", "escalate", "set", "learned", "n")
        return {"format": FORMAT, "model": self.model, "target_accuracy": self.target, "separate": self.separate,
                "questions": {q: {k: r[k] for k in keep if k in r} for q, r in self.questions.items()}}

    def save(self, path):
        with open(path, "w", encoding="utf8") as f:
            json.dump(self.thresholds, f, ensure_ascii=False, indent=1)
        return path

    def __repr__(self):
        t, out = f"{self.target:.0%}", []
        if self.learned_from:
            out.append(f"Learned from {self.learned_from} examples, checked on the others.")
        for qid, r in self.questions.items():
            n, right, q = r["n"], r["right"], r["question"]
            out.append(f"\n{qid}: {right} of {n} right ({right / n:.0%})" + (", with what it learned" if r["learned"] else ""))
            if right <= r["always"][1]:
                always, times = r["always"]
                out.append(f"  Always answering {name(q, always)} would be right {times} times: Judith adds nothing here yet.")
            if n < FEWEST:
                out.append(f"  Too few examples for a verdict: at least {FEWEST}, better a few hundred.")
            elif r["accepted"]:
                k, ok = r["accepted"], r["accepted_right"]
                out.append(f"  AUTOMATE {k / n:.0%}: " + (f"confidence {r['accept']:.2f} or more" if k < n else "every answer")
                           + f", {ok} of {k} right here ({ok / k:.0%}).")
                if k < n:
                    out.append(f"  CHECK {1 - k / n:.0%}: {right - ok} of {n - k} right ({(right - ok) / (n - k):.0%}).")
            else:
                more = r["needed"]
                out.append(f"  AUTOMATE NOTHING yet: no cutoff is safely at {t}. " + (
                    f"About {more} examples could show one, if the answers stay as good as here." if more else
                    "More examples alone will hardly help: its surest answers are not right often enough."))
            if r["mixed_up"]:
                out.append("  Most often wrong: " + "; ".join(
                    f"said {name(q, a)}, labelled {name(q, g)} ({c} times)" for g, a, c in r["mixed_up"]))
            for number, text, said, gold, conf in r["sure_but_wrong"]:
                out.append(f"  Sure but wrong ({conf:.2f}), example {number}: said {name(q, said)}, labelled {name(q, gold)}: {text}")
        out.append(f"\nAccepted answers should be right at least {t} of the time on new texts like these examples. For each question"
                   "\nthere is up to a 10% chance that its cutoff misses that. Other kinds of text need a new check.")
        if any(not r["learned"] and not r["accepted"] and r["n"] >= 100 for r in self.questions.values()):
            out.append("Where nothing can be automated: let Judith learn from your examples first (learn=True, or --learn).")
        if any(r["sure_but_wrong"] for r in self.questions.values()):
            out.append("Look at the sure but wrong ones first: sometimes the label is the mistake.")
        if self.repeated:
            out.append(f"{self.repeated} repeated examples were counted once.")
        if self.cut:
            out.append(f"{self.cut} texts were too long and were cut at the end.")
        return "\n".join(out).strip()


def load_cutoffs(path):
    """Cutoffs written by Report.save, for thresholds=."""
    with open(path, encoding="utf8") as f:
        out = json.load(f)
    if not isinstance(out, dict) or "questions" not in out or out.get("format") != FORMAT:
        raise ValueError(f"{path} is not a cutoffs file of format {FORMAT} (made by `judith check` or Report.save)")
    return out


def check(model, examples, target_accuracy=0.9, heads=None, learn=False, batch_size=4, separate=None):
    """See Judith.check."""
    from .decide import fit_set
    if not 0.5 <= target_accuracy <= 0.999:
        raise ValueError("target_accuracy must be between 0.5 and 0.999")
    if learn and heads is not None:
        raise ValueError("give heads= or learn=True, not both")
    separate = bool(heads and heads.separate) if separate is None else bool(separate)
    asked, seen, unique = {}, set(), []
    for number, (state, questions, gold) in enumerate(examples, 1):
        for qid in gold:
            if qid not in questions:
                raise ValueError(f"there is a right answer for {qid!r}, but no such question")
            if not same_question(asked.setdefault(qid, questions[qid]), questions[qid]):
                raise ValueError(f"{qid!r} is asked in two different ways: give every question its own name")
        key = json.dumps([state, sorted(gold)], ensure_ascii=False, sort_keys=True)
        if key not in seen and gold:
            seen.add(key)
            unique.append((state, questions, gold, number))
    if not unique:
        raise ValueError("there are no labelled examples")
    repeated, learned_from = sum(bool(gold) for _, _, gold in examples) - len(unique), 0
    if learn:                                                   # never check on what it learned from
        import numpy as np
        order = np.random.default_rng(0).permutation(len(unique))
        half = len(unique) // 2
        heads = model.fit([unique[i][:3] for i in order[:half]], separate=separate)
        unique, learned_from = [unique[i] for i in order[half:]], half
    groups, found, cut = {}, {}, 0
    for state, questions, gold, number in unique:
        model._prepare(questions)                               # says what is wrong before the work starts
        gold = {qid: _gold(qid, questions[qid], g) for qid, g in gold.items()}
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        groups.setdefault(json.dumps(questions, ensure_ascii=False), (questions, []))[1].append((len(text), state, text, gold, number))
    for questions, items in groups.values():
        items.sort(key=lambda x: x[0])                          # texts of similar length share a batch
        for a in range(0, len(items), 256):
            part = items[a:a + 256]
            answers = model.predict_batch([x[1] for x in part], questions, batch_size=batch_size, heads=heads, separate=separate)
            for (_, _, text, gold, number), out in zip(part, answers):
                cut += out["usage"]["truncated"]
                for qid, g in gold.items():
                    found.setdefault(qid, []).append((out["answers"][qid], g, text, number))
    result = {}
    for qid in asked:
        if qid not in found:
            continue
        rows = found[qid]
        n, conf = len(rows), [row[0]["confidence"] for row in rows]
        right = [answer_of(row[0]) == row[1] for row in rows]
        best = find_cutoff(conf, right, target_accuracy) if n >= FEWEST else None
        wrong = sorted((i for i in range(n) if not right[i]), key=lambda i: -conf[i])
        mixed = Counter((rows[i][1], answer_of(rows[i][0])) for i in wrong)
        always = Counter(row[1] for row in rows).most_common(1)[0]
        accept, accepted, accepted_right = best or (1.01, 0, 0)
        r = {"question": asked[qid], "n": n, "right": sum(right), "always": always, "learned": bool(rows[0][0].get("fitted")),
             "accept": accept, "escalate": 0.0, "accepted": accepted, "accepted_right": accepted_right,
             "needed": None if best else examples_needed(conf, right, target_accuracy),
             "mixed_up": [(g, a, c) for (g, a), c in mixed.most_common(2) if c > 1],
             "sure_but_wrong": [(rows[i][3], _short(rows[i][2]), answer_of(rows[i][0]), rows[i][1], conf[i]) for i in wrong[:SHOWN]]}
        if n >= FEWEST:
            r["set"] = fit_set([_p(row[0], row[1]) for row in rows], 0.9)
        result[qid] = r
    return Report(model._name(), target_accuracy, result, repeated, cut, heads if learn else None, learned_from, separate)


def _gold(qid, q, g):
    """The right answer as the model would give it."""
    if q["type"] == "noul" and isinstance(g, bool):
        return g
    if q["type"] == "score" and not isinstance(g, bool) and str(g) in {str(i) for i in range(len(q["criteria"]))}:
        return int(g)
    if q["type"] == "choice" and g in q["criteria"]:
        return g
    raise ValueError(f"{g!r} is not an answer to {qid!r} ({q['type']})")


def _p(a, g):
    return (a["noul"] if g else 1 - a["noul"]) if a["type"] == "noul" else a["probabilities"][str(g)]


def _short(text, size=90):
    text = " ".join(text.split())
    return text if len(text) <= size else text[:size - 3] + "..."
