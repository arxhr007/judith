"""Accept, verify or escalate: turn an answer's confidence into an action, with cutoffs fitted on labelled examples.

    th = model.fit_thresholds(examples, target_accuracy=0.9)      # examples: [(state, questions, gold), ...]
    out = model.predict(state, questions, thresholds=th, escalate=ask_a_bigger_model)
    out["answers"]["spam"]["decision"]    # "accept" | "verify" | "escalate"

accept:   confidence >= accept cutoff; on the fitting examples these answers were right at least target_accuracy
          of the time.
escalate: confidence < escalate cutoff; on the fitting examples these answers were mostly wrong (accuracy at most
          max_escalate_accuracy), so a person or a bigger model should decide.
verify:   in between.
Cutoffs are fitted per question type (choice, noul, score), because confidence means different things for a yes/no
question and a 20-way choice. Fit them on examples like your traffic, not on your test set.

prediction_set: every option the answer could still be. The cutoff "set" is chosen so that the set holds the right answer in
90% of new cases like the examples (split conformal prediction; on average over cases, not for each single one).
"""
import math
from typing import Any, Dict, Sequence


def fit_thresholds(confidences: Sequence[float], correct: Sequence[bool], target_accuracy: float = 0.9,
                   max_escalate_accuracy: float = 1 / 3) -> Dict[str, float]:
    """Cutoffs from labelled confidences. Returns {"accept": a, "escalate": e, "n": n, ...}.

    accept is the lowest confidence whose answers at or above it reach target_accuracy (1.01 = accept nothing if
    none does); escalate is the highest cutoff below accept whose answers below it are at most
    max_escalate_accuracy right (0.0 = escalate nothing)."""
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("confidences and correct must be non-empty and the same length")
    for name, v in (("target_accuracy", target_accuracy), ("max_escalate_accuracy", max_escalate_accuracy)):
        if not (isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1):
            raise ValueError(f"{name} must be a number in [0, 1]")
    pairs = sorted((float(c), bool(k)) for c, k in zip(confidences, correct))
    if not all(0 <= c <= 1 for c, _ in pairs):
        raise ValueError("confidences must be in [0, 1]")
    n = len(pairs)
    right_above = [0] * (n + 1)          # right answers among pairs[i:]
    for i in range(n - 1, -1, -1):
        right_above[i] = right_above[i + 1] + pairs[i][1]
    starts, seen = [], set()             # first index of each distinct confidence
    for i, (c, _) in enumerate(pairs):
        if c not in seen:
            seen.add(c)
            starts.append(i)
    accept, i_acc = 1.01, n
    for i in starts:
        if right_above[i] / (n - i) >= target_accuracy:
            accept, i_acc = pairs[i][0], i
            break
    escalate = 0.0
    for i in starts:
        if i == 0 or i >= i_acc:
            continue
        if (right_above[0] - right_above[i]) / i <= max_escalate_accuracy:
            escalate = pairs[i][0]
    acc_n = n - i_acc
    esc_n = sum(1 for c, _ in pairs if c < escalate)
    return {"accept": accept, "escalate": escalate, "n": n,
            "accept_share": acc_n / n, "accept_accuracy": (right_above[i_acc] / acc_n) if acc_n else None,
            "escalate_share": esc_n / n}


def fit_set(right: Sequence[float], coverage: float = 0.9) -> float:
    """The probability an option needs to be in the prediction set. right: what each example's right option got."""
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    k = int((len(right) + 1) * (1 - coverage) + 1e-9)
    return float(sorted(right)[k - 1]) if k else 0.0


def prediction_set(answer: Dict[str, Any], cutoff: float) -> list:
    """The options at or above the cutoff, the most likely one always included."""
    if answer["type"] == "noul":
        p = {True: answer["noul"], False: 1 - answer["noul"]}
    else:
        p = {int(k) if answer["type"] == "score" else k: v for k, v in answer["probabilities"].items()}
    best = max(p, key=p.get)
    return [k for k, v in p.items() if v >= cutoff or k == best]


def decision(confidence: float, th: Dict[str, float]) -> str:
    if confidence >= th["accept"]:
        return "accept"
    if confidence < th.get("escalate", 0.0):
        return "escalate"
    return "verify"


def for_type(thresholds: Dict[str, Any], qtype: str):
    """thresholds may be one {"accept", "escalate"} dict or one per question type."""
    if thresholds is None:
        return None
    if "accept" in thresholds:
        return thresholds
    return thresholds.get(qtype)
