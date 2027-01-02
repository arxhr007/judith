"""Score Judith, and optionally Laya, on a test file from fresh_test.py (or any file in the same format).

Both models are run through their public calls (Judith `predict_batch`, Laya `predict_batch`), so the probabilities are
the ones each package serves. Per suite: accuracy, expected calibration error (10 bins) and, with --laya, the paired
exact McNemar test.

Usage: python eval/compare.py fresh_test.jsonl MODEL [--laya] [--device cuda] [--fast] [--out results.json]
Laya: pip install it from https://github.com/NandhaKishorM/laya; its general English checkpoint is
convaiinnovations/laya (override with --laya-model), its multilingual one --laya-subfolder multilingual.
"""
import argparse
import json
import math
import os
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judith  # noqa: E402


def probs_of(q, a):
    """Answer dict (Judith or Laya layout) -> probability per option, in the order the gold index uses."""
    if q["type"] == "noul":
        p = float(a["noul"])
        return [1 - p, p]
    if q["type"] == "choice":
        return [float(a["probabilities"][k]) for k in q["criteria"]]
    return [float(a["probabilities"][str(i)]) for i in range(len(q["criteria"]))]


def ece(conf, right, bins=10):
    conf, right = np.asarray(conf), np.asarray(right, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - right[m].mean())
    return float(total)


def mcnemar(b, c):
    """Exact two-sided McNemar p: b = only model 1 right, c = only model 2 right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def run(name, predict_batch, rows, batch):
    groups = OrderedDict()
    for i, r in enumerate(rows):
        groups.setdefault(json.dumps(r["questions"], sort_keys=True), []).append(i)
    out = [None] * len(rows)
    for key, idx in groups.items():
        qs = rows[idx[0]]["questions"]
        for s in range(0, len(idx), batch):
            part = idx[s:s + batch]
            res = predict_batch([rows[i]["state"] for i in part], qs)
            for i, r in zip(part, res):
                out[i] = probs_of(qs["q"], r["answers"]["q"])
        print(f"  {name}: {sum(o is not None for o in out)}/{len(rows)}", end="\r", flush=True)
    print()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("model")
    ap.add_argument("--laya", action="store_true")
    ap.add_argument("--laya-model", default="convaiinnovations/laya")
    ap.add_argument("--laya-subfolder", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--separate", action="store_true", help="each question on its own; the published tables are from one pass")
    ap.add_argument("--out", default="results/compare.json")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.test, encoding="utf8") if line.strip()]

    m = judith.load(a.model, device=a.device)
    preds = {"judith": run("judith", lambda st, qs: m.predict_batch(st, qs, fast=a.fast, separate=a.separate), rows, 8)}
    m = None  # free the GPU before loading Laya
    if a.laya:
        import laya
        lm = laya.load(a.laya_model, device=a.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu"),
                       **({"subfolder": a.laya_subfolder} if a.laya_subfolder else {}))
        preds["laya"] = run("laya", lambda st, qs: lm.predict_batch(st, qs, batch_size=8), rows, 8)

    res = {"test": os.path.basename(a.test), "model": a.model, "suites": {}}
    suites = list(OrderedDict.fromkeys(r["suite"] for r in rows))
    for s in suites:
        idx = [i for i, r in enumerate(rows) if r["suite"] == s]
        entry = {"n": len(idx)}
        right = {}
        for k, P in preds.items():
            ok = [int(np.argmax(P[i]) == rows[i]["gold"]) for i in idx]
            right[k] = np.array(ok, bool)
            entry[k] = {"accuracy": float(np.mean(ok)), "ece": ece([max(P[i]) for i in idx], ok)}
        if "laya" in preds:
            b = int((right["judith"] & ~right["laya"]).sum())
            c = int((~right["judith"] & right["laya"]).sum())
            entry.update(only_judith_right=b, only_laya_right=c, mcnemar_p=mcnemar(b, c))
        res["suites"][s] = entry
        line = f"{s:32s} n {len(idx):4d}  " + "  ".join(
            f"{k} {entry[k]['accuracy']:.3f} (ECE {entry[k]['ece']:.3f})" for k in preds)
        print(line + (f"  p {entry['mcnemar_p']:.3g}" if "laya" in preds else ""), flush=True)
    for k in preds:
        res[f"{k}_average"] = float(np.mean([res["suites"][s][k]["accuracy"] for s in suites]))
    print("average: " + "  ".join(f"{k} {res[f'{k}_average']:.3f}" for k in preds))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
