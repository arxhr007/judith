"""Latency per case through each package's public single-case call, on the same cases.

Cases: the first N of each suite in a test file (fresh_test.py format). Three warm-up calls are not timed.
Usage: python eval/bench_speed.py fresh_test.jsonl MODEL [--laya] [--device cuda] [--n 20]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judith  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("test")
ap.add_argument("model")
ap.add_argument("--laya", action="store_true")
ap.add_argument("--laya-model", default="convaiinnovations/laya")
ap.add_argument("--device", default="cuda")
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()

rows = [json.loads(line) for line in open(a.test, encoding="utf8") if line.strip()]
cases, seen = [], {}
for r in rows:
    if seen.get(r["suite"], 0) < a.n:
        seen[r["suite"]] = seen.get(r["suite"], 0) + 1
        cases.append((r["state"], r["questions"]))


def bench(fn):
    for st, qs in cases[:3]:
        fn(st, qs)
    ts = []
    for st, qs in cases:
        t0 = time.perf_counter()
        fn(st, qs)
        if a.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(1000 * np.median(ts)), float(1000 * np.mean(ts))


res = {}
m = judith.load(a.model, device=a.device, cpu_bf16=a.device == "cpu")
res["judith"] = bench(lambda st, qs: m.predict(st, qs))
res["judith_fast"] = bench(lambda st, qs: m.predict(st, qs, fast=True))
m = None  # free the GPU before loading Laya
if a.laya:
    import laya
    lm = laya.load(a.laya_model, device=a.device)
    res["laya"] = bench(lambda st, qs: lm.system_one(st, qs))
print(f"device {a.device}, {len(cases)} cases; ms per case, median / mean")
for k, (med, mean) in res.items():
    print(f"  {k:12s} {med:8.1f} / {mean:8.1f}")
