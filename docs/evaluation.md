# Evaluation

The scripts in [`eval/`](../eval/) let anyone rebuild a fresh test and compare Judith with Laya on it.

## Why a fresh test

Public benchmarks may have been in a model's training data, or in the data of the model it started from, and they get
looked at many times while a model is developed. A test made only of items posted after the models were frozen avoids
both problems: no model can have seen those items, and nobody has tuned on them.

## 1. Build a test

```
python eval/fresh_test.py --since 2026-12-04 --until 2026-12-27 --out fresh_test.jsonl
```

Seven sets from arXiv, BBC and Guardian RSS, GitHub issues, Stack Exchange and the Apple App Store, with labels from the
sources (see the docstring for details). Needs internet and, for GitHub, a logged-in `gh` command line. Downloads are
cached in `fresh_raw/`, so the same files rebuild the same test. RSS and review feeds only show recent items: run it
soon after `--since`.

Other languages: `python eval/fresh_languages.py` with the same options builds news sections in 13 languages and App Store
reviews from 16 countries.

`--since` must be after the release of every model you compare. Judith v1 and Laya's general checkpoint (weights of
2026-12-02) were both frozen before 2026-12-04.

## 2. Score

```
python eval/compare.py fresh_test.jsonl MODEL --laya --device cuda --out results/compare.json
```

Runs Judith and Laya through their public `predict_batch` calls on the same cases and reports accuracy, calibration
error and the paired McNemar test per set. Without `--laya` only Judith is scored. Laya: install it from
https://github.com/NandhaKishorM/laya; for other languages add `--laya-subfolder multilingual`, its multilingual model.

## 3. Speed

```
python eval/bench_speed.py fresh_test.jsonl MODEL --laya --device cuda
python eval/bench_speed.py fresh_test.jsonl MODEL --laya --device cpu --n 5
```

## The 2026-12 run

The numbers of judith-v1 in [results-v1.md](results-v1.md) come from the same builder, run on 2026-12-28 for items from
2026-12-04 to 2026-12-27. Two further rules applied there: the sets and wording were committed before any model ran,
and 2 items that overlapped Judith's training text were dropped before scoring. Section 6 there is a second
test from the same builder (`--since 2026-12-28 --until 2026-12-29`).

Rerunning the public scripts above on the same cached downloads (`fresh_test.py`, then `compare.py --laya`, the
packaged bfloat16 model, both models through their public calls) gave 71.2 vs 57.5 on average with the previous
model, every set within half a point of the official run. judith-v1's package answers match its research run on 419
of 420 checked cases.
