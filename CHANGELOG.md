# Changelog

## 0.1.0 (unreleased)

- `predict_long`: long documents in overlapping 512-token windows, combined per question.
- `min_confidence`: answers below the threshold carry `abstain: true`.
- `judith-serve` HTTP server (standard library) and a CPU Dockerfile.
- First version of the `judith` package: `load`, `predict` (alias `system_one`), `predict_batch`, `fast` mode,
  bfloat16 on CPU, `judith` command line.
- Model judith-v1: ModernBERT-large, trained on about 43,000 cases from public datasets; calibrated on validation.
- Fresh-test builder and scorer in `eval/`; results against Laya's general checkpoint in `docs/results.md`.
