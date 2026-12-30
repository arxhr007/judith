# Changelog

## 0.1.0 (unreleased)

- Fixed: several yes/no questions in one call could get each other's answers. Question blocks share positions and every
  yes/no question has the same two options, so questions of equal token length were indistinguishable: on development
  windows 62% to 85% of such pairs got the same probability. A question's block no longer sees the other questions'
  blocks (masks only, no new weights; PyTorch and ONNX). Calls with one question are unchanged.
- `predict_long` can use a document-level calibration for yes/no (`long_noul` in the model folder).
- ONNX backend: `judith export-onnx MODEL`, then `judith.load(MODEL, backend="onnx")` runs on onnxruntime, tokenizers
  and numpy without PyTorch; same answers as PyTorch on CPU; extras `judith[onnx]` and `judith[export]`.
- Accept / verify / escalate: `fit_thresholds` (cutoffs per question type from labelled examples), `thresholds=` on
  every predict call (`"default"` uses the model folder's own), `escalate=` hands escalated answers to your function.
- Server: optional API key (`JUDITH_API_KEY`), `--backend onnx`, `--multilingual` router mode with `POST /route`,
  `"thresholds"` in requests.
- The framework-free parts of the package (layout, calibration, answers) moved to `judith/layout.py`; PyTorch is
  imported only by the PyTorch backend.
- `Router` and `detect`: send each state to an English or a multilingual model by its language (script,
  accented letters, function words; text values only, JSON keys ignored; undecided goes to English).
- `predict_long`: long documents in overlapping 512-token windows, combined per question.
- `min_confidence`: answers below the threshold carry `abstain: true`.
- `judith-serve` HTTP server (standard library) and a CPU Dockerfile.
- First version of the `judith` package: `load`, `predict` (alias `system_one`), `predict_batch`, `fast` mode,
  bfloat16 on CPU, `judith` command line.
- Model judith-v1: ModernBERT-large, trained on about 53,000 cases from public datasets (including long documents and
  star ratings); calibrated on validation; default accept / escalate cutoffs fitted on validation.
- Fresh-test builder and scorer in `eval/`; results against Laya's general checkpoint in `docs/results.md`.
