# Changelog

## Unreleased

- `judith.load()` without a name loads `judith-v2`, the English model.
- NOTICE says which small pieces follow Laya, and that Judith is independent of TypeSafe and Convai Innovations. The docs warn against teaching
  Judith with Jev's answers, which TypeSafe's customer agreement forbids.

## 0.4.0 (2027-01-02)

- `judith-serve` answers `POST /v1/systemone` and `GET /v1/models` in the format of TypeSafe's public API: programs that use its SDKs can ask
  Judith by changing the address and the key. Extra `judith[serve]` reads their compressed requests. See
  [the differences](docs/questions.md#programs-written-for-typesafes-api).
- `judith.langchain.JudithClassifier`: Judith as a LangChain decision model, with tested wordings for LangChain's model router and its check of
  tool calls. Extra `judith[langchain]`, Python 3.11 or newer. See [docs/langchain.md](docs/langchain.md).
- The ready-made question `difficulty` (set `model_choice`) describes its levels. Of 15 hard tasks it had not seen, 10 now reach the top level,
  before none; no easy one does.
- `Dockerfile.lite`: an image of 0.46 GB for the lite models, without PyTorch. Both images are now tested.
- npm package: `npx -y judith mcp` starts a server for AI assistants, without Python. `judith/langchain` is the same decision model for
  LangChain.js.
- `judith-mcp` needs no model name (`judith-v2` is the default) and answers while the model is still loading, instead of staying silent.

## 0.3.0 (2027-01-02)

- Each question can read the text on its own: `separate=True` for the predict calls, `fit`, `check` and `fit_thresholds` (`--separate`,
  `"separate": true`). **New default:** on a GPU, texts of up to 150 tokens are read that way, so answers to several questions in one call
  can differ from 0.2.0. `separate=False` gives the old answers and is about 3x faster for many short texts in `predict_batch`. Cutoffs and heads
  keep the way they were made.
- The documentation said that questions in one call are answered as if asked alone. That was wrong: they influence each other through
  the text. [Measured](docs/questions.md#several-questions-in-one-call): four extra questions cost 1.5 to 4 points.
- The options of a choice question can be a plain list.
- Clear errors for `None` as the text, questions without `instructions` or `type`, and criteria of the wrong shape. Before, `None` and missing
  instructions got an answer. Code that left `instructions` out now gets an error.
- A text with nothing to read gets the same probability for every option instead of a confident guess, and `"empty": True` in `usage`.

## 0.2.0 (2027-01-02)

- Lite models, `judith-v2-lite` and `judith-ml-v2-lite`: 8-bit weights on ONNX Runtime, about a quarter to a third of the memory, faster on a processor
  for short texts, 98 to 99% the same answers. `judith.load` recognises them; `judith export-onnx MODEL --lite --out DIR` makes one.
- ONNX Runtime without PyTorch works with `tokenizers` 1.0 too (it stopped with an error). `judith[onnx]` now needs onnxruntime 1.22.
- Results: speed and memory with few processor cores; raw answers of the recorded bank questions.

## 0.1.0 (2027-01-02)

- `model.check` and `judith check`: how much can run without a person, measured on your own labelled examples, with cutoffs per question that should
  hold on new texts; `judith.load_cutoffs`, `--cutoffs` for `judith` and `judith-serve`, and `--learn` to learn from one half first.
- `predict_image` and `predict_video`: RapidOCR copies the text, Qwen3.5-0.8B writes a sentence about each question, Judith decides. Also
  `--image` and `--video` on the command line, `judith-serve --images` with `POST /predict_image`, and `judith.Viewer`; extra `judith[images]`.
- `predict_audio` on every model and the `Router`: a Whisper model writes down a recording, Judith answers from the text. Also
  `judith --audio FILE`, `judith-serve --audio` with `POST /predict_audio`, and `judith.Listener`; extra `judith[audio]`.
- `judith.questions(name)`: ready-made questions for email, support, moderation, guard and model_choice, also by name on the command line
  and the server.
- `judith-mcp`: a server for AI assistants (Model Context Protocol, standard library only) with the tools `decide`, `decide_many` and, with
  `--audio`, `--images` and `--video`, tools for files.
- Security policy, issue forms, and a workflow that publishes to PyPI when a release is made.
- Tests for recordings and ready-made questions, and twelve short example programs in `examples/`.
- Licences: Apache-2.0 for the code and the model weights. `NOTICE` and `CITATION.cff` added.
- New models: `judith-v2` (English, built on `vllm-sr/vela3.1-fast`) and `judith-ml-v2` (other languages, built on mmBERT-base), both format 2.
  Results: [docs/results.md](docs/results.md); those of judith-v1 moved to [docs/results-v1.md](docs/results-v1.md).
- Model format 2 (`format_version: 2` in `judith.json`; format 1 folders such as judith-v1 still load and give the same
  answers). Questions and options come first, each after its own marker token, then the text; an option is scored from its
  marker, the question's marker and the text. The options of a question share positions and cannot see each other, so one
  pass is enough (the order of the options cannot matter, `fast` changes nothing) and texts of up to 16,384 tokens are
  read in one piece: `predict_long` no longer needs windows for them. Yes/no is a choice between two options.
- Calibration of format 2 models: one temperature per question type, for choices also by the number of options, and a
  shift for yes/no with separate values for short and long texts.
- Two encoders: ModernBERT (any size) and UltraBERT; the UltraBERT code is part of the package, no code from a model
  folder is run. On long texts its window layers compute only the window of each token (same answers; on our laptop GPU
  1.4 times as fast at 4,000 tokens, 1.6 times at 6,000).
- ONNX exports carry a format number too: exports made before this change must be made again
  (`judith export-onnx MODEL`).
- Fixed: several yes/no questions in one call could get each other's answers. Question blocks share positions and every
  yes/no question has the same two options, so questions of equal token length were indistinguishable: on development
  windows 62% to 85% of such pairs got the same probability. A question's block no longer sees the other questions'
  blocks (masks only, no new weights; PyTorch and ONNX). Calls with one question are unchanged.
- GPU answers are computed in float16 with a float32 readout (before: bfloat16 throughout). In bfloat16 the rounding moved
  a probability by 0.016 on average and changed 7 of 298 answers of judith-v1 on our validation questions; now they agree
  with full precision, with the CPU, and between single calls and batches.
- `model.fit(examples)`: learn from labelled examples in seconds, without training. A small head per question on the frozen
  model's vectors, used only where cross-validation shows a clear gain; `heads=` on every predict call, `heads.save` and
  `judith.load_heads`. PyTorch and ONNX, the router, the server (`--heads`) and the command line (`judith fit`).
- `prediction_set` on every answer when `thresholds=` is given: the options it could still be, holding the right one in 90% of cases
  (`fit_thresholds(..., coverage=0.9)`).
- About 30% less time for short texts on a GPU: the encoder's layers run in half as many steps there (`encoder.FusedLayer`). No answer
  changed on 506 test questions.
- Less work per call: the encoder's linear layers keep their weights in half precision (before, every call on the GPU
  converted all of them from float32), all options are read out in one step, and a format 2 folder with the UltraBERT
  encoder loads without filling random weights first. Same answers. After loading, the model file is no longer kept in
  memory next to the weights (0.8 GB).
- `predict_long` can use a document-level calibration for yes/no (`long_noul` in the model folder).
- ONNX backend: `judith export-onnx MODEL`, then `judith.load(MODEL, backend="onnx")` runs on onnxruntime, tokenizers
  and numpy without PyTorch; same answers as PyTorch on CPU; extras `judith[onnx]` and `judith[export]`.
- Accept / verify / escalate: `fit_thresholds` (cutoffs per question type from labelled examples), `thresholds=` on
  every predict call (`"default"` uses the model folder's own), `escalate=` hands escalated answers to your function.
- Server: optional API key (`JUDITH_API_KEY`), `--backend onnx`, `--multilingual` router mode with `POST /route`,
  `"thresholds"` in requests.
- The framework-free parts of the package (layout, calibration, answers) moved to `judith/layout.py`; PyTorch is
  imported only by the PyTorch backend.
- `Router` and `detect`: send each state to an English or a multilingual model by its language (script, then a 32 kB
  character n-gram model; text values only, JSON keys ignored; undecided goes to English). The first version used word
  lists and sent 10% to 28% of short Spanish, Dutch and Indonesian texts to the English model; now it is 1% to 3%.
- `predict_long`: long documents in overlapping 512-token windows, combined per question.
- `min_confidence`: answers below the threshold carry `abstain: true`.
- `judith-serve` HTTP server (standard library) and a CPU Dockerfile.
- First version of the `judith` package: `load`, `predict` (alias `system_one`), `predict_batch`, `fast` mode,
  bfloat16 on CPU, `judith` command line.
- Model judith-v1: ModernBERT-large, trained on about 53,000 cases from public datasets (including long documents and
  star ratings); calibrated on validation; default accept / escalate cutoffs fitted on validation.
- Fresh-test builder and scorer in `eval/`; results against Laya's general checkpoint in `docs/results.md`.
