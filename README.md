<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/judith-wordmark-dark.svg">
    <img alt="judith" src="assets/judith-wordmark.svg" width="320">
  </picture>
</h1>

**A small, fast decision model.** Give it a piece of text (or JSON) and typed questions: pick one option, yes or no, or
a score. Judith answers every question in one encoder pass and returns calibrated probabilities. It is built for the
quick, everyday calls inside apps and agents: routing tickets, filtering spam and phishing, guardrails, intent,
moderation, triage. No LLM call needed.

```python
import judith

model = judith.load("models/judith-v1")          # a model folder, or a Hugging Face model id once published

out = model.predict(
    {"subject": "Invoice 4471 charged twice",
     "body": "My card was charged two times for the same invoice. Please refund one."},
    {
        "spam":    {"type": "noul",   "instructions": "Is this email spam?"},
        "team":    {"type": "choice", "instructions": "Which team should read it?",
                    "criteria": {"billing": "invoices and payments",
                                 "tech support": "bugs and outages",
                                 "sales": "pricing and buying"}},
        "urgency": {"type": "score",  "instructions": "How urgent is it?",
                    "criteria": ["not urgent", "somewhat urgent", "very urgent"]},
    },
)

out["answers"]["team"]["choice"]       # 'billing'   (probabilities in out["answers"]["team"]["probabilities"])
out["answers"]["spam"]["noul"]         # 0.21        P(yes), calibrated
out["answers"]["urgency"]["level"]     # 1           most likely level; "score" is the expected level
```

## Install

```
pip install .                    # from a clone of this repository (Python 3.10+, PyTorch 2.4+)
```

The model weights are not published yet (see [Status](#status)). The package loads a model folder: weights
(`model.safetensors`, bfloat16, 759 MB), encoder config, tokenizer and calibration (`judith.json`).

A GPU is used when one is available; `judith.load(path, device="cpu")` forces the CPU.

## Questions and answers

Three question types, all asked about the same state in the same call:

| Type | Question | Answer fields |
|---|---|---|
| `choice` | `{"type": "choice", "instructions": "...", "criteria": {"option": "description or ''", ...}}` | `choice`, `probabilities`, `confidence` |
| `noul` (yes/no) | `{"type": "noul", "instructions": "...", "criteria": {"false": "...", "true": "..."}}` (criteria optional) | `noul` (P(true)), `answer`, `confidence` |
| `score` | `{"type": "score", "instructions": "...", "criteria": ["level 0", "level 1", ...]}` | `score` (expected level), `level`, `legend`, `probabilities`, `confidence` |

Also: `predict_batch` for many inputs, `predict_long` for long documents (overlapping windows), accept / verify /
escalate decisions with cutoffs fitted on your examples (`fit_thresholds`, `escalate=` hands cases to a bigger
model), an ONNX backend that runs without PyTorch, a `Router` for an English and a multilingual model, and an HTTP
server (`judith-serve`, optional API key, Dockerfile included).

The format is the one used by [Laya](https://github.com/NandhaKishorM/laya)'s `system_one`, and `system_one` exists
as an alias of `predict`, so code written for Laya can switch with little or no change. Details, batching, long
inputs and the command line: [docs/questions.md](docs/questions.md).

```
judith models/judith-v1 --questions examples/questions.json --state '{"email": "Win a free phone!"}'
judith models/judith-v1 --questions examples/questions.json --states examples/states.jsonl --fast
```

## How well it works

Compared with Laya's general English checkpoint (`convaiinnovations/laya`), the closest open model built for the same
job. Every number below is from one run of each model on the same cases.

**Entirely new data.** Seven test sets built only from items posted on or after 2026-12-04, after both models were
frozen, so neither model can have seen them. Labels come from the sources (arXiv category, news section, maintainers'
issue labels, Stack Exchange site, the reviewer's star rating). The test design was fixed before any model ran.

| Test set (cases) | Judith | Laya | Paired p |
|---|---|---|---|
| arXiv paper field, 8 fields (400) | **78.0** | 64.0 | <0.001 |
| Stack Exchange question topic, 8 sites (380) | **85.0** | 79.2 | 0.01 |
| News section, BBC + Guardian, 7 sections (359) | **74.9** | 71.0 | 0.04 |
| GitHub issue: bug / feature / question (390) | **62.6** | 55.4 | 0.003 |
| Does this answer fit the question? (157) | 57.3 | 55.4 | 0.82 |
| App review stars, 1 to 5 (400) | **47.0** | 25.8 | <0.001 |
| Is this app review positive? (398) | **92.7** | 50.5\* | <0.001 |
| **Average of 7** | **71.2** | 57.3 | |
| **Average without the two review sets** | **71.6** | 65.0 | |

A second test of the same kind, mostly from items posted on 2026-12-28 and 29: 76.2 vs 60.2 on six sets, 60.8 vs 55.0
on three long-document sets (first scoring of each).
A third one, on items neither model had been scored on: 69.6 vs 56.1 on six short sets, 64.5 vs 58.3 on four long ones,
and 80.5 vs 67.6 with three yes/no questions in one call. On long documents Judith still says yes too often when the
answer is no (63% of those documents, Laya 59%).

\* Laya answers "no" to almost every yes/no question on these reviews; asked as a choice (negative / positive) it gets
95% on a sample. That gap is Laya's yes/no format failing on this input, not a lack of sentiment ability.

**Laya's own application benchmark and other public test sets** (19 sets): Judith 72.9, Laya 68.3 on average; on 8
held-out sets neither model trained on, 76.8 vs 70.8. Laya is still ahead on AG News (95.0 vs 90.2), phishing
(98.0 vs 94.8), prompt injection (90.0 vs 84.5) and SpamAssassin spam (96.2 vs 93.0).

Calibration error is lower than Laya's on all 7 new-data sets and on 9 of the 19 others (Laya's is lower on the
email, spam and other sets built from its own training sources). Answers almost never change when options are
reordered (0.1 to 0.5% of answers vs Laya's 6.8%). Full tables and caveats:
[docs/results.md](docs/results.md).

## Speed

Milliseconds per case, median, laptop RTX 5060 GPU / 16-thread laptop CPU, through each package's public call:

| | GPU, 1 question | GPU, 5 questions | CPU, 1 question | CPU, 5 questions |
|---|---|---|---|---|
| Judith, `fast=True` | 50 | **51** | **730** | **1,149** |
| Judith, default | 105 | 103 | 1,460 | 2,253 |
| Laya | 52 | 59 | 1,052 | 3,059 |

The default reads each input twice (given and reversed order) and averages; `fast=True` reads it once and matched the
two-order answers on 419 of 420 cases we checked. Laya's `compile=True` path (needs Triton, Linux) was not measured.

## How it works

- **Encoder:** ModernBERT-large (395M parameters), starting from
  [`tasksource/ModernBERT-large-nli`](https://huggingface.co/tasksource/ModernBERT-large-nli).
- **One pass per state:** every question and all of its options go into one sequence with the state. Each option is
  scored from the mean of its own tokens, plus a learned embedding for the question type. Questions do not see each
  other, so each is answered as if asked alone (up to small differences, since the state sees them all). Asking
  one question per call is slightly more accurate (82.4 vs 81.6 on validation) and slower.
- **Order-blind layout:** options of a question share position ids and cannot see each other; question blocks share
  positions too. So the order of options and questions carries no signal.
- **Calibration:** a temperature per question type, after a contextual-calibration correction (the model's lean on a
  content-free input is subtracted), both chosen on held-out validation data.
- **Training:** about 53,000 cases (103,000 questions) built from public datasets (topic, intent, sentiment, emotion,
  NLI, QA, relevance, spam, phishing, toxicity, jailbreak, routing, star ratings, long documents), recast as typed
  questions. Model card:
  [docs/model-card.md](docs/model-card.md).

## Limitations

- **English only** so far. The `Router` is ready, but a multilingual Judith model is not published: ours trails
  Laya's multilingual checkpoint on XNLI (it leads on new app reviews in 16 countries and ties on MASSIVE).
- `predict` cuts inputs longer than the window (2,048 tokens including the questions) and says so in
  `usage["truncated"]`; `predict_long` reads long documents in overlapping windows instead.
- Score questions are the weakest type (47 to 48% exact on 1-to-5 star ratings, off by 0.7 stars on average).
- Long yes/no questions ("is X somewhere in this document?") give many false alarms on real long documents; see
  [docs/results.md](docs/results.md) section 6.
- Results come from one training run; single test sets vary by up to 8 points between training seeds.

## Status

- Weights: not published yet.
- License: not chosen yet. Until a license is added, no rights to use, copy or modify are granted.
- Evaluation: rebuild the fresh test and compare with Laya yourself with the scripts in [eval/](eval/), see
  [docs/evaluation.md](docs/evaluation.md).
