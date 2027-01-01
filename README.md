<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/judith-wordmark-dark.svg">
    <img alt="judith" src="assets/judith-wordmark.svg" width="320">
  </picture>
</h1>

**A small, fast decision model.** Give it a piece of text (or JSON) and typed questions: pick one option, yes or no, or
a score. Judith answers every question in one encoder pass and returns calibrated probabilities. It is built for the
quick, everyday calls inside apps and agents: routing tickets, filtering spam and phishing, guardrails, intent,
moderation, triage. No LLM call needed. Documents of up to 16,000 tokens are read in one piece, and a second model
covers other languages.

```python
import judith

model = judith.load("models/judith-v2")          # a model folder, or a Hugging Face model id once published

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

out["answers"]["team"]["choice"]       # "billing"   (probabilities in out["answers"]["team"]["probabilities"])
out["answers"]["spam"]["noul"]         # 0.04        P(yes), calibrated
out["answers"]["urgency"]["level"]     # 0           most likely level; "score" is the expected level
```

## Install

```
pip install .                    # from a clone of this repository (Python 3.10+, PyTorch 2.4+)
```

The model weights are not published yet (see [Status](#status)). The package loads a model folder: weights
(`model.safetensors`, float16, 767 MB for English, 621 MB for the multilingual model), encoder config, tokenizer and
calibration (`judith.json`).

A GPU is used when one is available; `judith.load(path, device="cpu")` forces the CPU.

## Questions and answers

Three question types, all asked about the same state in the same call:

| Type | Question | Answer fields |
|---|---|---|
| `choice` | `{"type": "choice", "instructions": "...", "criteria": {"option": "description or ''", ...}}` | `choice`, `probabilities`, `confidence` |
| `noul` (yes/no) | `{"type": "noul", "instructions": "...", "criteria": {"false": "...", "true": "..."}}` (criteria optional) | `noul` (P(true)), `answer`, `confidence` |
| `score` | `{"type": "score", "instructions": "...", "criteria": ["level 0", "level 1", ...]}` | `score` (expected level), `level`, `legend`, `probabilities`, `confidence` |

Also: `predict_batch` for many inputs, `predict_long` for documents beyond 16,000 tokens (overlapping windows), accept /
verify / escalate decisions with cutoffs fitted on your examples (`fit_thresholds`, `escalate=` hands cases to a bigger
model), an ONNX backend that runs without PyTorch, a `Router` that sends each text to the English or the multilingual model,
and an HTTP server (`judith-serve`, optional API key, Dockerfile included).

**Learns from your labels in seconds.** `heads = model.fit(examples)` adds a small head per question on top of the frozen model,
keeps it only where cross-validation shows a clear gain, and `predict(..., heads=heads)` uses it. On typed-decisions, 300 labelled cases per workflow take it from 46.8% to 74.9% (Laya's newer engine with its own `fit`: 39.1% to 71.2%).

The format is the one used by [Laya](https://github.com/NandhaKishorM/laya)'s `system_one`, and `system_one` exists
as an alias of `predict`, so code written for Laya can switch with little or no change. Details, batching, long
inputs and the command line: [docs/questions.md](docs/questions.md).

```
judith models/judith-v2 --questions examples/questions.json --state '{"email": "Win a free phone!"}'
judith models/judith-v2 --questions examples/questions.json --states examples/states.jsonl
```

## How well it works

Compared with [Laya](https://github.com/NandhaKishorM/laya), the closest open model built for the same job: Judith v2 against
Laya's general checkpoint, the multilingual Judith against Laya's multilingual one. Every number is from one run of each model on
the same cases, through its own public call; bold marks a significant difference (paired McNemar test, p < 0.05).

**Entirely new data.** Items posted on or after 2026-12-04, after every model here was released, and used in none of our
earlier tests. Labels come from the sources. The sets and the wording were fixed before any model ran.

| New data (questions) | Judith | Laya |
|---|---|---|
| arXiv paper field (289) | **90.7** | 60.6 |
| news section (217) | 56.7 | **73.7** |
| GitHub issue type (300) | 63.0 | 61.0 |
| Stack Exchange site (172) | 65.7 | 70.9 |
| does the answer fit the question (192) | **77.1** | 60.9 |
| app review stars (300) | **45.0** | 26.7 |
| app review positive (237) | **70.9** | 50.6 |
| documents, arXiv abstracts (160) | 66.9 | 60.0 |
| documents, GitHub issues (160) | 50.0 | 56.9 |
| documents, questions (160) | 60.0 | 63.7 |
| documents, reviews (160) | **77.5** | 54.4 |
| arXiv, three questions per call (867) | **96.2** | 76.8 |
| GitHub issues, three questions per call (900) | **70.2** | 60.4 |
| news section, mean of 12 languages (947; significantly ahead in 4, behind in 0) | 81.2 | 73.6 |
| app review stars, mean of 16 languages (1145; significantly ahead in 12, behind in 0) | 42.4 | 23.5 |
| app review positive, mean of 16 languages (1249; significantly ahead in 15, behind in 0) | 77.8 | 59.0 |
| documents, news, mean of 12 languages (288; significantly ahead in 2, behind in 0) | 64.2 | 53.8 |

**Everything we test**, one line per scope, wins and losses alike:

| | Judith | Laya | Sets ahead / level / behind | Calibration error |
|---|---|---|---|---|
| Public short tests (18 sets): spam, phishing, topics, intents, tickets, guardrails | **76.5** | 70.2 | 8 / 5 / 5 | 0.079 / 0.157 |
| typed-decisions, without training on it: five typed questions per case | **46.7** | 36.1 | 1 / 0 / 0 | 0.127 / 0.175 |
| Items newer than both models (21 sets): papers, news, issues, questions, app reviews | **73.1** | 58.8 | 12 / 7 / 2 | 0.104 / 0.241 |
| Long documents (10 sets): one item hidden among many, 2,000 to 15,000 tokens | 62.7 | 59.6 | 2 / 8 / 0 | 0.253 / 0.264 |
| Decision Index, public part (47 sets): reasoning, tools, NLI, sarcasm, contracts | **57.9** | 35.1 | 32 / 13 / 2 | 0.165 / 0.225 |
| Options in three orders: nine sets; same answer 100.0% / 78.5% | **65.5** | 57.8 | 3 / 4 / 2 | 0.134 / 0.214 |
| 5 to 77 options: Banking77 | **96.6** | 67.2 | 5 / 0 / 0 | 0.057 / 0.238 |
| Yes/no asked in four ways: nine sets; same answer 91.1% / 88.7% | **84.8** | 82.7 | 2 / 5 / 2 | 0.076 / 0.103 |
| Yes/no questions turned around: "Is this a legitimate email?" for "Is this spam?", nine sets; answers fit together 88.2% / 22.6% | **80.0** | 31.8 | 7 / 2 / 0 | 0.119 / 0.565 |
| Fourth new-data test: items since 4 December 2026, scored once | **70.6** | 60.2 | 6 / 2 / 1 | 0.124 / 0.225 |
| Fourth new-data test, long documents: scored once | 63.6 | 58.7 | 1 / 3 / 0 | 0.233 / 0.279 |
| Other languages (77 sets): intents, inference, app reviews in up to 16 languages | **66.9** | 48.6 | 54 / 21 / 0 | 0.109 / 0.371 |
| Fourth new-data test, other languages: news sections and app reviews, scored once | **65.9** | 50.1 | 31 / 13 / 0 | 0.125 / 0.406 |
| Fourth new-data test, long documents in other languages: scored once | **64.2** | 53.8 | 2 / 10 / 0 | 0.246 / 0.407 |

**Where Laya is ahead.** News sections in English (56.7 against 73.7 on the newest items, and behind in the two earlier tests too), support
tickets with ten queues (38.8 against 50.5), flight booking intents (70.5 against 81.5), spam and phishing asked the direct way (90.5 to
98.0 against 96.2 to 99.8), and two sets of the Decision Index (CFColor-preference, GPQA-Diamond). The tickets, Enron spam and phishing sets are
part of Laya's training data. On long documents most sets are level, and neither model can tell whether a long list of issues contains a bug report:
Judith is right in about half of the cases, which is chance. In the other languages Laya is significantly ahead in none of the 131 sets.

**Laya at its best settings.** Laya also has a tournament mode for many options and a newer engine, a frozen 0.8B language model
with a small decision part (`laya.Agent(vegaml=True)`). Set by set against whichever Laya variant scored highest afterwards, Judith is significantly ahead in 65 English sets, level in 60 and behind in
17; in the other languages ahead in 45, level in 86, behind in none. The newer engine is better than Judith at spotting jailbreaks (88.8
against 79.8), spam and phishing (98.8 to 99.8 against 90.5 to 98.0) and whether an app review is positive (76.4 against 70.9 on the newest items). That engine also reads images, audio and video, up to 73,000
tokens; Judith reads text only.

**Questions written by hand.** 442 short questions and logs written after both models were finished, so that neither can have seen them: Judith
81.9% right, Laya 70.8%, Laya's newer engine 63.1%. The lead comes from long logs (86.2 against 57.5) and other languages (short texts: 88.2
against 71.1); on short English texts the difference is not significant (79.0 against 74.5), and Laya is better at sending messages to the right team
(100 against 75).

Full tables and caveats: [docs/results.md](docs/results.md).

## Speed

Milliseconds per case, median, laptop RTX 5060 GPU / 16-thread laptop CPU, through each package's public call:

| GPU | judith-v2 | laya | judith-ml-v2 | laya-ml |
|---|---|---|---|---|
| one question, short text | 37 | 63 | 40 | 44 |
| five questions | 32 | 73 | 38 | 46 |
| 77 options | 41 | 57 | 39 | 45 |
| document, 2,000 tokens | 185 | 475 | 83 | 124 |
| document, 6,000 tokens | 489 | 1,093 | 324 | 341 |
| document, 12,000 tokens | 1,238 | 2,254 | 1,401 | 982 |

| CPU | judith-v2 | laya | judith-ml-v2 | laya-ml |
|---|---|---|---|---|
| one question, short text | 483 | 1,041 | 252 | 434 |
| five questions | 811 | 3,209 | 408 | 1,382 |
| 77 options | 710 | 1,221 | 334 | 540 |
| document, 2,000 tokens | 4,547 | 13,347 | 3,698 | 5,491 |
| document, 6,000 tokens | 14,888 | 35,791 | 19,311 | 13,067 |
| document, 12,000 tokens | 44,759 | 73,856 | 83,276 | 27,970 |

## How it works

- **English model:** [UltraBERT-380M](https://huggingface.co/dmis-lab/UltraBERT-380M), a 32,000-token encoder, taken from the
  decision model [`vllm-sr/vela3.1-fast`](https://huggingface.co/vllm-sr/vela3.1-fast) (Apache-2.0) and trained further
  on 461,046 cases. Vela's input layout and scoring head are kept; much of what this model can do comes from its authors' work.
- **Multilingual model:** [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) (309M parameters), trained by us on inference in
  29 languages and then on 614,363 decision cases.
- **One pass per state:** every question and all of its options go into one sequence, followed by the text. Each option has a
  marker token; its score comes from the option's marker, the question's marker and the mean of the text.
- **Order-blind layout:** the options of a question share position ids and cannot see each other; questions cannot see each other
  either. The order of options and questions carries no signal, and every question is answered as if asked alone.
- **Long texts** are read whole. The model was trained on documents of up to 13,500 tokens with questions such as "is there a
  complaint about X in here?", half of them with the answer no.
- **Calibration:** a temperature per question type, for choices also by the number of options, and a shift for yes/no, all
  chosen on held-out validation data.
- **Training data:** public datasets recast as typed questions. Model card: [docs/model-card.md](docs/model-card.md).

## Limitations

- **Confidence is too high on new kinds of text.** The shipped `accept` cutoffs aim at 90% right. On the newest short English items 84% of the accepted
  choices and 83% of the accepted yes/no answers were right, on long documents 64%. Fit cutoffs on your own examples (`fit_thresholds`) before
  automating anything.
- **Long yes/no questions** ("is there an X somewhere in here?") are right in about 60% to 65% of cases on new long documents.
- **News sections, support queues, spam and phishing** are weaker than Laya's, see above. Do not use Judith as the only filter against phishing.
- **The multilingual model can miss one dangerous sentence among many harmless ones:** in one check the probability of phishing fell from 0.96 for the sentence alone
  to 0.68 after ten harmless sentences and 0.23 after thirty. Ask about each message separately.
- **The multilingual model is slower than Laya's on long texts:** at 12,000 tokens 1.4 times the time on a GPU and three times on a CPU.
- **Star ratings and other ordered levels** are the weakest question type (45% exactly right on 1 to 5 stars). The multilingual model called all of five messages
  of different urgency "not urgent".
- **Text only.** No images, audio or video.
- One training run each; the scores of single sets move by several points between runs.
- Biases of the source datasets carry over, for example what counts as toxic.

## Status

- Weights: not published yet.
- License: not chosen yet. Until a license is added, no rights to use, copy or modify are granted.
- Evaluation: rebuild the fresh test and compare with Laya yourself with the scripts in [eval/](eval/), see
  [docs/evaluation.md](docs/evaluation.md).
