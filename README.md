<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/judith-wordmark-dark.svg">
    <img alt="judith" src="assets/judith-wordmark.svg" width="320">
  </picture>
</h1>

**A small, fast decision model.** Give it a text (or JSON) and typed questions: pick one option, yes or no, or a score. It
answers all of them in one pass, with a probability for every answer. No LLM call needed.

Made for the small decisions inside apps and agents: routing messages, filtering spam, guardrails, intent, moderation, triage.

- **Fast:** about 40 ms per text on a laptop GPU, half a second or less on its CPU.
- **Long texts:** up to 16,000 tokens in one piece.
- **Two models:** `judith-v2` for English, `judith-ml-v2` for other languages (tested in 23).
- **Learns from your examples** in seconds, without training.
- **Order does not matter:** shuffling the options never changed an answer in our tests.

## Quick start

```
pip install .        # from a clone of this repository; Python 3.10+, PyTorch 2.4+
```

```python
import judith

model = judith.load("models/judith-v2")       # a model folder; uses the GPU if there is one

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

out["answers"]["team"]["choice"]       # "billing"
out["answers"]["spam"]["noul"]         # 0.04, the probability of yes
out["answers"]["urgency"]["level"]     # 0, the most likely level
```

> The model weights are not published yet, see [Status](#status).

## Questions

| Type | You give | You get |
|---|---|---|
| `choice` | options, each with an optional description | `choice`, `probabilities`, `confidence` |
| `noul` (yes/no) | a question, optionally what yes and no mean | `noul` (probability of yes), `answer`, `confidence` |
| `score` | ordered levels, lowest first | `level`, `score` (expected level), `probabilities`, `confidence` |

The format is that of [Laya](https://github.com/NandhaKishorM/laya)'s `system_one`, which also exists here as another name for
`predict`, so code written for Laya can switch with little or no change.

## What else it does

| | |
|---|---|
| `predict_batch`, `predict_long` | many texts at once; texts beyond 16,000 tokens |
| `fit` | learns from your labelled examples, [300 per workflow took it from 47% to 75%](docs/results.md#4-learning-from-labels) |
| `fit_thresholds`, `escalate=` | accept, check or hand over an answer, depending on how sure it is |
| `Router` | sends each text to the English or the multilingual model |
| `judith-serve` | HTTP server with optional API key, [Dockerfile](Dockerfile) included |
| `judith export-onnx` | runs without PyTorch |
| `judith` | command line, for example `judith models/judith-v2 --questions examples/questions.json --states examples/states.jsonl` |

Guide: [docs/questions.md](docs/questions.md).

## How good is it?

Compared with [Laya](https://github.com/NandhaKishorM/laya), the closest open model for the same job. Judith is ahead overall, not
everywhere. Percent right, averaged over the sets; bold where the difference is statistically significant:

| | Judith | Laya |
|---|---|---|
| **New texts**, posted after 4 December 2026 (9 sets) | **70.6** | 60.2 |
| New texts in other languages (44 sets) | **65.9** | 50.1 |
| New long documents (4 sets) | 63.6 | 58.7 |
| Public short tests: spam, topics, intents, tickets, guardrails (18 sets) | **76.5** | 70.2 |
| Choosing among 5 to 77 options | **96.6** | 67.2 |
| Yes/no questions asked the other way round | **80.0** | 31.8 |

Laya also has other modes. Against whichever of them did best on each set, picked afterwards:

| | Judith ahead | Level | Laya ahead |
|---|---|---|---|
| English | 65 | 60 | 17 |
| Other languages | 45 | 86 | 0 |

**Where Laya is better:** English news sections (73.7 against 56.7), support tickets with ten queues (50.5 against 38.8), flight requests
(81.5 against 70.5), spam and phishing (96 to 100 against 90 to 98). Its newer engine is also better at spotting jailbreaks (88.8 against
79.8) and reads images, audio and video; Judith reads text only.

Some public sets may have been seen by one model or the other during training; the new
texts are newer than Laya's models, the models we started from and our training data. Every set, every
caveat and the rules we followed: [docs/results.md](docs/results.md). To repeat the comparison: [docs/evaluation.md](docs/evaluation.md).

### Speed

Milliseconds per text (median), on a laptop with an RTX 5060 and a 16-thread CPU:

| | judith-v2 | Laya | judith-ml-v2 | Laya multilingual |
|---|---|---|---|---|
| GPU, short text, one question | **37** | 63 | **40** | 44 |
| GPU, short text, five questions | **32** | 73 | **38** | 46 |
| GPU, 6,000 tokens | **489** | 1,093 | **324** | 341 |
| GPU, 12,000 tokens | **1,238** | 2,254 | 1,401 | **982** |
| CPU, short text, one question | **483** | 1,041 | **252** | 434 |
| CPU, 6,000 tokens | **14,888** | 35,791 | 19,311 | **13,067** |

## Know before you use it

- **It is too sure of itself on new kinds of text.** Answers it accepts by default should be right 90% of the time; on new English data it was
  about 83% for short texts and 64% for long ones. Set your own cutoffs with `fit_thresholds` before you automate anything.
- **Not a phishing filter on its own.** It misses scams without the usual words.
- **"Is there an X somewhere in this long document?"** is right only 60% to 65% of the time.
- **The multilingual model can overlook one bad sentence among many harmless ones.** Ask about each message separately.
- **Star ratings and other levels** are its weakest question type (45% exactly right on 1 to 5 stars).
- It does not reason over many steps and knows only what is in the text.

More in the [model card](docs/model-card.md).

## How it works

All questions and options go in front of the text, in a single pass through an encoder. Every option has its own marker, and its score is read
from there. Options cannot see each other and share their positions, so their order carries no signal; questions cannot see each
other either, so each is answered as if asked alone. Probabilities are calibrated on separate validation data.

- **judith-v2** continues the training of [vela3.1-fast](https://huggingface.co/vllm-sr/vela3.1-fast), which is built on
  [UltraBERT-380M](https://huggingface.co/dmis-lab/UltraBERT-380M), with 461,046 more cases. Its layout and scoring head come from vela,
  and so does much of its ability.
- **judith-ml-v2** starts from [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base): first inference in 29 languages, then
  614,363 decision cases.

Both were trained on one laptop GPU.

## Status

The code is ready to use. The model weights (767 MB and 621 MB) are not published yet.

## Licence

- **Code:** [Apache-2.0](LICENSE).
- **Model weights:** [CC BY-NC 4.0](LICENSE-MODELS). Free to use, share and change with credit, not for commercial use. Part of the training
  data is non-commercial too, see the [model card](docs/model-card.md#training-data).

Parts by others keep their own licences, see [NOTICE](NOTICE).

## Credit

Judith by **Aaron Thomas ([arxhr007](https://github.com/arxhr007))**. Thanks to the makers of vela3.1-fast, UltraBERT and mmBERT, and
to Laya for the question format.

```bibtex
@software{judith,
  author = {Thomas, Aaron},
  title  = {Judith: a small, fast decision model},
  year   = {2027},
  url    = {https://github.com/arxhr007/judith}
}
```
