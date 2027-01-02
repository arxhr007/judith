<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/judith-logo-dark.svg">
    <img alt="judith" src="assets/judith-logo.svg" width="400">
  </picture>
</h1>

<p align="center">
  <a href="https://pypi.org/project/judith/"><img alt="pip install judith" src="https://img.shields.io/pypi/v/judith?label=pip&color=5145CD"></a>
  <a href="https://www.npmjs.com/package/judith"><img alt="npm install judith" src="https://img.shields.io/npm/v/judith?label=npm&color=5145CD"></a>
  <a href="https://huggingface.co/collections/arxhr007/judith-6b3954432ccaf6bcc342fa79"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-4%20models-5145CD"></a>
  <a href="https://arxhr007.github.io/judith/"><img alt="Website and docs" src="https://img.shields.io/badge/docs-website-5145CD"></a>
  <a href="LICENSE"><img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-5145CD"></a>
  <a href="https://github.com/arxhr007/judith/actions/workflows/ci.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/arxhr007/judith/ci.yml?branch=main&label=tests"></a>
</p>

**A small, fast decision model.** Give it a text (or JSON) and typed questions: pick one option, yes or no, or a score. It
answers all of them in one call, with a probability for every answer. No LLM call needed.

Made for the small decisions inside apps and agents: routing messages, filtering spam, guardrails, intent, moderation, triage.

**[Try it in your browser](https://arxhr007.github.io/judith/try).** It runs inside the page, so your text stays on your computer.

- **Fast:** about 40 ms per text on a laptop GPU, half a second or less on its CPU.
- **Long texts:** up to 16,384 tokens in one piece.
- **Two models:** [judith-v2](https://huggingface.co/arxhr007/judith-v2) for English,
  [judith-ml-v2](https://huggingface.co/arxhr007/judith-ml-v2) for other languages (tested in 23). Both have a lite version.
- **Learns from your examples** in seconds, without training.
- **Tells you how much you can automate,** measured on [your own examples](docs/questions.md#how-much-can-be-automated).
- **Order does not matter:** shuffling the options never changed an answer in our tests.

## Quick start

In Python, or [in Node.js](#in-nodejs).

```
pip install judith        # Python 3.10+, PyTorch 2.4+
```

```python
import judith

model = judith.load("arxhr007/judith-v2")     # downloaded once from Hugging Face, or a folder; uses the GPU if there is one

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

### In Node.js

```
npm install judith        # Node.js 20+, no Python needed
```

```js
import { load } from "judith";

const model = await load();        // downloads judith-v2-lite once (454 MB), then works offline
const { answers } = await model.predict("My card was charged twice, please refund one.", {
  team: { type: "choice", instructions: "Which team should read it?",
          criteria: { billing: "invoices and payments", "tech support": "bugs and outages", sales: "pricing and buying" } },
});

answers.team.choice;               // "billing"
```

It runs the lite models on the processor. For AI assistants such as Claude there is `npx -y judith mcp`. More: [js/README.md](js/README.md).

### Which model do I get?

Installing brings only the code. The model is downloaded the first time you use it, then kept on your computer.

| You install | You get | Download | For other languages |
|---|---|---|---|
| `pip install judith` | the model you name, here `judith-v2` | 770 MB | `judith-ml-v2` (655 MB) |
| `pip install "judith[onnx]"` | the same, and it also runs the lite models: `judith-v2-lite` | 454 MB | `judith-ml-v2-lite` (549 MB) |
| `npm install judith` | `judith-v2-lite`, unless you name another lite model | 454 MB | `judith-ml-v2-lite` (549 MB) |

## Questions

| Type | You give | You get |
|---|---|---|
| `choice` | options, each with an optional description | `choice`, `probabilities`, `confidence` |
| `noul` (yes/no) | a question, optionally what yes and no mean | `noul` (probability of yes), `answer`, `confidence` |
| `score` | ordered levels, lowest first | `level`, `score` (expected level), `probabilities`, `confidence` |

## What else it does

| | |
|---|---|
| `judith.questions("email")` | [ready-made questions](docs/questions.md#ready-made-questions): email, support, moderation, guard, model_choice |
| `predict_image`, `predict_video` | answers about [pictures and video](docs/questions.md#pictures-and-video), with the help of a small picture model |
| `predict_audio` | answers about a [recording](docs/questions.md#recordings): written down by Whisper, then read by Judith |
| `predict_batch`, `predict_long` | many texts at once; texts beyond 16,384 tokens |
| `fit` | learns from your labelled examples, [300 per workflow took it from 47% to 75%](docs/results.md#4-learning-from-labels) |
| `check` | [tests it on your labelled examples](docs/questions.md#how-much-can-be-automated): how much can run without a person, and what goes wrong |
| `fit_thresholds`, `escalate=` | accept, check or hand over an answer, depending on how sure it is |
| `Router` | sends each text to the English or the multilingual model |
| `judith-serve` | HTTP server with optional API key, Docker images [for all models](Dockerfile) and, much smaller, [for the lite ones](Dockerfile.lite) |
| `POST /v1/systemone` | programs written for TypeSafe's API [can ask Judith](docs/questions.md#programs-written-for-typesafes-api) by changing the address |
| `judith-mcp`, `npx -y judith mcp` | let AI assistants such as Claude [ask Judith](docs/questions.md#ai-assistants-mcp) |
| `npm install judith` | the lite models [in Node.js](js/README.md), without Python |
| `judith.langchain` | Judith as a [LangChain](docs/langchain.md) decision model: picks a language model for each task, checks tool calls |
| `judith-v2-lite` | [runs in about 0.6 GB of memory](docs/questions.md#lite-models-little-memory-no-graphics-card) without a graphics card or PyTorch; also `judith-ml-v2-lite` |
| `judith export-onnx` | makes such versions of your own models |
| `judith` | command line, for example `judith arxhr007/judith-v2 --questions examples/questions.json --states examples/states.jsonl` |

Website: [arxhr007.github.io/judith](https://arxhr007.github.io/judith/). Guide: [docs/questions.md](docs/questions.md). Short programs to start from: [examples/](examples/).

## How good is it?

Percent right, averaged over the sets, next to [Laya](https://github.com/NandhaKishorM/laya), an open model for the same job. Bold where the difference
is statistically significant:

| | Judith | Laya |
|---|---|---|
| **New texts**, posted after 4 December 2026 (9 sets) | **70.6** | 60.2 |
| New texts in other languages (44 sets) | **65.9** | 50.1 |
| New long documents (4 sets) | 63.6 | 58.7 |
| Public short tests: spam, topics, intents, tickets, guardrails (18 sets) | **76.5** | 70.2 |
| Choosing among 5 to 77 options | **96.6** | 67.2 |
| Yes/no questions asked the other way round | **80.0** | 31.8 |

These are averages; single sets differ in both directions. The options test (Banking77) may have been seen by the model judith-v2 started
from; the new texts are newer than all training data. Every set, the rules and the caveats: [docs/results.md](docs/results.md). To repeat the
tests: [docs/evaluation.md](docs/evaluation.md).

### Speed

Milliseconds per text (median), on a laptop with an RTX 5060 and a 16-thread CPU:

| | judith-v2 | judith-ml-v2 |
|---|---|---|
| GPU, short text, one question | 37 | 40 |
| GPU, short text, five questions | 32 | 38 |
| GPU, 6,000 tokens | 489 | 324 |
| GPU, 12,000 tokens | 1,238 | 1,401 |
| CPU, short text, one question | 483 | 252 |
| CPU, 6,000 tokens | 14,888 | 19,311 |

## Know before you use it

- **It is too sure of itself on new kinds of text.** Answers it accepts by default should be right 90% of the time; on new English data it was
  about 83% for short texts and 64% for long ones. Run `check` on your own examples before you automate anything.
- **Weaker subjects:** sections of a newspaper (57% right), support tickets with many similar queues (39%).
- **Not a phishing filter on its own.** It misses scams without the usual words.
- **"Is there an X somewhere in this long document?"** is right only 60% to 65% of the time.
- **The multilingual model can overlook one bad sentence among many harmless ones.** Ask about each message separately.
- **Star ratings and other levels** are its weakest question type (45% exactly right on 1 to 5 stars).
- **Questions in one call influence each other.** On unfamiliar tasks, four extra questions took it from 74% right to 70%. `separate=True`
  avoids that, and short texts on a GPU are read that way by default; [what it costs](docs/questions.md#several-questions-in-one-call).
- It does not reason over many steps and knows only what is in the text.

More in the [model card](docs/model-card.md).

## How it works

All questions and options go in front of the text, in a single pass through an encoder (short texts on a GPU: one for each question). Every option has its own marker, and its score is read
from there. Options cannot see each other and share their positions, so their order carries no signal. Questions cannot see each
other either, but the text sees all of them, so they still [influence each other a little](docs/questions.md#several-questions-in-one-call).
Probabilities are calibrated on separate validation data.

- **judith-v2** continues the training of [vela3.1-fast](https://huggingface.co/vllm-sr/vela3.1-fast), which is built on
  [UltraBERT-380M](https://huggingface.co/dmis-lab/UltraBERT-380M), with 461,046 more cases. Its layout and scoring head come from vela,
  and so does much of its ability.
- **judith-ml-v2** starts from [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base): first inference in 29 languages, then
  614,363 decision cases.

Both were trained on one laptop GPU.

## Licence

Code and model weights: [Apache-2.0](LICENSE). Use, change and share them, also in a business; keep the notices.

Part of the training data has non-commercial terms. What that means for trained weights is legally unsettled, see the
[model card](docs/model-card.md#training-data).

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
