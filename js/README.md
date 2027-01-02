# Judith for Node.js

**A small, fast decision model.** Give it a text and typed questions: pick one option, yes or no, or a score. It answers all of them in one call,
with a probability for every answer. It runs on your own computer, without an LLM call or an account.

```sh
npm install judith
```

```js
import { load } from "judith";

const model = await load();            // downloads 454 MB the first time, then works offline
const { answers } = await model.predict("My card was charged twice, please refund one.", {
  team: { type: "choice", instructions: "Which team should handle this?", criteria: {
    billing: "payments, refunds and invoices",
    technical: "errors and things that do not work",
    sales: "prices and plans before buying",
  } },
  angry: { type: "noul", instructions: "Is the customer angry?" },
  urgency: { type: "score", instructions: "How urgent is it?", criteria: ["can wait", "this week", "today", "right now"] },
});

answers.team.choice;        // one of your options
answers.team.confidence;    // the probability of that option
answers.angry.answer;       // true or false; answers.angry.noul is the probability of yes
answers.urgency.level;      // 0 to 3
```

Needs Node.js 20 or newer on Windows, macOS or Linux. Types for TypeScript are included. The package itself is small, but ONNX Runtime, which it
installs, takes about 300 MB.

## Models

| | |
|---|---|
| `load()` or `load("arxhr007/judith-v2-lite")` | English |
| `load("arxhr007/judith-ml-v2-lite")` | many languages, weaker than the English model on English |
| `load("./folder")` | a lite model on your disk |

Models come from Hugging Face, are checked against their checksum and kept in `.cache/judith` in your home folder (`cacheDir` or the variable
`JUDITH_CACHE` changes that). `revision` fixes a version, `onProgress` reports the download, `threads` limits the processor threads.

## For AI assistants (MCP)

Assistants such as Claude can ask Judith themselves, for example to sort fifty messages without reading each one. In the assistant's settings:

```json
{"mcpServers": {"judith": {"command": "npx", "args": ["-y", "judith", "mcp"]}}}
```

In Claude Code: `claude mcp add judith -- npx -y judith mcp`. Another model goes at the end, such as `arxhr007/judith-ml-v2-lite`. The tools are `decide`
(one text) and `decide_many` (up to 50). They open no files; the model runs on your computer.

## In LangChain.js

`JudithClassifier` from `judith/langchain` is Judith as a LangChain decision model (also install `@langchain/core`). It can pick a language model for
each task of an agent and check its tool calls: [guide and measurements](https://github.com/arxhr007/judith/blob/main/docs/langchain.md).

## Good to know

- Give a probability a limit: `model.predict(text, questions, { minConfidence: 0.8 })` marks answers below it with `abstain: true`, for a person to check.
- In one call the questions influence each other a little. `{ separate: true }` lets each one read the text on its own, which takes longer.
- `questions("support")` returns ready-made questions; also `"email"`, `"moderation"`, `"guard"` and `"model_choice"`.
- A text can also be an object, such as `{ subject, body }`. The questions can refer to its fields.
- `predictBatch(texts, questions)` answers the same questions for a list of texts. `close()` frees the memory.
- This package runs the lite models on the processor. Graphics cards, learning from your examples, long documents in parts, images and audio are in the
  [Python package](https://pypi.org/project/judith/). Its server, `judith-serve`, can be called from any language.

What the questions can look like, how good the answers are and where Judith is weak: https://arxhr007.github.io/judith/

## Development

`npm test` runs what needs no model. `JUDITH_MODELS=FOLDER npm test`, with both lite models in `FOLDER`, also compares with the answers of the Python
package, which `make-answers.py` writes. After a change to `judith/presets.py`, run `make-presets.py`.

Apache-2.0, Aaron Thomas (arxhr007)
