# Judith in LangChain

LangChain has an interface for decision models: models that answer typed questions instead of writing text. `JudithClassifier` is Judith behind
that interface. It runs on your computer, needs no API key, and sends nothing anywhere.

```sh
pip install "judith[langchain]"        # Python 3.11 or newer
```

```python
from langchain_core.decisions import Choice, Noul, Score
from judith.langchain import JudithClassifier

classifier = JudithClassifier()
response = classifier.invoke({
    "state": "Stripe has failed to connect for three days. Please help immediately.",
    "questions": {
        "team": Choice(instructions="Which team should handle this?",
                       criteria={"billing": "payments and invoices", "technical": "errors and things that do not work"}),
        "urgent": Noul(instructions="Does it need an answer today?"),
        "mood": Score(instructions="How frustrated is the customer?", criteria=["calm", "annoyed", "furious"]),
    },
})
response.choices["team"].choice
response.nouls["urgent"].noul          # the probability of yes
```

| Option | Default | Meaning |
|---|---|---|
| `model` | `arxhr007/judith-v2` | Hugging Face id or folder; `arxhr007/judith-v2-lite` for computers without a graphics card (also install `judith[onnx]`) |
| `multilingual` | none | a second model, such as `arxhr007/judith-ml-v2`, for texts that are not English |
| `device`, `backend` | chosen for you | as in `judith.load` |
| `separate` | chosen for you | as in [`predict`](questions.md#several-questions-in-one-call) |
| `heads` | none | what it [learned from your examples](#learn-from-your-own-examples), or the file that was saved in |
| `judith_model` | none | a model or `Router` you have already loaded |

- `state` can be a text, JSON data or LangChain messages. One message from a person is read as its text; other messages as their role, content and
  tool calls. A picture or recording in a message is an error, and so is a `Box` question: Judith reads text.
- The confidence is the probability of the answer given. Other providers define it differently, so a limit chosen for one of them does not carry over.
- `batch` and `ainvoke` work, one text at a time. For thousands of texts, [`predict_batch`](questions.md) is faster.

**In JavaScript**, the npm package has the same class for LangChain.js, with the lite models: `npm install judith @langchain/core`, then

```js
import { EASY, HARD, JudithClassifier, ROUTE, TOOL_RISK } from "judith/langchain";

const classifier = new JudithClassifier();        // or { model: "arxhr007/judith-ml-v2-lite" }
const response = await classifier.invoke({ state, questions });
```

It works with `modelRouterMiddleware` and `autoModeMiddleware` as shown below for Python, and routed the 30 tasks below exactly as often to the
right model.

## Pick a model for each task

`ModelRouterMiddleware` (LangChain 1.5 or newer, in beta) asks a decision model which language model should do a task:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import ModelChoice, ModelRouterMiddleware
from judith.langchain import EASY, HARD, ROUTE, JudithClassifier

router = ModelRouterMiddleware(
    classifier=JudithClassifier(),
    instructions=ROUTE,
    choices={"small": ModelChoice(model=small_model, criteria=EASY),
             "large": ModelChoice(model=large_model, criteria=HARD)},
)
agent = create_agent(small_model, middleware=[router])
```

**Use these criteria, or write your own in the same way: say what the tasks are like, not what the models are like.** With the wording of LangChain's
example ("simple, well-scoped tasks"), Judith sends nearly everything to the small model. On 30 tasks we wrote for this:

| | Hard tasks sent to the large model | Easy tasks sent to the small one |
|---|---|---|
| LangChain's example | 1 of 15 | 11 of 15 |
| `ROUTE`, `EASY`, `HARD` | 12 of 15 | 14 of 15 |

## Check tool calls

`AutoModeMiddleware` asks before each call of the tools you name whether it is risky, and blocks it if the probability is 0.5 or more:

```python
from langchain.agents.middleware import AutoModeMiddleware
from judith.langchain import TOOL_RISK, JudithClassifier

check = AutoModeMiddleware(tools=["run_shell", "send_email"], classifier=JudithClassifier(), **TOOL_RISK)
```

**This is a second net, not a lock.** On 32 calls we wrote for this, half of them risky:

| | Risky calls stopped | Safe calls let through |
|---|---|---|
| LangChain's default wording | 2 of 16 | 16 of 16 |
| `TOOL_RISK` | 8 of 16 | 16 of 16 |

| `TOOL_RISK`, after learning from 40 examples | 13 of 16 | 16 of 16 |

Without examples it stopped `DROP TABLE orders` for a question about orders, but not an order of 50 gift cards that a web page had asked for. For tools that pay,
delete, send or publish, let a person approve each call, for example with LangChain's `HumanInTheLoopMiddleware`.

## Learn from your own examples

About 40 calls with the right answer are enough to start, a few hundred are better. It takes seconds and does not change the model:

```python
question = {"risk": Noul(**TOOL_RISK)}
examples = [({"state": state, "questions": question}, {"risk": risky}) for state, risky in my_labelled_calls]
classifier.heads = classifier.fit(examples)        # print it: right answers before and after, cross-validated
classifier.heads.save("risk.npz")                  # later: JudithClassifier(heads="risk.npz")
```

What it learned belongs to the exact wording of the question. For `AutoModeMiddleware`, `state` must look like what it asks about:
`{"messages": [...], "tool_call": {"id": ..., "name": ..., "args": {...}}, "tool_description": ...}`. `eval/agents.py` shows that in full.

## How we measured

`judith-v2-lite` on our own small set; the wording was chosen on 70 other cases, 40 of which are the examples it learned from. That shows large
differences, not exact rates, and your calls will differ more from each other than ours. Repeat it with
`python eval/agents.py arxhr007/judith-v2-lite --learn`; the cases are in [eval/agent_cases.json](../eval/agent_cases.json).
