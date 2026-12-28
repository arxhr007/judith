# Questions, answers and the API

## Loading

```python
import judith
model = judith.load("models/judith-v1")              # local model folder
model = judith.load("models/judith-v1", device="cpu")  # force CPU; cpu_bf16=True for bfloat16 on CPU
```

`judith.load` also takes a Hugging Face model id (downloaded once, then cached) once weights are published.

## The state

A string, a JSON object or a list. Objects are serialised as JSON, so field names are visible to the model and can be
referred to in instructions with backticks: ``"Is `body` a complaint?"``.

## Question types

```python
questions = {
    "spam": {"type": "noul", "instructions": "Is this email spam?"},
    "phish": {"type": "noul", "instructions": "Is this a phishing attempt?",
              "criteria": {"false": "a legitimate email (even if promotional)", "true": "phishing, scam or fraud"}},
    "team": {"type": "choice", "instructions": "Which team should handle it?",
             "criteria": {"billing": "invoices, charges, refunds", "tech": "bugs and outages", "sales": ""}},
    "urgency": {"type": "score", "instructions": "How urgent is it?",
                "criteria": ["not urgent", "somewhat urgent", "very urgent"]},
}
```

- **choice:** `criteria` maps each option to a short description (or `""`). Up to dozens of options work; all of them
  share the window.
- **noul (yes/no):** `criteria` is optional and describes what false and true mean.
- **score:** `criteria` is a list of ordered levels, lowest first.

Question ids are yours; answers come back under the same ids.

## Answers

```python
out = model.predict(state, questions)
out["answers"]["team"]     # {"type": "choice", "choice": "billing", "probabilities": {...}, "confidence": 0.93}
out["answers"]["spam"]     # {"type": "noul", "noul": 0.04, "answer": False, "confidence": 0.96}
out["answers"]["urgency"]  # {"type": "score", "score": 1.3, "level": 1, "legend": {...}, "probabilities": {...}, ...}
out["usage"]               # {"state_tokens": 35, "state_tokens_dropped": 0, "truncated": False}
```

- `noul` is P(true). `confidence` is the probability of the answer given.
- `score` is the expected level (probability-weighted); `level` is the most likely one.
- Probabilities are calibrated on held-out data: of answers given with confidence 0.8, about 80% are right.

## Options

| Argument | Default | Effect |
|---|---|---|
| `fast` | `False` | Read the input once (given order) instead of twice (given and reversed, averaged). About 2x faster; gave the same answers on all 420 cases checked. |
| `calibrate` | `True` | `False` returns the raw model softmax. |
| `batch_size` (`predict_batch`) | 4 | States per forward pass. |

## Many inputs

```python
results = model.predict_batch([state1, state2, state3], questions)
```

Same questions for every state; one result per state, in order.

## Long inputs

The window is 2,048 tokens including the questions and options. A longer state is cut at the end and
`usage["truncated"]` is `True`, with `usage["state_tokens_dropped"]` saying how much was lost. Ask about the part
that matters, or split the text and combine the answers yourself.

## Command line

```
judith MODEL --questions questions.json --state '{"email": "..."}'      # one state, pretty JSON out
judith MODEL --questions questions.json --states states.jsonl --fast    # one state per line, one JSON per line out
```

Options: `--device cuda|cpu`, `--fast`, `--cpu-bf16`. A line that is not valid JSON is used as plain text.

## Moving from Laya

`model.system_one(state, questions)` is an alias of `predict` and takes the same question dictionaries. Differences:
Judith's answer for a yes/no question carries `answer` (bool) next to `noul`; there is no `action` / act head;
`usage` reports truncation but not token counts for the questions.
