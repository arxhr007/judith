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

## Abstaining

```python
out = model.predict(state, questions, min_confidence=0.85)
out["answers"]["team"]["abstain"]     # True when the answer's confidence is below 0.85
```

The answer is still given; `abstain` tells you to hand the case to a person or a larger model. Because the
confidences are calibrated, the threshold means what it says: of answers given with confidence 0.85, about 85% are
right. Pick it on your own data: a higher threshold escalates more cases and makes fewer mistakes.

## Long inputs

The window is 2,048 tokens including the questions and options. `predict` cuts a longer state at the end and says so
in `usage["truncated"]` and `usage["state_tokens_dropped"]`. `predict_long` reads the whole state instead:

```python
out = model.predict_long(long_report, questions)                 # 512-token windows, 3/4 overlap
out["answers"]["phish"]["window"]   # {"index": 3, "token_start": 1152, "token_end": 1664, "count": 9}
```

- Yes/no takes the window most sure the statement is true (it holds if any part supports it); choice and score take
  the single most confident window. `aggregate="mean"` averages all windows instead.
- Windows default to 512 tokens: the model was trained on texts of a few hundred tokens, and one decisive sentence
  gets diluted in a very long window. A phishing sentence hidden in a 5,000-token report scores P(true) 0.92 with
  512-token windows and 0.79 with 2,000; the report without it scores 0.12.
- The windows run in shared batches; a 5,000-token document takes under a second on a laptop GPU.
- The deciding window's confidence is that window's, not a calibrated number for the whole document: with many
  windows, the yes/no maximum drifts upwards even without a signal.

## HTTP server

```
judith-serve models/judith-v1 --port 8000          # listens on 127.0.0.1 unless --host is given
curl -X POST localhost:8000/predict -d '{"state": "Win a free phone!", "questions": {"spam": {"type": "noul", "instructions": "Is this spam?"}}}'
```

Endpoints: `GET /health`, `POST /predict`, `POST /predict_batch` (`"states": [...]`), `POST /predict_long`
(`"window"`, `"stride"`, `"aggregate"`). Every POST also takes `"fast"` and `"min_confidence"`. Errors return
`{"error": "..."}` with status 400. There is no authentication: put it behind your own gateway before exposing it.

Docker (CPU; the model folder is mounted, not built in):

```
docker build -t judith .
docker run --rm -p 8000:8000 -v /path/to/judith-v1:/model:ro judith
```

## Command line

```
judith MODEL --questions questions.json --state '{"email": "..."}'      # one state, pretty JSON out
judith MODEL --questions questions.json --states states.jsonl --fast    # one state per line, one JSON per line out
```

Options: `--device cuda|cpu`, `--fast`, `--cpu-bf16`, `--min-confidence X`, `--long` (with `--state`). A line that
is not valid JSON is used as plain text.

## Moving from Laya

`model.system_one(state, questions)` is an alias of `predict` and takes the same question dictionaries;
`predict_long` and `min_confidence` work like Laya's. Differences: Judith's answer for a yes/no question carries
`answer` (bool) next to `noul`; abstaining is a flag on each answer (`abstain`) rather than an act head; `usage` reports
truncation but not token counts for the questions.
