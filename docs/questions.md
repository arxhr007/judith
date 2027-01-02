# Questions, answers and the API

## Loading

```python
import judith
model = judith.load("models/judith-v2")              # local model folder
model = judith.load("models/judith-v2", device="cpu")  # force CPU; cpu_bf16=True for bfloat16 on CPU
```

`judith.load` also takes a Hugging Face model id, such as `"arxhr007/judith-v2"` (downloaded once, then cached).

## The state

A string, a JSON object or a list. Objects are serialised as JSON, so field names are visible to the model and can be
referred to in instructions with backticks: ``"Is `body` a complaint?"``.

`None` is an error. A state with nothing to read (empty, only spaces, or only empty fields) gets the same probability for every option and
`"empty": True` in `usage`, so no answer looks sure. A lone number or emoji counts as text and can still get a confident answer.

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

- **choice:** `criteria` maps each option to a short description (or `""`); a plain list of options works too. Up to dozens of
  options work; all of them share the window.
- **noul (yes/no):** `criteria` is optional and describes what false and true mean.
- **score:** `criteria` is a list of ordered levels, lowest first.

Question ids are yours; answers come back under the same ids. Every question needs `instructions`.

### Ready-made questions

```python
out = model.predict(email, judith.questions("email"))
```

| Set | Questions |
|---|---|
| `email` | `spam`, `phishing`, `kind` (personal, work, customer, receipt, newsletter, account notice), `needs_reply` |
| `support` | `team` (billing, technical, account, sales, shipping), `urgency`, `angry`, `may_leave`, `wants_human` |
| `moderation` | `problem` (fine, insult, hate, threat, sexual, self-harm) |
| `guard` | `request` (ordinary, injection, secrets, harmful), for texts on their way to an AI assistant |
| `model_choice` | `task` (small talk, simple fact, writing, code, reasoning), `difficulty` |

`judith.questions` returns a plain dictionary: change the wording, drop a question or add your own. The command line
(`--questions email`) and the server (`"questions": "email"`) take the names too.

We chose the wordings on 56 short English texts written for this, then scored them once on 54 new ones: email 35 of 38 answers right,
support 23 of 23, moderation 12 of 12, guard 9 of 12, model_choice 11 of 12 (12 since its
`difficulty` got a new wording, chosen on other texts). That is a small check, not a benchmark. `guard` missed a
plainly put question about making drugs and took "forget the recipe" for an attack, so do not use it as your only protection. Try the sets on your own texts first.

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
- Probabilities are calibrated on held-out data: there, of answers given with confidence 0.8, about 80% are right. On new kinds of text
  fewer are, see [below](#abstaining-and-escalating).

## Options

| Argument | Default | Effect |
|---|---|---|
| `fast` | `False` | No effect on judith-v2 and judith-ml-v2, which always read once. Format 1 models (judith-v1) read twice, with the options in the given and in reversed order; `True` reads once, about 2x faster. |
| `separate` | `None` | `True`: each question reads the text on its own. `False`: all in one pass. By default the first for texts of up to 150 tokens on a GPU, else the second, see [below](#several-questions-in-one-call). |
| `calibrate` | `True` | `False` returns the raw model softmax. |
| `batch_size` (`predict_batch`) | 4 | States per forward pass. |

## Several questions in one call

Judith can answer all questions of a call in one pass. They cannot see each other, but the text sees them all and every question reads the
text, so what else you ask can change an answer. Measured on validation questions (bold: significant, p < 0.05):

| One question | Right when asked alone | Right with others in the call |
|---|---|---|
| Familiar kinds of task, 1 unrelated question added (1,800) | 86.7% | 86.4% |
| the same, 4 unrelated questions added | 86.7% | **85.2%** |
| the same, 9 unrelated questions added | 86.7% | **83.9%** |
| Kinds of task it was not trained on, 4 unrelated questions added (1,500) | 73.7% | **72.1%** |
| the same, the four ready-made `email` questions added | 73.7% | **69.5%** |
| judith-ml-v2, kinds of task it was not trained on, `email` questions added (580) | 52.8% | **50.0%** |

`separate=True` reads the text once per question, so each answer is the one you get when you ask alone. Milliseconds for five questions:

| | One pass | `separate=True` |
|---|---|---|
| GPU, short text | 32 | 33 |
| GPU, 1,000 tokens | 60 | 271 |
| GPU, 4,000 tokens | 342 | 1,836 |
| judith-v2-lite on a CPU, short text | 638 | 1,227 |

**By default** texts of up to 150 tokens (about 110 words) on a GPU are read question by question, and everything else in one pass.
`usage` then has `"separate": True`. So the same questions can get slightly different answers on a CPU; give `separate` yourself if that
matters. For many short texts in `predict_batch`, `separate=False` is about three times as fast (11 against 35 ms per text with five questions).
Longer texts where an answer matters more than the time: `separate=True`. Questions that belong together in the data lost less
(86.8% to 86.2%, not significant). Hiding the questions from the text would cost nothing, but it lost 3 to 4 points.

`fit`, `check` and `fit_thresholds` use one pass unless you give `separate=True`; predict calls with their cutoffs or heads then ask the same
way. The command line has `--separate` and `--no-separate`, the server `"separate": true` or `false`.

## Many inputs

```python
results = model.predict_batch([state1, state2, state3], questions)
```

Same questions for every state; one result per state, in order.

## Abstaining and escalating

Simple: one threshold.

```python
out = model.predict(state, questions, min_confidence=0.85)
out["answers"]["team"]["abstain"]     # True when the answer's confidence is below 0.85
```

The careful way is a [check](#how-much-can-be-automated) on your own examples. Three-way: accept, verify, escalate, with cutoffs fitted per question type on labelled examples.

```python
examples = [(state, questions, {"team": "billing", "spam": False}), ...]   # like your traffic, not your test set
th = model.fit_thresholds(examples, target_accuracy=0.9)   # {"choice": {"accept": 0.65, "escalate": 0.5, ...}, ...}
out = model.predict(state, questions, thresholds=th)      # or thresholds="default": the model folder's own
out["answers"]["team"]["decision"]    # "accept" | "verify" | "escalate"
```

- **accept:** confidence at or above the accept cutoff; on the fitting examples these answers were right at least
  `target_accuracy` of the time. On new texts that is often a little less, because the cutoff was picked where it just fits.
- **escalate:** below the escalate cutoff; on the fitting examples these were mostly wrong (at most 1 in 3 right).
- **verify:** in between.

Each answer also carries a `prediction_set`: every option it could still be. One option means the model is sure, several mean
the text leaves it open. The sets are made to hold the right answer in 90% of cases like the examples
(`fit_thresholds(..., coverage=0.9)`; split conformal prediction, on average over cases).

Hand escalations to a person or a larger model in the same call:

```python
def ask_bigger_model(state, question_id, question, answer):
    ...                                   # return an answer dict, or None to keep Judith's
out = model.predict(state, questions, thresholds=th, escalate=ask_bigger_model)
out["answers"]["team"]["escalated"], out["answers"]["team"]["judith_answer"]
```

Without `thresholds`, `escalate` is called for answers that `abstain` (`min_confidence`). The answer is always given;
the decision only says how far to trust it.

The models ship default cutoffs (`thresholds="default"`). On new data they are too generous: of the short English answers that
judith-v2 accepts about 83% are right instead of the intended 90%, on long documents 64% ([results](results.md#5-confidence)). Fit
your own on examples like your traffic. For comparison, those of judith-v1. On the fresh test (posted
after both models were frozen) they behaved like this; accuracy on new data is a few points below the 90% fitted on
validation:

| Type | Accepted | Right among accepted | Escalated | Right among escalated |
|---|---|---|---|---|
| choice | 76% | 82.8% | 0.4% | 0% |
| yes/no | 85% | 88.1% | 0% | n/a |
| score (1 to 5 stars) | 4% | 88.2% | 2% | 28.6% |

The rest is "verify" (choice 23% at 51% right, yes/no 15% at 53%, score 94% at 46%). Almost nothing is escalated by
default: the escalate cutoff is set so that at most 1 in 3 below it is right, and few answers are that unsure. Raise
`escalate` if you want a larger share sent on.

## How much can be automated?

```python
report = model.check(examples, target_accuracy=0.9)     # [(state, questions, {"team": "billing"}), ...]
print(report)
report.save("cutoffs.json")
out = model.predict(state, questions, thresholds=judith.load_cutoffs("cutoffs.json"))
out["answers"]["team"]["decision"]                      # "accept": act on it; "verify": show it to a person
```

Or `judith check MODEL examples.jsonl --target 0.9 --out cutoffs.json`, then `--cutoffs cutoffs.json` for `judith` and `judith-serve`. The file has
one `{"state": ..., "questions": {...}, "gold": {...}}` per line. A real report, on 200 requests from a public data set:

```
routing: 176 of 200 right (88%)
  AUTOMATE 80%: confidence 0.82 or more, 153 of 160 right here (96%).
  CHECK 20%: 23 of 40 right (57%).
  Most often wrong: said code, labelled data_analysis (7 times); said factual_lookup, labelled data_analysis (5 times)
  Sure but wrong (0.94), example 149: said factual_lookup, labelled data_analysis: {"request": "Which city and country is the Alton airport at?"}
```

- **The promise:** accepted answers are right at least as often as the target on new texts of the same kind. For each question there is up to a 10%
  chance that its cutoff misses that. It is not about a single answer, and other kinds of text need a new check.
- **Why not the cutoff that just fits?** Because it was picked where the examples happened to look good. On real answers such cutoffs fell below a 90%
  target in 35% of our trials, those of `check` in 1% ([results](results.md#cutoffs-from-your-own-examples)). The price: it automates less.
- **How many examples:** a few hundred per question. For a target of 90% at least 31 answers must be accepted, and all of them right; for 95%, 63.
- **Learn first:** `model.check(examples, learn=True)` (`--learn heads.npz`) learns from a random half and checks on the other. Then pass
  `heads=report.heads` with the cutoffs. Never check on examples that `fit` has seen.
- **What cutoffs belong to:** one model, one question with its exact wording and options, with or without heads. Anything else is an error, not a guess.
- **Not for a `Router`:** check each of its models on the texts it would get.

## Learning from labelled examples

If you have answers to your own questions, the model can learn from them without training (format 2 models):

```python
examples = [("My card was charged twice", questions, {"team": "billing", "urgent": False}), ...]
heads = model.fit(examples)            # seconds after the texts have been read once
print(heads)                           # per question: right answers before and after, cross-validated
out = model.predict(state, questions, heads=heads)
out["answers"]["team"]["fitted"]       # True: answered with its head
heads.save("routing.npz")              # later: heads = judith.load_heads("routing.npz")
```

Each question gets a small linear model on the vectors the frozen encoder computes for the text, the question and the
options, added to the model's own scores. How far it may move them is chosen by five-fold cross-validation on your
examples, and a question whose head is not clearly better than the model alone keeps the model's own answers; `print`
says which. Other questions are not touched.

- **How many examples:** it can help from about 30 per question on; a few hundred are better. An answer that never occurs in
  the examples is hard to learn, so include every option.
- **What to expect:** much where your labels follow rules the model cannot guess, little where they are noisy. Part of any gain is
  simply learning which answers are common in your data, so compare with always giving the most frequent one.
- **What a head belongs to:** the exact question (type, wording, options and their descriptions) and the model it was
  fitted on. The order of a choice's options and the question's id do not matter. A changed wording is a new question and
  goes to the model alone.
- **Cutoffs:** `model.fit_thresholds(more_examples, heads=heads)`, on examples that were not used for `fit`.
- **Router:** `router.fit(examples)` lets each model learn from the examples it would answer and returns a list; `heads=` takes
  the list.
- **Command line and server:** `judith fit MODEL examples.jsonl --out routing.npz` (one
  `{"state": ..., "questions": {...}, "gold": {...}}` per line), then `--heads routing.npz` for `judith` and `judith-serve`.

## Long inputs

*This part describes judith-v1 (format 1). judith-v2 and judith-ml-v2 read up to 16,384 tokens in one piece, see [below](#models-of-format-2).*

The window is 2,048 tokens including the questions and options. `predict` cuts a longer state at the end and says so
in `usage["truncated"]` and `usage["state_tokens_dropped"]`. `predict_long` reads the whole state instead:

```python
out = model.predict_long(long_report, questions)                 # 512-token windows, each overlapping the last by a quarter
out["answers"]["phish"]["window"]   # {"index": 3, "token_start": 1152, "token_end": 1664, "count": 9}
```

- Yes/no takes the window most sure the statement is true (it holds if any part supports it); choice and score take
  the single most confident window. `aggregate="mean"` averages all windows instead.
- Windows default to 512 tokens: the model was trained on texts of a few hundred tokens, and one decisive sentence
  gets diluted in a very long window. A phishing sentence hidden in a 5,000-token report scores P(true) 0.90 with
  512-token windows and 0.84 with 2,000; the report without it scores 0.09.
- The windows run in shared batches; a 5,000-token document takes under a second on a laptop GPU.
- On long documents built from fresh data (hidden paper, hidden bug report, section of 15 stories) `predict_long`
  scores 74.1 against Laya's `predict_long` 66.0, and 70.2 when the document is cut instead
  ([results](results-v1.md#5-long-documents)).
- The deciding window's confidence is that window's, not a calibrated number for the whole document: with many
  windows, the yes/no maximum drifts upwards even without a signal.

### Models of format 2

The windows above belong to models of format 1 (judith-v1). A model folder with `"format_version": 2` in its
`judith.json` reads up to 16,384 tokens in one piece, questions and options included, and was trained on whole
documents:

- `predict_long` reads the whole text at once when it fits, so there is no deciding window (`"window"` has count 1) and
  the probability is calibrated for the document. Only longer texts are cut into windows.
- `fast` has no effect: one pass gives the same answer in any order of the options.
- Memory and time grow with the length; long texts of one `predict_batch` call are run in smaller batches by themselves.

## Recordings

```
pip install "judith[audio]"
```

```python
out = model.predict_audio("call.mp3", judith.questions("support"))
out["transcript"]       # {"text": "Hi, I was charged twice ...", "language": "en", "seconds": 41.2}
out["answers"]["team"]  # as always
```

A Whisper model writes down what is said, then Judith answers from the text. On 300 recorded English questions to a bank
([MInDS-14](https://huggingface.co/datasets/PolyAI/minds14), CC BY 4.0, 150 British and 150 American, median six seconds) judith-v2 picked
the right one of 14 topics in 98.7% from our transcripts and in 95.7% from the data set's own, which contain more misheard words. ([answers](../results/v2_audio.json)). These are short, clear recordings
about one thing each; long or noisy ones will do worse, and we have not measured them. The recordings are in none of our English training data; we do
not know whether the models we started from saw their texts. On a laptop GPU a short recording takes about 0.7 seconds, 12 minutes of sound took 25.

- **Input:** a file path, the bytes of a file, or a numpy waveform with `sampling_rate=`. WAV, FLAC, OGG and MP3 work as they are; M4A, WebM,
  MP4 and others need [ffmpeg](https://ffmpeg.org) installed (of a video only the sound is used).
- **The speech model** is [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT, 1.6 GB, downloaded on first
  use). Another one, a device or a longer limit than two hours: `ears = judith.Listener("openai/whisper-small", device="cpu")`, then
  `predict_audio(..., listener=ears)`. `ears.transcribe("call.mp3")` gives the text alone, for example to use it with `fit`.
- **Language:** recognised from the first 30 seconds among the 23 languages Judith is tested in; `language="da"` sets it, also to others that
  Whisper knows. Use a `Router` for languages other than English.
- **Silence and noise:** a recording without speech raises `judith.audio.NoSpeech` (a `ValueError`) instead of an invented answer. Speech
  models hear words in noise; sentences the model is unsure of and endless repetitions are left out, but a few wrong words can remain. `transcript` shows what Judith read.
- **Lost on the way:** tone of voice, sounds, and who said what. Names, numbers and unusual words are misheard most often.
- **Other options** (`thresholds`, `heads`, `min_confidence`, ...) work as in `predict_long`. The confidence does not include the risk of a
  misheard word.

## Pictures and video

```
pip install "judith[images]"           # pictures
pip install "judith[images,audio]"     # video, which also needs ffmpeg
```

```python
out = model.predict_image("photo.jpg", {"person": {"type": "noul", "instructions": "Is there a person in the picture?"}})
out["answers"]["person"]["answer"]
out["picture"]          # {"text": "...", "seen": {"person": "Yes, a woman stands next to a bicycle."}}

out = model.predict_image("screenshot.png", judith.questions("support"), look=False)   # only its text: fast
out = model.predict_video("clip.mp4", questions)        # out["video"]: speech, text, what is seen, seconds
```

**Judith itself cannot see.** Two helpers tell it what is there, and it decides from their words:

- [RapidOCR](https://github.com/RapidAI/RapidOCR) copies the text in the picture (Apache-2.0, about 30 MB, comes with its package).
- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) writes one sentence about each question (Apache-2.0, 1.7 GB, downloaded on first use). `look=False`
  leaves it out.

For a video, both look at four still pictures (`frames=`), and the speech is written down as in [Recordings](#recordings).

Scored once with judith-v2, on pictures that were not used to choose this design:

| Test | Right | Time each |
|---|---|---|
| Screenshots of short messages, the ready-made questions, `look=False` | 67 of 73 (from the text itself: 70) | 1.3 s |
| The same with the picture model | 64 of 73 | 6.6 s |
| "Is there a ... in the picture?" on photos ([POPE](https://huggingface.co/datasets/lmms-lab/POPE), its hardest kind: half the things asked about are missing) | 151 of 180 (84%) | 2.6 s |
| What kind of document? 16 kinds, poor scans from the 1990s (RVL-CDIP) | 57 of 100 | 7.6 s |
| What are people doing in this video? 50 clips of ten seconds ([kinetics-mini](https://huggingface.co/datasets/nateraw/kinetics-mini)), 12 options | 41 of 50 | 5.9 s |

Times are from a laptop GPU with an RTX 5060. The screenshots were drawn by us from 34 new messages; real ones are messier. The video set has only five activities.

- **Best at** screenshots and printed messages (use `look=False`: faster and no worse) and simple questions about photos.
- **Weaker at** poor scans, small details, counting, and things that happen between the still pictures of a video.
- **The picture model can be wrong or invent things,** and Judith believes it. The confidence does not include that risk. Look at `seen` when an answer surprises you.
- **Input:** PNG, JPEG, WebP, GIF (first picture), BMP or TIFF as a path, bytes, PIL image or RGB array, up to 50 million pixels. Videos as a path, up to two hours.
- **Each question costs time,** because each gets its own sentence. `viewer=judith.Viewer(device="cpu")` chooses the device.
- **Text in other languages:** the text reader copied short lines in German, French, Spanish, Polish, Turkish, Chinese and Japanese well, lost accents in
  Vietnamese, and could not read Greek, Cyrillic, Korean, Arabic, Hindi, Thai, Urdu or Tamil.

## Lite models (little memory, no graphics card)

```
pip install "judith[onnx]"
```

```python
model = judith.load("arxhr007/judith-v2-lite")       # or arxhr007/judith-ml-v2-lite; threads=N sets the number of threads
```

The same models with 8-bit weights, on ONNX Runtime: about 0.6 GB of memory instead of 2.3 for English, and faster on a processor for short texts.
98 to 99% of the answers are the same as those of the full model, and the ones that differ were unsure ([results](results.md#lite-models)). Everything else works as
always. Good to know:

- **Processor only.** With a graphics card, or for long documents, use the full model.
- **Each is a model of its own:** heads from `fit` and cutoffs from `check` must be made with the model that uses them.
- **Smallest install,** about 140 MB without PyTorch: `pip install --no-deps judith`, then `pip install onnxruntime tokenizers numpy huggingface_hub`.
- **Make one yourself** from a model folder with an ONNX export (next section): `judith export-onnx MODEL --lite --out NEW_FOLDER`.

## ONNX (no PyTorch at run time)

```
pip install "judith[export]"            # once, where PyTorch is installed
judith export-onnx models/judith-v2      # writes models/judith-v2/onnx/ (encoder.onnx, head.npz, meta.json)

pip install "judith[onnx]"               # where it runs: onnxruntime + tokenizers + numpy are enough
```

```python
model = judith.load("models/judith-v2", backend="onnx")   # CPU; threads=N to set onnxruntime's thread count
```

Same API and the same answers as PyTorch on CPU (fp32; `tests/test_onnx.py` checks every answer, both orders, fast
mode, long documents and the tokenizer, and that neither PyTorch nor transformers is imported). Speed of
judith-v1 on our test CPU (16 threads, `fast=True`): a short email with 1 question 181 ms (PyTorch 280 ms), with 5 questions 489 ms
(541 ms); a 1,655-token input 13.5 s (PyTorch 7.0 s). So it suits short inputs and machines without PyTorch, not
long documents. For less memory, use a lite model (above).

## Other languages: the Router

```python
r = judith.Router("models/judith-v2", "models/judith-ml-v2")   # loaded on first use
r.predict({"message": "Mein Konto wurde zweimal belastet"}, questions)["routed_to"]   # "multilingual"
judith.detect({"message": "I was charged twice"})   # {"english": True, "reason": "letters", "p_english": 0.99}
```

`detect` reads only the state's text values (JSON keys are usually English whatever the content). Text that is mostly in
a non-Latin script goes to the multilingual model. For Latin script a small linear model on character n-grams decides
(32 kB, part of the package, trained by us on English and 14 other languages). On held-out texts, most of them cut to 2 to
30 words, it is right for 98% of the English ones and for 97% to 100% of the others, except Romanian (94%). Undecided text
goes to the English model: no letters, or a word or two that could be either. Pass `model="multilingual"` to skip the
detection.

## HTTP server

```
judith-serve models/judith-v2 --port 8000          # listens on 127.0.0.1 unless --host is given
curl -X POST localhost:8000/predict -d '{"state": "Win a free phone!", "questions": {"spam": {"type": "noul", "instructions": "Is this spam?"}}}'
```

Endpoints: `GET /health`, `POST /predict`, `POST /predict_batch` (`"states": [...]`), `POST /predict_long`
(`"window"`, `"stride"`, `"aggregate"`). Every POST also takes `"fast"`, `"min_confidence"` and `"thresholds"`
(a dict or `"default"`). Errors return `{"error": "..."}` with status 400 (401 for a missing or wrong key).

- **API key:** set `JUDITH_API_KEY` in the server's environment and every POST needs
  `Authorization: Bearer <key>` (`/health` stays open). Without it there is no authentication: keep the default
  127.0.0.1 or put a gateway in front.
- **ONNX:** `--backend onnx` serves an exported model without PyTorch.
- **Two languages:** `--multilingual ML_MODEL` holds both models and routes each state (`POST /route` shows the
  choice; a request may force `"model": "english"` or `"multilingual"`).
- **Pictures:** `--images` allows `POST /predict_image` with `"image"`, the file base64-encoded, and optionally `"look": false`.
- **Recordings:** `--audio` loads the speech model too; `POST /predict_audio` takes `"audio"`, the file base64-encoded (requests up to
  40 MB), and optionally `"language"`.
- **Cutoffs:** `--cutoffs FILE` from `judith check` marks the answers of every request that brings no `"thresholds"` of its own (one model only).
- **Fitted heads:** `--heads FILE` answers the questions it was fitted on with them (two models: once for each).

### Programs written for TypeSafe's API

`POST /v1/systemone` and `GET /v1/models` speak the System One format of [TypeSafe's public API](https://docs.typesafe.ai/api/system-one), so a
program that uses their SDK can ask Judith instead. Only the address and the key change, for example in the environment:

```
pip install "judith[serve]"
JUDITH_API_KEY=my-key judith-serve arxhr007/judith-v2

TYPESAFE_BASE_URL=http://127.0.0.1:8000 TYPESAFE_API_KEY=my-key python your_program.py
```

Checked with the official SDKs, `typesafe-sdk` 0.7.6 and `@typesafe-ai/sdk`. The extra `serve` reads the compressed requests they send.
Judith is a different model, so some things differ:

- **Answers:** not those of Jev. Test your questions again, and choose your limits again: here `confidence` is the probability of the answer given.
- **Questions:** each needs `instructions`. Box questions and pictures (`assets`) are refused with an error, never ignored.
- **Model:** any `model` name is accepted, and the response names the Judith model that answered. With `--multilingual` the server picks between
  its two by language.
- **Time:** the SDKs give up after 10 seconds. Long texts on a processor can take longer: raise `timeout`.
- `--heads` applies, `--cutoffs` does not: the format has no place for decisions.

Do not teach Judith (`fit`) with answers you got from Jev: [TypeSafe's customer agreement](https://typesafe.ai/legal/mca) forbids using them to train
a model that imitates it or to build a competing one. Use labels from people or from your own records.

Judith is not affiliated with TypeSafe.

### Docker

On the CPU, from a copy of this repository. The model folder is mounted, not built in:

```
docker build -t judith .
docker run --rm -p 8000:8000 -e JUDITH_API_KEY=change-me -v /path/to/judith-v2:/model:ro judith

docker build -f Dockerfile.lite -t judith-lite .          # for the lite models, without PyTorch
docker run --rm -p 8000:8000 -e JUDITH_API_KEY=change-me -v /path/to/judith-v2-lite:/model:ro judith-lite
```

The images take 1.9 GB and 0.46 GB. `hf download arxhr007/judith-v2-lite --local-dir judith-v2-lite` gets a model folder.

## AI assistants (MCP)

`judith-mcp` lets an assistant that speaks the [Model Context Protocol](https://modelcontextprotocol.io) ask Judith, for example to sort a hundred
messages without reading each one itself. The assistant's program starts it. There are two ways:

| | With Node.js 20 or newer | With the Python package |
|---|---|---|
| Settings | `{"mcpServers": {"judith": {"command": "npx", "args": ["-y", "judith", "mcp"]}}}` | `{"mcpServers": {"judith": {"command": "judith-mcp"}}}` |
| In Claude Code | `claude mcp add judith -- npx -y judith mcp` | `claude mcp add judith -- judith-mcp` |
| Install first | nothing | `pip install judith` |
| Models | lite, on the processor | all, on a graphics card if there is one |
| Opens files | never | only with `--audio`, `--images` or `--video` |

A model can follow the command, such as `arxhr007/judith-ml-v2-lite` for texts that are not English. The first start downloads it (about 450 MB for
the default lite model); until then, the assistant is told to ask again.

| Tool | Takes |
|---|---|
| `decide` | `text`, and `questions`, `ready_made` (a set such as `"email"`) or both |
| `decide_many` | `texts` (up to 200, with Node.js 50), and the same |
| `decide_recording`, `decide_picture`, `decide_video` | `path` of a file, and the same; only with `--audio`, `--images`, `--video` |

Answers are short: the answer, its confidence, and the other options with at least 10%. In the Python package, `--multilingual ML_MODEL`, `--device` and
`--backend onnx` work as in `judith-serve`. With `--audio`, `--images` or `--video` the assistant can learn what any such file you can open holds; without them, it opens no files.

## Command line

```
judith MODEL --questions questions.json --state '{"email": "..."}'      # one state, pretty JSON out
judith MODEL --questions questions.json --states states.jsonl           # one state per line, one JSON per line out
judith MODEL --questions support --audio call.mp3                      # ready-made questions about a recording
judith MODEL --questions questions.json --image photo.jpg               # or --video clip.mp4; --no-look uses only text and speech
```

Options: `--device cuda|cpu`, `--backend torch|onnx`, `--fast`, `--cpu-bf16`, `--min-confidence X`, `--long` (with
`--state`), `--heads FILE`, `--cutoffs FILE`, `--language en` (for `--audio` and `--video`). `--fast` matters only for format 1 models. `judith export-onnx MODEL [--out DIR]` writes the ONNX export, with `--lite --out DIR` a lite model, `judith fit MODEL examples.jsonl`
learns from labelled examples, `judith check MODEL examples.jsonl` tests on them. A line that is not valid JSON is used as plain text.

## Moving from Laya

`model.system_one(state, questions)` is an alias of `predict` and takes the same question dictionaries;
`predict_long` and `min_confidence` work like Laya's, `Router` like Laya's English/multilingual routing, and
`backend="onnx"` like Laya's ONNX agent. Differences: Judith's answer for a yes/no question carries `answer` (bool)
next to `noul`; abstaining is a flag on each answer (`abstain`) and the accept / verify / escalate `decision` comes from
cutoffs on calibrated confidence (`fit_thresholds`), not from an act head or a stability score; `usage` reports
truncation but not token counts for the questions; the server has one API key (`JUDITH_API_KEY`), not Laya's set
of server options.
