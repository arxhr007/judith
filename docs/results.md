# Results

All comparisons are against Laya's general English checkpoint (`convaiinnovations/laya`, weights of 2026-12-02), run
on GPU with its own shipped temperatures, on exactly the same cases as Judith. Accuracy in %, paired McNemar test,
ECE = expected calibration error (lower is better). Bold marks a significant difference (p < 0.05).

## 1. Entirely new data (the cleanest test)

Seven test sets built only from items posted on or after 2026-12-04, so neither model, nor anything either was built
from, can have seen them. Labels come from the source. The sets, the question wording, the Judith model and its
calibration rule were fixed and committed before either model ran; each model was run once. Builder and scorer:
[`eval/`](../eval/), see [evaluation.md](evaluation.md).

| Test set (cases) | Task | Judith | Laya | Paired p | ECE Judith | ECE Laya |
|---|---|---|---|---|---|---|
| arXiv paper field (400) | choice, 8 fields | **80.2** | 64.0 | <0.001 | 0.076 | 0.118 |
| Stack Exchange topic (380) | choice, 8 sites | **85.5** | 79.2 | 0.006 | 0.029 | 0.081 |
| News section, BBC + Guardian (359) | choice, 7 sections | 74.7 | 71.0 | 0.07 | 0.100 | 0.136 |
| GitHub issue type (390) | choice: bug / feature / question | **61.8** | 55.4 | 0.008 | 0.055 | 0.123 |
| Answer match, Stack Exchange (157) | yes/no | 59.9 | 55.4 | 0.47 | 0.146 | 0.187 |
| App review stars (400) | score, 1 to 5 | **45.0** | 25.8 | <0.001 | 0.231 | 0.540 |
| App review positive (398) | yes/no | **91.2** | 50.5 | <0.001 | 0.041 | 0.495 |
| **Average of 7** | | **71.2** | 57.3 | | | |
| **Average without the two review sets** | | **72.4** | 65.0 | | | |

Pooled over all 2,484 questions: 72.1 vs 57.1 (paired p < 0.001).

On "App review positive" Laya answers "false" to 59 of the first 60 reviews with near-identical logits. In a check
after the official run, other yes/no wordings left it at 48 to 52%, while the same question asked as a choice
("What is the sentiment of `review`?", negative / positive) got 95%. So most of that gap is Laya's yes/no format
failing on this input. The official number keeps the wording fixed in advance; the second average leaves the two
review sets out for that reason.

## 2. Laya's application benchmark and other public test sets

19 sets of 400 cases (ATIS: 200; typed-decisions: 2,000). Laya's own sets come from its benchmark script
(`research/scripts/bench_apps.py`) and were rerun here; its scores match its published ones. The 8 held-out sets
are public datasets that neither model was trained on; Judith's training data was checked against every test text
(10-word overlap) and overlapping items were removed.

| Set | Judith | Laya | Paired p | ECE Judith | ECE Laya |
|---|---|---|---|---|---|
| **Sets built from sources Laya trained on (its benchmark marks them `in_training`)** | | | | | |
| AG News (topic) | 90.0 | **95.0** | 0.002 | 0.042 | 0.032 |
| Support triage (10 queues) | 44.8 | **50.2** | 0.02 | 0.163 | 0.091 |
| Email spam (Enron) | 99.0 | 99.8 | 0.38 | 0.049 | 0.011 |
| Phishing | 94.5 | **98.0** | 0.007 | 0.064 | 0.012 |
| RAG relevance (MS MARCO) | 61.8 | 62.5 | 0.86 | 0.213 | 0.117 |
| **Laya's other sets and typed-decisions** | | | | | |
| DAIR emotion | 60.8 | 59.5 | 0.67 | 0.237 | 0.306 |
| banking77 (77 intents at once) | **59.5** | 42.5 | <0.001 | 0.079 | 0.381 |
| Jailbreak detection (toxic-chat) | 65.8 | 70.8 | 0.06 | 0.223 | 0.259 |
| Toxicity (toxic-chat) | **77.5** | 53.0 | <0.001 | 0.077 | 0.296 |
| Model routing (domain) | **69.7** | 63.9 | 0.002 | 0.142 | 0.089 |
| typed-decisions (2,000) | **44.0** | 36.1 | <0.001 | 0.052 | 0.175 |
| **Held-out sets neither model trained on** | | | | | |
| IT tickets | 36.2 | 42.0 | 0.06 | 0.237 | 0.243 |
| ATIS intent | **92.0** | 81.5 | <0.001 | 0.050 | 0.129 |
| Prompt injection | 86.5 | 90.0 | 0.12 | 0.085 | 0.090 |
| WikiQA answer relevance | 77.0 | 73.0 | 0.08 | 0.063 | 0.120 |
| 20 Newsgroups | **50.5** | 44.2 | 0.02 | 0.093 | 0.362 |
| Request routing | **92.2** | 44.8 | <0.001 | 0.050 | 0.210 |
| TREC-07 spam | 93.5 | 95.0 | 0.33 | 0.084 | 0.024 |
| SpamAssassin spam | 92.2 | **96.2** | 0.01 | 0.080 | 0.032 |

| Average | Judith | Laya |
|---|---|---|
| All 19 sets | **73.0** | 68.3 |
| 5 sets built from Laya's training sources | 78.0 | **81.1** |
| 6 other Laya sets + typed-decisions | **62.9** | 54.3 |
| 8 held-out sets | **77.5** | 70.8 |
| Held-out sets without request routing | 75.4 | 74.6 |

Significant wins 7, losses 4, ties 8.

## 3. Order sensitivity

Answers that change when the options of a question are listed in reverse: Judith 0.1 to 0.5% (validation data);
Laya 6.8% (typed-decisions test). Judith's layout gives every option of a question the same positions, so order
carries no signal by construction.

## 4. Speed

See the README. Raw numbers: [`results/speed_cuda.json`](../results/speed_cuda.json),
[`results/speed_cpu.json`](../results/speed_cpu.json).

## 5. Long documents

Documents of several thousand tokens built from the fresh test's items (all posted after both models were frozen;
labels from the sources), fixed before either model ran, one run each, GPU. Judith: `predict_long` defaults
(512-token windows). Laya: its `predict_long` defaults. Also Judith's plain `predict`, which cuts at 2,048 tokens.

| Suite | Judith | Laya | Judith, cut | Paired p |
|---|---|---|---|---|
| A paper of a given field hidden among 10 other arXiv abstracts (yes/no, 240) | **64.6** | 57.9 | 56.7 | 0.026 |
| Section of 15 news stories (choice of 7, 150) | 86.7 | 82.0 | 81.3 | 0.32 |
| A bug report hidden among 6 feature requests or questions (yes/no, 160) | 66.2 | 58.1 | 57.5 | 0.15 |
| **Macro** | **72.5** | 66.0 | 65.2 | |

Ahead on all three (significant on one); reading in windows adds 5 to 9 points over cutting. Weak spot: a hidden item
in the second half of the document is found less often by Judith than by Laya (86% vs 99% for the arXiv paper, 55%
vs 82% for the bug report); Laya is lower overall because it is wrong more often elsewhere. Raw numbers:
[results/long_documents.json](../results/long_documents.json).

## Caveats

- **One training run.** Single sets vary by 4 to 8 points between training seeds of the same recipe; the averages
  vary by about 1 point.
- **Starting model.** Judith starts from `tasksource/ModernBERT-large-nli`, tuned on a public task list that
  includes ATIS, WikiQA, banking77 and AG News. Those held-out results may be slightly flattered.
- **Repeated looks.** Laya's benchmark sets were scored several times while Judith was developed (every choice was made
  on validation data, but repeated looks still make results slightly optimistic). The new-data test was scored once.
- **Request routing** carries much of the held-out lead; without it the held-out average is 75.4 vs 74.6.
- **Labels from sources** carry some noise (a feed can file a story under an odd section); it is the same for both.
- **English only.** Laya also ships a multilingual checkpoint; no multilingual comparison has been made.

Raw numbers: [`results/final_vs_laya.json`](../results/final_vs_laya.json) (section 1),
[`results/round6_vs_laya.json`](../results/round6_vs_laya.json) (section 2).
