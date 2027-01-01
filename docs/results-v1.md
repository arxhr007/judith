# Results of judith-v1

The first model, kept for the record. Current results: [results.md](results.md).

All comparisons are against Laya's general English checkpoint (`convaiinnovations/laya`, weights of 2026-12-02), run
on GPU with its own shipped temperatures, on exactly the same cases as Judith. Accuracy in %, paired McNemar test,
ECE = expected calibration error (lower is better). Bold marks a significant difference (p < 0.05).

## 1. Entirely new data (the cleanest test)

Seven test sets built only from items posted on or after 2026-12-04, so neither model, nor anything either was built
from, can have seen them. Labels come from the source. The sets and the question wording were fixed and committed
before any model ran. Builder and scorer: [`eval/`](../eval/), see [evaluation.md](evaluation.md).

These are judith-v1's numbers. The test was first scored with the previous model (also 71.2 average); judith-v1 was
trained after that, from it, with more data (long documents and star ratings). Star ratings were added because the
previous model scored only 45% on them in this very test, so that row is not an independent check of judith-v1; the
newer star set in section 6 is. No test item was trained on (training items were checked for overlap). This is the
test's second scoring, plus one more look to report how the default accept / escalate cutoffs behave.

| Test set (cases) | Task | Judith | Laya | Paired p | ECE Judith | ECE Laya |
|---|---|---|---|---|---|---|
| arXiv paper field (400) | choice, 8 fields | **78.0** | 64.0 | <0.001 | 0.051 | 0.118 |
| Stack Exchange topic (380) | choice, 8 sites | **85.0** | 79.2 | 0.01 | 0.054 | 0.081 |
| News section, BBC + Guardian (359) | choice, 7 sections | **74.9** | 71.0 | 0.04 | 0.112 | 0.136 |
| GitHub issue type (390) | choice: bug / feature / question | **62.6** | 55.4 | 0.003 | 0.045 | 0.123 |
| Answer match, Stack Exchange (157) | yes/no | 57.3 | 55.4 | 0.82 | 0.181 | 0.187 |
| App review stars (400) | score, 1 to 5 | **47.0** | 25.8 | <0.001 | 0.174 | 0.540 |
| App review positive (398) | yes/no | **92.7** | 50.5 | <0.001 | 0.039 | 0.495 |
| **Average of 7** | | **71.2** | 57.3 | | | |
| **Average without the two review sets** | | **71.6** | 65.0 | | | |

Pooled over all 2,484 questions: 72.3 vs 57.1 (paired p < 0.001).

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
| AG News (topic) | 90.2 | **95.0** | 0.003 | 0.034 | 0.032 |
| Support triage (10 queues) | 46.2 | 50.2 | 0.08 | 0.181 | 0.091 |
| Email spam (Enron) | 98.5 | 99.8 | 0.06 | 0.064 | 0.011 |
| Phishing | 94.8 | **98.0** | 0.01 | 0.070 | 0.012 |
| RAG relevance (MS MARCO) | 58.2 | 62.5 | 0.15 | 0.259 | 0.117 |
| **Laya's other sets and typed-decisions** | | | | | |
| DAIR emotion | 59.2 | 59.5 | 1.0 | 0.263 | 0.306 |
| banking77 (77 intents at once) | **59.5** | 42.5 | <0.001 | 0.091 | 0.381 |
| Jailbreak detection (toxic-chat) | **76.5** | 70.8 | 0.02 | 0.136 | 0.259 |
| Toxicity (toxic-chat) | **71.0** | 53.0 | <0.001 | 0.149 | 0.296 |
| Model routing (domain) | **71.2** | 63.9 | <0.001 | 0.134 | 0.089 |
| typed-decisions (2,000; five questions per call) | **46.6** | 36.1 | <0.001 | 0.082 | 0.175 |
| **Held-out sets neither model trained on** | | | | | |
| IT tickets | 36.8 | 42.0 | 0.07 | 0.294 | 0.243 |
| ATIS intent | **91.5** | 81.5 | <0.001 | 0.083 | 0.129 |
| Prompt injection | 84.5 | **90.0** | 0.007 | 0.080 | 0.090 |
| WikiQA answer relevance | 74.5 | 73.0 | 0.56 | 0.131 | 0.120 |
| 20 Newsgroups | 48.2 | 44.2 | 0.16 | 0.084 | 0.362 |
| Request routing | **91.5** | 44.8 | <0.001 | 0.071 | 0.210 |
| TREC-07 spam | 94.0 | 95.0 | 0.57 | 0.082 | 0.024 |
| SpamAssassin spam | 93.0 | **96.2** | 0.02 | 0.052 | 0.032 |

| Average | Judith | Laya |
|---|---|---|
| All 19 sets | **72.9** | 68.3 |
| 5 sets built from Laya's training sources | 77.6 | **81.1** |
| 6 other Laya sets + typed-decisions | **64.0** | 54.3 |
| 8 held-out sets | **76.8** | 70.8 |
| Held-out sets without request routing | 74.6 | 74.6 |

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
labels from the sources), fixed before any model ran, GPU. Judith: `predict_long` defaults
(512-token windows). Laya: its `predict_long` defaults. Also Judith's plain `predict`, which cuts at 2,048 tokens.

| Suite | Judith | Laya | Judith, cut | Paired p |
|---|---|---|---|---|
| A paper of a given field hidden among 10 other arXiv abstracts (yes/no, 240) | **65.0** | 57.9 | 59.2 | 0.02 |
| Section of 15 news stories (choice of 7, 150) | **96.0** | 82.0 | 94.0 | <0.001 |
| A bug report hidden among 6 feature requests or questions (yes/no, 160) | 61.3 | 58.1 | 57.5 | 0.60 |
| **Macro** | **74.1** | 66.0 | 70.2 | |

Ahead on all three (significant on two); reading in windows adds 2 to 6 points over cutting. Laya finds a hidden item
more often (in the second half of the document: 99% vs 90% for the arXiv paper, 82% vs 73% for the bug report) but
also says yes more often when there is none. These sets were scored once with the previous model (macro 72.5) and now
with judith-v1. Raw numbers:
[results/long_documents.json](../results/long_documents.json).

## 6. A second new-data test (posted 2026-12-28 and 29)

Built after judith-v1's training data was fixed, with the same builder (`eval/fresh_test.py --since 2026-12-28
--until 2026-12-29`): arXiv, news, GitHub and Stack Exchange items from those two days, minus anything already in
section 1's test. App Store reviews from six other English-language stores (UK, Australia, Canada, India, Ireland,
New Zealand), posted on or after 2026-12-04. Three long-document sets were built from the same items. Sets and
wording fixed and committed before scoring. The table is the first and only scoring of the six short sets; the three
long sets were scored a second time to try one other yes/no cutoff (the 0.75 below), so that figure is a hint, not a
clean result. The very-negative-review question is worded as in part of the training data.

| Test set (cases) | Task | Judith | Laya | Paired p |
|---|---|---|---|---|
| arXiv paper field (254) | choice, 8 fields | **79.9** | 57.9 | <0.001 |
| News section (114) | choice | 85.1 | 83.3 | 0.69 |
| GitHub issue type (372) | choice: bug / feature / question | 60.8 | 57.8 | 0.27 |
| Stack Exchange topic (59) | choice, 8 sites | 91.5 | 86.4 | 0.51 |
| App review stars (400) | score, 1 to 5 | **48.0** | 25.8 | <0.001 |
| App review positive (400) | yes/no | **92.0** | 50.2 | <0.001 |
| **Average of 6** | | **76.2** | 60.2 | |
| A paper of a given field hidden among arXiv abstracts (yes/no, 160) | `predict_long` | 60.6 | 57.5 | 0.47 |
| A bug report hidden among GitHub issues (yes/no, 120) | `predict_long` | 56.7 | 55.8 | 1.0 |
| A very negative review among 15 to 25 reviews (yes/no, 120) | `predict_long` | 65.0 | 51.7 | 0.07 |
| **Average of 3 long** | | **60.8** | 55.0 | |

Star ratings: Judith is off by 0.68 stars on average, Laya by 1.52. On the long sets both models are near 60%: these
are harder than the long sets of section 5. Judith's errors there are mostly false alarms: it says yes on half or
more of the documents without the hidden item. If a false yes costs you more than a miss, treat P(true) >= 0.75 as
yes on long documents (on these sets that adds 2 points on average, with fewer items found).

## 7. A third new-data test, with several questions per call (posted 2026-12-04 to 29)

Built to judge a candidate for the next model, and locked before that candidate was trained. The candidate did better on
long documents and worse elsewhere, so judith-v1 stays. This table is judith-v1's first and only scoring here, with the
fix for several questions in one call. Items from the same kinds of sources, none scored before by either model and
none overlapping judith-v1's training text; 14 new Stack Exchange sites. The long sets have 4 to 32 items per document
and question wordings used nowhere in training. Yes is P(true) >= 0.5 for both models.

| Test set (questions) | Task | Judith | Laya | Paired p |
|---|---|---|---|---|
| arXiv paper field (224) | choice, 8 fields | **85.7** | 68.8 | <0.001 |
| GitHub issue type (240) | choice: bug / feature / question | 58.3 | 54.6 | 0.25 |
| Stack Exchange topic (64) | choice | 79.7 | 78.1 | 1.0 |
| Answer match, Stack Exchange (108) | yes/no | 60.2 | 60.2 | 1.0 |
| App review stars (300) | score, 1 to 5 | **49.3** | 25.0 | <0.001 |
| App review positive (240) | yes/no | **84.2** | 50.0 | <0.001 |
| **Average of 6 short** | | **69.6** | 56.1 | <0.001 |
| A paper of a given field among other abstracts (160) | yes/no, `predict_long` | 59.4 | 60.6 | 0.85 |
| A bug report among other GitHub issues (160) | yes/no, `predict_long` | 55.0 | 52.5 | 0.39 |
| A 1-star review among 4 and 5 star reviews (160) | yes/no, `predict_long` | **74.4** | 57.5 | <0.001 |
| A question from one site among questions from others (160) | yes/no, `predict_long` | 69.4 | 62.5 | 0.14 |
| **Average of 4 long** | | **64.5** | 58.3 | <0.001 |
| arXiv abstract, three yes/no questions in one call (672) | "Is this paper about X?" | **92.7** | 75.9 | <0.001 |
| GitHub issue, three yes/no questions in one call (720) | bug / feature / question | **68.2** | 59.3 | <0.001 |
| **Average of 2 several-question sets** | | **80.5** | 67.6 | <0.001 |

p for an average pools that group's questions; the last three rows treat the three questions of a call as independent,
so their p is somewhat too small. On the long sets Judith finds 92% of the hidden items but also says yes on 63% of the
documents without one (Laya: 76% and 59%). Wrong yes answers on long documents remain Judith's main weakness, worst on
long issue threads (89%).

## Caveats

- **One training run.** Single sets vary by 4 to 8 points between training seeds of the same recipe; the averages
  vary by about 1 point.
- **Starting model.** Judith starts from `tasksource/ModernBERT-large-nli`, tuned on a public task list that
  includes ATIS, WikiQA, banking77 and AG News. Those held-out results may be slightly flattered.
- **Repeated looks.** Laya's benchmark sets were scored several times while Judith was developed (every choice was made
  on validation data, but repeated looks still make results slightly optimistic). The new-data test of section 1 has
  been scored twice (previous model, then judith-v1), and the cutoff report is a third look; in the newer test of
  section 6 the short sets were scored once, the long sets twice. The test of section 7 was scored once.
- **typed-decisions was corrected.** Its cases ask five questions in one call. An earlier version of this page gave
  46.3, which was wrong for judith-v1 as you would run it, for two reasons: it was measured before question blocks were
  kept apart (see the changelog), and our research script had put a computed summary line in front of 100 of the 400
  texts, which neither the package nor Laya gets. The package on the raw text scores 45.0 before that fix and 46.6
  after it. The fix helped its yes/no (57.2 to 65.5) and score questions (35.3 to 38.9) and hurt its choice questions
  (45.8 to 38.0). On 3,245 validation questions asked several per call it helped every type (79.3 to 81.6 overall), so
  it stays. No other set on this page had the summary line, and all others except the several-question sets of section 7
  ask one question per case, which the fix does not change.
- **Several questions per call cost a little accuracy.** The same validation questions asked one per call: 82.4,
  against 81.6 together.
- **Request routing** carries much of the held-out lead; without it the held-out average is a tie, 74.6 vs 74.6.
- **Labels from sources** carry some noise (a feed can file a story under an odd section); it is the same for both.
- **English only.** Laya also ships a multilingual checkpoint; no multilingual comparison has been made.

Raw numbers: [`results/final_vs_laya.json`](../results/final_vs_laya.json) (section 1),
[`results/benchmarks_vs_laya.json`](../results/benchmarks_vs_laya.json) (section 2),
[`results/new_data_2_vs_laya.json`](../results/new_data_2_vs_laya.json) (section 6),
[`results/new_data_3_vs_laya.json`](../results/new_data_3_vs_laya.json) (section 7).
