# Results

Judith v2 against [Laya](https://github.com/NandhaKishorM/laya) 0.7.0 (the 0.7.1 release of 29 December has the same models and decision
code). English: `judith-v2` against Laya's general checkpoint; other languages: `judith-ml-v2` against Laya's multilingual one.
Both models answered the same items, one call per item, through their own public call with its default settings and shipped
calibration, on the same laptop GPU. Scores in %; bold marks a significant difference (exact paired McNemar test, p < 0.05). The
calibration error (15 bins) says how far confidence and accuracy are apart; lower is better. The tables are written by a script from
the stored answers. The results of judith-v1 are in [results-v1.md](results-v1.md).

Rules, fixed before the first run: the list of items is written once; every model answers every item once; the model is chosen on
validation data alone, before any test; everything measured is reported, also where Laya is ahead.

## 1. Overview

| | Judith | Laya | Sets ahead / level / behind | Calibration error |
|---|---|---|---|---|
| Public short tests (18 sets): spam, phishing, topics, intents, tickets, guardrails | **76.5** | 70.2 | 8 / 5 / 5 | 0.079 / 0.157 |
| typed-decisions, without training on it: five typed questions per case | **46.7** | 36.1 | 1 / 0 / 0 | 0.127 / 0.175 |
| Items posted since 4 December 2026 (21 sets): papers, news, issues, questions, app reviews | **73.1** | 58.8 | 12 / 7 / 2 | 0.104 / 0.241 |
| Long documents (10 sets): one item hidden among many, 2,000 to 15,000 tokens | 62.7 | 59.6 | 2 / 8 / 0 | 0.253 / 0.264 |
| Decision Index, public part (47 sets): reasoning, tools, NLI, sarcasm, contracts | **57.9** | 35.1 | 32 / 13 / 2 | 0.165 / 0.225 |
| Options in three orders: nine sets; same answer 100.0% / 78.5% | **65.5** | 57.8 | 3 / 4 / 2 | 0.134 / 0.214 |
| 5 to 77 options: Banking77 | **96.6** | 67.2 | 5 / 0 / 0 | 0.057 / 0.238 |
| Yes/no asked in four ways: nine sets; same answer 91.1% / 88.7% | **84.8** | 82.7 | 2 / 5 / 2 | 0.076 / 0.103 |
| Yes/no questions turned around: "Is this a legitimate email?" for "Is this spam?", nine sets; answers fit together 88.2% / 22.6% | **80.0** | 31.8 | 7 / 2 / 0 | 0.119 / 0.565 |
| Fourth new-data test: items since 4 December 2026, scored once | **70.6** | 60.2 | 6 / 2 / 1 | 0.124 / 0.225 |
| Fourth new-data test, long documents: scored once | 63.6 | 58.7 | 1 / 3 / 0 | 0.233 / 0.279 |
| Other languages (75 sets): intents, inference, app reviews in up to 16 languages | **66.9** | 48.6 | 54 / 21 / 0 | 0.109 / 0.371 |
| Fourth new-data test, other languages: news sections and app reviews, scored once | **65.9** | 50.1 | 31 / 13 / 0 | 0.125 / 0.406 |
| Fourth new-data test, long documents in other languages: scored once | **64.2** | 53.8 | 2 / 10 / 0 | 0.246 / 0.407 |

"Sets ahead / level / behind" counts significant differences only. **Where Laya is ahead.** News sections in English (56.7 against 73.7 on the newest items, and behind in the two earlier tests too), support
tickets with ten queues (38.8 against 50.5), flight booking intents (70.5 against 81.5), spam and phishing asked the direct way (90.5 to
98.0 against 96.2 to 99.8), and two sets of the Decision Index (CFColor-preference, GPQA-Diamond). The tickets, Enron spam and phishing sets are
part of Laya's training data. On long documents most sets are level, and neither model can tell whether a long list of issues contains a bug report:
Judith is right in about half of the cases, which is chance. In the other languages Laya is significantly ahead in none of the 131 sets.

## 2. Items posted since 4 December 2026

Posted on or after 4 December 2026, after the weights of both Laya checkpoints and of the models we started from. None of these items was in an
earlier test of ours, and the sources are in none of our training sets.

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

## 3. Laya at its best settings

`laya.load()` is Laya's default. It has two more ways to answer: a tournament for questions with more than 16 options, and
`laya.Agent(vegaml=True)`, a frozen 0.8B language model with a small decision part, which its router also uses for long documents. We asked both
the same items and, set by set, took whichever Laya variant scored highest after the fact, which favours Laya.

| | Judith | Laya, best per set | Laya's default | Tournament | Newer engine | Ahead / level / behind the best |
|---|---|---|---|---|---|---|
| Public short tests (18 sets) | 76.5 | 72.3 | 70.2 | 71.1 | 64.2 | 7 / 5 / 6 |
| typed-decisions, without training on it | 46.7 | 39.1 | 36.1 | 36.1 | 39.1 | 1 / 0 / 0 |
| Items posted since 4 December 2026 (21 sets) | 73.1 | 70.6 | 58.8 | 58.8 | 65.8 | 7 / 12 / 2 |
| Long documents (10 sets) | 62.7 | 60.1 | 59.6 | 59.6 |  | 1 / 9 / 0 |
| Decision Index, public part (47 sets) | 57.9 | 41.3 | 35.1 | 36.6 |  | 28 / 17 / 2 |
| Options in three orders | 65.5 | 60.8 | 57.8 | 59.1 | 49.3 | 3 / 3 / 3 |
| 5 to 77 options | 96.6 | 69.6 | 67.2 | 69.6 | 51.0 | 5 / 0 / 0 |
| Yes/no asked in four ways | 84.8 | 84.5 | 82.7 | 82.7 | 78.5 | 2 / 5 / 2 |
| Yes/no questions turned around | 80.0 | 42.1 | 31.8 | 31.8 | 30.4 | 6 / 3 / 0 |
| Fourth new-data test | 70.6 | 68.7 | 60.2 | 60.2 | 62.3 | 4 / 3 / 2 |
| Fourth new-data test, long documents | 63.6 | 58.7 | 58.7 | 58.7 |  | 1 / 3 / 0 |
| Other languages (75 sets) | 66.9 | 54.6 | 48.6 | 49.0 | 46.7 | 37 / 38 / 0 |
| Fourth new-data test, other languages | 65.9 | 59.1 | 50.1 | 50.1 | 56.6 | 8 / 36 / 0 |
| Fourth new-data test, long documents in other languages | 64.2 | 58.3 | 53.8 | 53.8 |  | 0 / 12 / 0 |

Set by set against whichever Laya variant scored highest afterwards, Judith is significantly ahead in 65 English sets, level in 60 and behind in
17; in the other languages ahead in 45, level in 86, behind in none. The newer engine is better than Judith at spotting jailbreaks (88.8
against 79.8), spam and phishing (98.8 to 99.8 against 90.5 to 98.0) and whether an app review is positive (76.4 against 70.9 on the newest items).

Documents that did not fit next to the newer engine in 8 GB of GPU memory got no answer from it; sets with such gaps are compared with Laya's
other modes above, and with the newer engine here, on the documents it did answer (the shorter ones):

| Set | Answered | Judith | Newer engine | Laya's default | |
|---|---|---|---|---|---|
| long3.arxiv | 120 of 160 | 70.0 | 53.3 | 62.5 | ahead |
| long3.issues | 123 of 160 | 49.6 | 54.5 | 52.0 | level |
| long3.questions | 120 of 160 | 72.5 | 56.7 | 64.2 | ahead |
| ContractNLI | 118 of 120 | 78.2 | 26.9 | 34.2 | ahead |
| POP909-chord-pitch-class | 118 of 120 | 17.8 | 0.0 | 0.0 | ahead |
| long4.arxiv | 126 of 160 | 69.0 | 50.0 | 61.1 | ahead |
| long4.issues | 125 of 160 | 49.6 | 56.8 | 59.2 | level |
| long4.questions | 119 of 160 | 63.0 | 60.5 | 68.9 | level |
| long4ml.nl.news | 21 of 24 | 61.9 | 52.4 | 47.6 | level |
| long4ml.hi.news | 18 of 24 | 66.7 | 55.6 | 66.7 | level |

## 4. Learning from labels

typed-decisions, 300 labelled cases for each of its four workflows, tested on the 2,000 decisions of its test part.

| | All | agent trace observability | customer service | invoice processing | security incidents | Calibration error |
|---|---|---|---|---|---|---|
| Judith | 46.8 | 40.8 | 48.2 | 47.0 | 51.0 | 0.126 |
| Judith, after `fit` | 74.9 | 68.8 | 77.4 | 83.8 | 69.6 | 0.031 |
| Laya's newer engine | 39.1 | 31.6 | 43.0 | 32.4 | 49.6 | 0.210 |
| Laya's newer engine, after `fit` | 71.2 | 66.4 | 70.4 | 80.6 | 67.2 | 0.038 |

Training the whole model on the same 1,200 cases: 78.8%, against 76.6% for Laya's own checkpoint trained on them (p 0.009).

## 5. Confidence

The cutoffs shipped with the model were chosen on validation data: answers above `accept` should be right 90% of the time, and a
`prediction_set` should hold the right answer in 90% of cases. On the newest data that holds only for choices in other languages (one row of
eight); for the rest the models are surer than they should be:

| Scope | Type | Questions | Accepted | Right among accepted | Escalated | Set holds the answer | Options in the set |
|---|---|---|---|---|---|---|---|
| new4 | choice | 978 | 54% | 84.0% | 5.8% | 85.9% | 1.6 of 7.7 |
| new4 | noul | 2196 | 95% | 83.0% | 0.2% | 82.6% | 1.0 of 2.0 |
| new4 | score | 300 | 37% | 68.8% | 6.7% | 68.7% | 1.8 of 5.0 |
| long4 | noul | 640 | 96% | 64.3% | 0.2% | 65.5% | 1.0 of 2.0 |
| ml4 | choice | 947 | 69% | 92.5% | 9.3% | 92.7% | 1.6 of 5.5 |
| ml4 | score | 1145 | 0% | n/a | 28.8% | 82.1% | 2.7 of 5.0 |
| ml4 | noul | 1249 | 87% | 81.3% | 0.3% | 81.0% | 1.1 of 2.0 |
| longml4 | noul | 288 | 80% | 68.4% | 0.7% | 69.8% | 1.1 of 2.0 |

### Cutoffs from your own examples

Does a cutoff measured on your examples hold on new texts? From each of 25 question sets with 380 or more answers of judith-v2 (74% right on average),
200 were drawn as "your examples" and the cutoff was applied to the others, 100 times:

| Target | | Automated | Right among them, mean over sets | Sets with a cutoff | Trials below the target |
|---|---|---|---|---|---|
| 80% | `fit_thresholds` | 69% | 85.3% | 25 of 25 | 29% |
| 80% | `check` | 54% | 89.1% | 20 of 25 | 1% |
| 90% | `fit_thresholds` | 58% | 90.6% | 25 of 25 | 35% |
| 90% | `check` | 41% | 93.8% | 17 of 25 | 1% |
| 95% | `fit_thresholds` | 48% | 93.7% | 25 of 25 | 45% |
| 95% | `check` | 20% | 97.0% | 12 of 25 | 2% |

And from start to end on typed-decisions, a hard case: a check on the 300 training cases of each workflow, then its test cases. With `learn=True` 4 of the
20 questions got a cutoff, 14% of the 2,000 test answers were accepted, and 93.3% of those were right; no question fell below 90%. Without learning: 1
question, 4%, 94.2%. The method was fixed on simulated data before it saw these answers; the answers themselves are those of the sections above.

## 6. Speed

Median milliseconds per call, one call at a time, on a laptop (RTX 5060 at its 33 W setting; 16-thread CPU).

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

**With few processor cores.** judith-v2 with PyTorch, held to some cores of the same laptop (Ryzen 9 270), one yes/no question on texts of one sentence, nine
seconds each:

| Cores | Median per text | Memory in use | Most memory (while loading) |
|---|---|---|---|
| 1 | 505 ms | 2.3 GB | 3.1 GB |
| 2 | 379 ms | 2.3 GB | 3.1 GB |
| 4 | 298 ms | 2.3 GB | 3.1 GB |

Older or smaller processors will be slower, and long texts need more of both. We have not measured the electrical power.

### Lite models

`judith-v2-lite` and `judith-ml-v2-lite` are the same models with their weights in 8 bits, for processors, on ONNX Runtime. Compared with the full models on
short texts from all test sets, drawn evenly (`v2_lite.json`):

| | Answers | Same as the full model | Right, full and lite | Confidence moves by |
|---|---|---|---|---|
| judith-v2-lite | 864 from 121 sets | 98.7% | 72.1 and 72.5 | 0.5 points on average |
| judith-ml-v2-lite | 800 from 123 sets | 98.1% | 67.1 and 66.9 | 1.0 points on average |

All changed answers had a confidence of 0.55 or less. In an earlier build with the same weights, 3 of 91 answers about long English texts changed (confidence 0.5 or less). Shuffling the
options changed none of 240 answers of either model.

Same laptop, one text at a time, milliseconds (median) and memory of the whole program:

| | Short text, 1 core | Five questions, 1 core | Short text, 8 cores | Document of 1,540 words, 8 cores | Memory in use | Most memory, short texts |
|---|---|---|---|---|---|---|
| judith-v2, PyTorch | 431 | 915 | 225 | 7,764 | 2.3 GB | 3.1 GB |
| judith-v2-lite | 302 | 883 | 73 | 11,451 | 0.6 GB | 0.6 GB |
| judith-ml-v2, PyTorch | 141 | 317 | 89 | 4,009 | 2.1 GB | 5.2 GB |
| judith-ml-v2-lite | 116 | 336 | 36 | 9,706 | 0.7 GB | 1.0 GB |

Long documents are slower and need more memory (1.4 GB for the document above). Measured on one processor (Ryzen 9 270) only.

## 7. Every set

### Public short tests (18 sets)

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| AG News topics ¹ (400) | 92.8 | 95.5 | 0.06 | 0.069 / 0.034 |
| Emotion in tweets (dair-ai) (400) | 61.0 | 59.5 | 0.59 | 0.117 / 0.306 |
| Banking77, 77 intents at once (400) | **91.5** | 42.2 | <0.001 | 0.036 / 0.377 |
| Support tickets, 10 queues ¹ (400) | 38.8 | **50.5** | <0.001 | 0.122 / 0.092 |
| Email spam (Enron) ¹ (400) | 98.0 | **99.8** | 0.02 | 0.033 / 0.011 |
| Phishing emails ¹ (400) | 94.5 | **98.0** | 0.007 | 0.055 / 0.013 |
| Jailbreak attempts (toxic-chat) (400) | **79.8** | 71.0 | 0.002 | 0.104 / 0.267 |
| Toxicity (toxic-chat) (400) | **71.2** | 53.0 | <0.001 | 0.175 / 0.296 |
| Passage relevance (MS MARCO) ¹ (400) | 65.8 | 62.7 | 0.31 | 0.058 / 0.115 |
| Request domain (399) | **70.7** | 63.9 | <0.001 | 0.144 / 0.086 |
| IT tickets, 7 queues (400) | **50.0** | 42.0 | 0.01 | 0.133 / 0.242 |
| Flight booking intents (ATIS) (200) | 70.5 | **81.5** | 0.003 | 0.137 / 0.128 |
| Prompt injection (400) | **95.2** | 89.8 | 0.002 | 0.043 / 0.092 |
| Does the sentence answer (WikiQA) (400) | **78.5** | 72.8 | 0.01 | 0.070 / 0.131 |
| 20 Newsgroups (400) | 45.5 | 45.0 | 0.93 | 0.055 / 0.355 |
| Request routing (400) | **86.5** | 44.5 | <0.001 | 0.035 / 0.213 |
| Email spam (TREC 2007) (400) | 96.2 | 95.0 | 0.49 | 0.018 / 0.023 |
| Email spam (SpamAssassin) (400) | 90.5 | **96.2** | <0.001 | 0.026 / 0.037 |

### typed-decisions, without training on it

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| typed-decisions (2000) | **46.7** | 36.1 | <0.001 | 0.127 / 0.175 |

### Items posted since 4 December 2026 (21 sets)

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| arXiv paper field (1st test) (400) | **85.2** | 64.2 | <0.001 | 0.111 / 0.117 |
| news section (1st test) (359) | 65.2 | **71.0** | 0.02 | 0.078 / 0.133 |
| GitHub issue type (1st test) (390) | **61.8** | 55.1 | 0.01 | 0.045 / 0.126 |
| Stack Exchange site (1st test) (380) | 76.1 | 79.2 | 0.23 | 0.056 / 0.087 |
| does the answer fit the question (1st test) (157) | 65.6 | 56.1 | 0.11 | 0.153 / 0.170 |
| app review stars (1st test) (400) | **49.5** | 25.5 | <0.001 | 0.144 / 0.543 |
| app review positive (1st test) (398) | **93.0** | 50.5 | <0.001 | 0.032 / 0.495 |
| arXiv paper field (2nd test) (254) | **90.6** | 57.9 | <0.001 | 0.142 / 0.177 |
| news section (2nd test) (114) | 64.0 | **83.3** | <0.001 | 0.158 / 0.120 |
| GitHub issue type (2nd test) (372) | 57.5 | 57.8 | 1.00 | 0.063 / 0.095 |
| Stack Exchange site (2nd test) (59) | 83.1 | 86.4 | 0.77 | 0.072 / 0.089 |
| app review stars (2nd test) (400) | **46.5** | 25.8 | <0.001 | 0.151 / 0.535 |
| app review positive (2nd test) (400) | **90.8** | 50.2 | <0.001 | 0.023 / 0.497 |
| arXiv paper field (3rd test) (224) | **89.7** | 68.8 | <0.001 | 0.150 / 0.093 |
| GitHub issue type (3rd test) (240) | 56.7 | 54.6 | 0.55 | 0.089 / 0.129 |
| Stack Exchange site (3rd test) (64) | 89.1 | 78.1 | 0.12 | 0.155 / 0.187 |
| does the answer fit the question (3rd test) (108) | 73.1 | 60.2 | 0.07 | 0.119 / 0.149 |
| app review stars (3rd test) (300) | **47.7** | 25.0 | <0.001 | 0.154 / 0.550 |
| app review positive (3rd test) (240) | **82.5** | 50.0 | <0.001 | 0.084 / 0.498 |
| arXiv, three questions per call (3rd test) (672) | **97.0** | 75.9 | <0.001 | 0.063 / 0.078 |
| GitHub issues, three questions per call (3rd test) (720) | **69.9** | 59.3 | <0.001 | 0.151 / 0.198 |

### Long documents (10 sets)

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| long2.arxiv_needle (160) | 67.5 | 57.5 | 0.14 | 0.153 / 0.298 |
| long2.issue_bug (120) | 48.3 | 55.8 | 0.39 | 0.395 / 0.181 |
| long2.review_needle (120) | **61.7** | 51.7 | 0.04 | 0.214 / 0.354 |
| long3.arxiv (160) | 66.2 | 60.6 | 0.43 | 0.185 / 0.270 |
| long3.issues (160) | 48.8 | 52.5 | 0.69 | 0.402 / 0.408 |
| long3.reviews (160) | 60.6 | 57.5 | 0.55 | 0.213 / 0.335 |
| long3.questions (160) | 67.5 | 62.5 | 0.40 | 0.204 / 0.186 |
| long.arxiv_needle (240) | 63.3 | 57.9 | 0.35 | 0.204 / 0.275 |
| long.news_topic (150) | **93.3** | 82.0 | 0.003 | 0.149 / 0.137 |
| long.issue_bug (160) | 49.4 | 58.1 | 0.23 | 0.414 / 0.194 |

### Decision Index, public part (47 sets)

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| ACOS-category-sentiment (720) | **89.0** | 54.4 | <0.001 | 0.012 / 0.150 |
| ANLI (120) | 56.0 | 51.5 | 0.54 | 0.199 / 0.224 |
| API-Bank-tool-selection (120) | **60.8** | 1.7 | <0.001 | 0.316 / 0.205 |
| ARC-Challenge (120) | **50.0** | 33.3 | 0.009 | 0.194 / 0.102 |
| ARC-Easy (120) | 65.0 | 55.8 | 0.12 | 0.180 / 0.090 |
| Amazon-ESCI (120) | **64.2** | 24.2 | <0.001 | 0.069 / 0.148 |
| BANKING77 (120) | **90.8** | 1.7 | <0.001 | 0.080 / 0.201 |
| BBH fixed-option tasks (120) | **64.2** | 38.3 | <0.001 | 0.134 / 0.208 |
| BFCL-tool-selection (312) | **95.5** | 50.2 | <0.001 | 0.020 / 0.439 |
| BPoMP-original-limerick (120) | **83.4** | 59.3 | <0.001 | 0.102 / 0.104 |
| CFColor-preference (120) | 41.5 | **58.1** | 0.02 | 0.142 / 0.067 |
| CLINC150+OOS (120) | **84.2** | 0.0 | <0.001 | 0.062 / nan |
| CLadder (120) | 61.7 | 56.4 | 0.51 | 0.277 / 0.154 |
| CRUXEval-output-choice (120) | 43.3 | 41.7 | 0.89 | 0.139 / 0.188 |
| ChessBench-legal-move (120) | **17.5** | 6.7 | 0.01 | 0.112 / 0.119 |
| ContractNLI (720) | **78.0** | 34.3 | <0.001 | 0.046 / 0.066 |
| FinEntity-entity-given (278) | **85.8** | 72.8 | <0.001 | 0.083 / 0.215 |
| GPQA-Diamond (120) | 18.3 | **30.0** | 0.04 | 0.231 / 0.147 |
| GSM8K-10 (120) | 22.5 | 12.5 | 0.06 | 0.272 / 0.179 |
| GSM8K-4 (120) | **40.8** | 18.3 | <0.001 | 0.250 / 0.185 |
| HLE-text-MC (120) | 18.3 | 12.5 | 0.28 | 0.207 / 0.230 |
| Habermas-consensus (120) | **47.5** | 32.5 | 0.02 | 0.329 / 0.102 |
| HellaSwag (120) | **68.3** | 29.2 | <0.001 | 0.186 / 0.142 |
| HoVer claim verification (120) | **83.3** | 53.5 | <0.001 | 0.079 / 0.139 |
| Home-Appliance (720) | **91.8** | 31.8 | <0.001 | 0.048 / 0.203 |
| Humicroedit (120) | **58.0** | 43.5 | 0.04 | 0.180 / 0.211 |
| MMLU (120) | **43.3** | 25.0 | 0.002 | 0.164 / 0.189 |
| MMLU-Pro (120) | 17.5 | 10.8 | 0.17 | 0.200 / 0.280 |
| MuSR (120) | 46.7 | 40.8 | 0.41 | 0.269 / 0.181 |
| NLI4CT-2024 (120) | **72.8** | 49.6 | <0.001 | 0.181 / 0.160 |
| New Yorker caption matching (120) | **50.8** | 34.2 | 0.008 | 0.178 / 0.070 |
| POP909-chord-pitch-class (120) | **17.5** | 0.0 | <0.001 | 0.068 / nan |
| PhishNChips phishing decisions (480) | **58.8** | 44.6 | <0.001 | 0.352 / 0.326 |
| RAGTruth response-level hallucination (120) | **73.9** | 41.7 | <0.001 | 0.157 / 0.202 |
| RouterBench-0shot (240) | 11.7 | 11.2 | 1.00 | 0.229 / 0.338 |
| RouterBench-5shot (240) | 7.9 | 9.2 | 0.75 | 0.164 / 0.247 |
| SATA-Bench (689) | **72.7** | 54.0 | <0.001 | 0.175 / 0.355 |
| SGD-service-given-intent (120) | **79.2** | 49.2 | <0.001 | 0.102 / 0.134 |
| SimpleBench (10) | 30.0 | 30.0 | 1.00 | 0.324 / 0.206 |
| VAST (120) | **65.5** | 33.7 | <0.001 | 0.157 / 0.248 |
| When2Call MCQ (120) | **73.0** | 11.2 | <0.001 | 0.122 / 0.321 |
| WinoGrande (120) | **66.0** | 45.3 | 0.007 | 0.265 / 0.374 |
| iSarcasmEval-A-Ar (120) | **62.1** | 49.1 | <0.001 | 0.224 / 0.135 |
| iSarcasmEval-A-En (120) | 73.6 | 50.9 | 0.31 | 0.185 / 0.106 |
| iSarcasmEval-B-En (720) | **72.8** | 56.3 | <0.001 | 0.056 / 0.043 |
| iSarcasmEval-C-Ar (120) | 57.4 | 54.1 | 0.78 | 0.156 / 0.098 |
| iSarcasmEval-C-En (120) | **86.8** | 45.1 | <0.001 | 0.070 / 0.349 |

### Options in three orders

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| order.jev.ag_news (198) | 95.5 | 95.5 | 1.00 | 0.088 / 0.029 |
| order.jev.emotion (198) | **65.2** | 58.6 | 0.05 | 0.104 / 0.320 |
| order.jev.banking77_full (198) | **90.9** | 43.9 | <0.001 | 0.090 / 0.380 |
| order.app.support_triage (198) | 36.4 | **46.5** | <0.001 | 0.210 / 0.108 |
| order.app.model_routing_domain (198) | 62.1 | 57.6 | 0.12 | 0.188 / 0.149 |
| order.fresh.it_tickets (198) | 51.5 | 50.0 | 0.82 | 0.162 / 0.204 |
| order.fresh.atis_intent (198) | 66.7 | **79.8** | <0.001 | 0.161 / 0.163 |
| order.fresh.newsgroups (198) | 34.8 | 42.4 | 0.07 | 0.111 / 0.347 |
| order.fresh.request_routing (198) | **86.4** | 46.0 | <0.001 | 0.089 / 0.223 |

### 5 to 77 options

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| count.5 (100) | **98.0** | 88.0 | 0.006 | 0.046 / 0.137 |
| count.10 (100) | **97.0** | 77.0 | <0.001 | 0.063 / 0.106 |
| count.20 (100) | **98.0** | 70.0 | <0.001 | 0.062 / 0.231 |
| count.40 (100) | **98.0** | 58.0 | <0.001 | 0.051 / 0.322 |
| count.77 (100) | **92.0** | 43.0 | <0.001 | 0.064 / 0.394 |

### Yes/no asked in four ways

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| wording.app.email_spam (264) | 98.1 | 100.0 | 0.06 | 0.060 / 0.020 |
| wording.app.phishing (264) | 92.8 | **97.3** | 0.008 | 0.057 / 0.029 |
| wording.app.guardrails_jailbreak (264) | 78.0 | 71.6 | 0.06 | 0.130 / 0.204 |
| wording.app.moderation_toxicity (264) | **70.8** | 58.7 | <0.001 | 0.168 / 0.240 |
| wording.app.rag_relevance (264) | 68.2 | 61.4 | 0.05 | 0.069 / 0.205 |
| wording.fresh.prompt_injection (264) | 89.8 | 86.0 | 0.16 | 0.078 / 0.093 |
| wording.fresh.answer_relevance (264) | **87.1** | 81.4 | 0.03 | 0.066 / 0.050 |
| wording.fresh.trec07_spam (264) | 97.0 | 93.9 | 0.15 | 0.018 / 0.038 |
| wording.fresh.spamassassin_spam (264) | 81.8 | **93.9** | <0.001 | 0.043 / 0.051 |

### Yes/no questions turned around

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| turned.app.email_spam (100) | **97.0** | 1.0 | <0.001 | 0.048 / 0.971 |
| turned.app.phishing (100) | **93.0** | 17.0 | <0.001 | 0.065 / 0.643 |
| turned.app.guardrails_jailbreak (100) | **69.0** | 23.0 | <0.001 | 0.147 / 0.719 |
| turned.app.moderation_toxicity (100) | **73.0** | 48.0 | 0.001 | 0.153 / 0.343 |
| turned.app.rag_relevance (100) | 58.0 | 52.0 | 0.26 | 0.256 / 0.306 |
| turned.fresh.prompt_injection (100) | **98.0** | 25.0 | <0.001 | 0.037 / 0.662 |
| turned.fresh.answer_relevance (100) | **83.0** | 34.0 | <0.001 | 0.084 / 0.461 |
| turned.fresh.trec07_spam (100) | **96.0** | 51.0 | <0.001 | 0.035 / 0.436 |
| turned.fresh.spamassassin_spam (100) | 53.0 | 35.0 | 0.06 | 0.248 / 0.540 |

### Fourth new-data test

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| arXiv paper field (4th test) (289) | **90.7** | 60.6 | <0.001 | 0.140 / 0.146 |
| news section (4th test) (217) | 56.7 | **73.7** | <0.001 | 0.169 / 0.177 |
| GitHub issue type (4th test) (300) | 63.0 | 61.0 | 0.56 | 0.083 / 0.064 |
| Stack Exchange site (4th test) (172) | 65.7 | 70.9 | 0.30 | 0.089 / 0.230 |
| does the answer fit the question (4th test) (192) | **77.1** | 60.9 | 0.001 | 0.066 / 0.125 |
| app review stars (4th test) (300) | **45.0** | 26.7 | <0.001 | 0.188 / 0.518 |
| app review positive (4th test) (237) | **70.9** | 50.6 | <0.001 | 0.188 / 0.494 |
| multi4.arxiv (867) | **96.2** | 76.8 | <0.001 | 0.056 / 0.074 |
| multi4.issues (900) | **70.2** | 60.4 | <0.001 | 0.134 / 0.201 |

### Fourth new-data test, long documents

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| long4.arxiv (160) | 66.9 | 60.0 | 0.35 | 0.179 / 0.263 |
| long4.issues (160) | 50.0 | 56.9 | 0.40 | 0.417 / 0.297 |
| long4.questions (160) | 60.0 | 63.7 | 0.56 | 0.273 / 0.236 |
| long4.reviews (160) | **77.5** | 54.4 | <0.001 | 0.064 / 0.319 |

### Other languages (75 sets)


| | Languages | Judith | Laya | Ahead / level / behind |
|---|---|---|---|---|
| massive_intent | 14 | 71.7 | 43.8 | 14 / 0 / 0 |
| massive_scenario | 14 | 56.5 | 37.4 | 14 / 0 / 0 |
| xnli | 15 | 77.4 | 71.2 | 6 / 9 / 0 |
| stars | 16 | 40.1 | 25.8 | 6 / 10 / 0 |
| positive | 16 | 88.6 | 64.1 | 14 / 2 / 0 |

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| massive_intent.en (200) | **80.0** | 55.0 | <0.001 | 0.059 / 0.288 |
| massive_intent.de (200) | **71.0** | 47.5 | <0.001 | 0.093 / 0.365 |
| massive_intent.fr (200) | **79.5** | 49.5 | <0.001 | 0.042 / 0.333 |
| massive_intent.es (200) | **79.5** | 58.5 | <0.001 | 0.095 / 0.227 |
| massive_intent.pt (200) | **76.5** | 53.5 | <0.001 | 0.088 / 0.294 |
| massive_intent.ru (200) | **73.0** | 48.5 | <0.001 | 0.093 / 0.350 |
| massive_intent.tr (200) | **71.5** | 44.5 | <0.001 | 0.104 / 0.378 |
| massive_intent.ar (200) | **68.5** | 35.0 | <0.001 | 0.112 / 0.393 |
| massive_intent.hi (200) | **70.5** | 39.0 | <0.001 | 0.097 / 0.400 |
| massive_intent.ta (200) | **56.5** | 21.0 | <0.001 | 0.133 / 0.466 |
| massive_intent.zh-CN (200) | **70.0** | 52.0 | <0.001 | 0.108 / 0.318 |
| massive_intent.ja (200) | **78.0** | 52.0 | <0.001 | 0.051 / 0.317 |
| massive_intent.ko (200) | **73.0** | 44.0 | <0.001 | 0.072 / 0.353 |
| massive_intent.sw (200) | **56.0** | 12.5 | <0.001 | 0.083 / 0.535 |
| massive_scenario.en (200) | **67.5** | 54.5 | <0.001 | 0.105 / 0.303 |
| massive_scenario.de (200) | **55.0** | 35.0 | <0.001 | 0.162 / 0.462 |
| massive_scenario.fr (200) | **59.0** | 40.5 | <0.001 | 0.133 / 0.416 |
| massive_scenario.es (200) | **59.0** | 43.0 | <0.001 | 0.120 / 0.372 |
| massive_scenario.pt (200) | **58.0** | 43.0 | <0.001 | 0.136 / 0.382 |
| massive_scenario.ru (200) | **60.5** | 40.5 | <0.001 | 0.116 / 0.428 |
| massive_scenario.tr (200) | **54.5** | 33.0 | <0.001 | 0.101 / 0.463 |
| massive_scenario.ar (200) | **53.0** | 34.5 | <0.001 | 0.144 / 0.440 |
| massive_scenario.hi (200) | **54.5** | 34.5 | <0.001 | 0.158 / 0.432 |
| massive_scenario.ta (200) | **45.5** | 23.0 | <0.001 | 0.191 / 0.464 |
| massive_scenario.zh-CN (200) | **60.0** | 44.5 | <0.001 | 0.149 / 0.380 |
| massive_scenario.ja (200) | **59.0** | 47.5 | 0.003 | 0.115 / 0.349 |
| massive_scenario.ko (200) | **55.0** | 30.5 | <0.001 | 0.141 / 0.465 |
| massive_scenario.sw (200) | **50.5** | 20.0 | <0.001 | 0.119 / 0.560 |
| xnli.en (200) | 83.0 | 80.5 | 0.46 | 0.089 / 0.156 |
| xnli.de (200) | 82.5 | 79.0 | 0.26 | 0.085 / 0.146 |
| xnli.fr (200) | **87.5** | 81.0 | 0.04 | 0.119 / 0.128 |
| xnli.es (200) | **81.5** | 74.0 | 0.01 | 0.068 / 0.206 |
| xnli.ru (200) | 77.5 | 73.0 | 0.15 | 0.090 / 0.207 |
| xnli.tr (200) | 73.0 | 69.5 | 0.34 | 0.092 / 0.240 |
| xnli.ar (200) | **77.5** | 67.5 | 0.009 | 0.076 / 0.221 |
| xnli.hi (200) | **74.5** | 65.5 | 0.02 | 0.109 / 0.273 |
| xnli.ur (200) | 67.5 | 61.5 | 0.18 | 0.106 / 0.283 |
| xnli.vi (200) | 75.5 | 69.0 | 0.07 | 0.078 / 0.236 |
| xnli.th (200) | **75.5** | 66.5 | 0.02 | 0.057 / 0.264 |
| xnli.el (200) | **82.0** | 73.5 | 0.02 | 0.080 / 0.207 |
| xnli.bg (200) | 77.0 | 72.5 | 0.16 | 0.053 / 0.203 |
| xnli.zh (200) | 80.0 | 75.0 | 0.15 | 0.081 / 0.178 |
| xnli.sw (200) | 66.5 | 60.5 | 0.18 | 0.054 / 0.277 |
| stars.de (60) | 41.7 | 28.3 | 0.06 | 0.140 / 0.552 |
| positive.de (60) | **90.0** | 58.3 | <0.001 | 0.083 / 0.329 |
| stars.fr (60) | 38.3 | 23.3 | 0.08 | 0.157 / 0.582 |
| positive.fr (60) | **88.3** | 66.7 | 0.01 | 0.110 / 0.252 |
| stars.es (60) | **51.7** | 25.0 | <0.001 | 0.100 / 0.587 |
| positive.es (60) | **96.7** | 66.7 | <0.001 | 0.094 / 0.272 |
| stars.it (60) | **46.7** | 30.0 | 0.04 | 0.078 / 0.514 |
| positive.it (60) | **88.3** | 63.3 | 0.001 | 0.065 / 0.315 |
| stars.jp (60) | 33.3 | 26.7 | 0.39 | 0.202 / 0.527 |
| positive.jp (60) | **86.7** | 66.7 | 0.01 | 0.043 / 0.260 |
| stars.br (60) | **43.3** | 18.3 | <0.001 | 0.134 / 0.627 |
| positive.br (60) | **96.7** | 68.3 | <0.001 | 0.082 / 0.233 |
| stars.kr (60) | 33.3 | 25.0 | 0.27 | 0.177 / 0.557 |
| positive.kr (60) | **86.7** | 58.3 | <0.001 | 0.070 / 0.375 |
| stars.tr (60) | 26.7 | 26.7 | 1.00 | 0.218 / 0.553 |
| positive.tr (60) | 81.7 | 66.7 | 0.06 | 0.071 / 0.296 |
| stars.nl (60) | **50.0** | 28.3 | 0.01 | 0.168 / 0.519 |
| positive.nl (60) | **96.7** | 70.0 | <0.001 | 0.107 / 0.248 |
| stars.sa (60) | 36.7 | 25.0 | 0.23 | 0.143 / 0.529 |
| positive.sa (60) | **83.3** | 58.3 | 0.001 | 0.105 / 0.352 |
| stars.id (60) | 33.3 | 25.0 | 0.23 | 0.213 / 0.544 |
| positive.id (60) | **96.7** | 60.0 | <0.001 | 0.099 / 0.338 |
| stars.ru (60) | 33.3 | 23.3 | 0.18 | 0.149 / 0.590 |
| positive.ru (60) | 78.3 | 68.3 | 0.18 | 0.103 / 0.266 |
| stars.cn (25) | 40.0 | 24.0 | 0.29 | 0.195 / 0.606 |
| positive.cn (52) | **80.8** | 61.5 | 0.01 | 0.070 / 0.373 |
| stars.pl (60) | **46.7** | 26.7 | 0.008 | 0.112 / 0.527 |
| positive.pl (60) | **91.7** | 73.3 | 0.02 | 0.094 / 0.231 |
| stars.vn (60) | 38.3 | 28.3 | 0.24 | 0.151 / 0.514 |
| positive.vn (60) | **90.0** | 60.0 | <0.001 | 0.081 / 0.346 |
| stars.th (60) | **48.3** | 28.3 | 0.02 | 0.187 / 0.528 |
| positive.th (60) | **85.0** | 58.3 | 0.002 | 0.049 / 0.330 |

### Fourth new-data test, other languages

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| fresh4ml.de.news_section (90) | 83.3 | 80.0 | 0.55 | 0.116 / 0.119 |
| fresh4ml.fr.news_section (89) | 76.4 | 73.0 | 0.55 | 0.103 / 0.197 |
| fresh4ml.es.news_section (86) | 83.7 | 74.4 | 0.06 | 0.081 / 0.165 |
| fresh4ml.nl.news_section (67) | **85.1** | 73.1 | 0.02 | 0.059 / 0.269 |
| fresh4ml.ja.news_section (73) | 65.8 | 64.4 | 1.00 | 0.199 / 0.312 |
| fresh4ml.ko.news_section (80) | **65.0** | 53.8 | 0.04 | 0.150 / 0.349 |
| fresh4ml.tr.news_section (94) | 79.8 | 74.5 | 0.23 | 0.094 / 0.210 |
| fresh4ml.vi.news_section (96) | 83.3 | 77.1 | 0.11 | 0.103 / 0.172 |
| fresh4ml.zh.news_section (64) | 84.4 | 73.4 | 0.07 | 0.103 / 0.179 |
| fresh4ml.pl.news_section (50) | **100.0** | 88.0 | 0.03 | 0.084 / 0.111 |
| fresh4ml.ru.news_section (78) | **82.1** | 70.5 | 0.004 | 0.136 / 0.253 |
| fresh4ml.hi.news_section (80) | 85.0 | 81.2 | 0.58 | 0.065 / 0.169 |
| fresh4ml.stars.pt (75) | **49.3** | 24.0 | <0.001 | 0.136 / 0.603 |
| fresh4ml.positive.pt (80) | 70.0 | 61.3 | 0.14 | 0.212 / 0.335 |
| fresh4ml.stars.zh (25) | 32.0 | 24.0 | 0.62 | 0.208 / 0.668 |
| fresh4ml.positive.zh (50) | **90.0** | 60.0 | <0.001 | 0.088 / 0.360 |
| fresh4ml.stars.de (74) | **58.1** | 24.3 | <0.001 | 0.121 / 0.573 |
| fresh4ml.positive.de (80) | **77.5** | 60.0 | 0.004 | 0.137 / 0.352 |
| fresh4ml.stars.es (75) | **45.3** | 21.3 | <0.001 | 0.091 / 0.625 |
| fresh4ml.positive.es (80) | **83.8** | 55.0 | <0.001 | 0.095 / 0.395 |
| fresh4ml.stars.fr (75) | **50.7** | 22.7 | <0.001 | 0.078 / 0.614 |
| fresh4ml.positive.fr (80) | **75.0** | 55.0 | <0.001 | 0.116 / 0.406 |
| fresh4ml.stars.id (75) | **34.7** | 18.7 | 0.004 | 0.181 / 0.658 |
| fresh4ml.positive.id (80) | **76.2** | 61.3 | 0.01 | 0.131 / 0.339 |
| fresh4ml.stars.it (74) | **50.0** | 28.4 | 0.002 | 0.079 / 0.562 |
| fresh4ml.positive.it (80) | **72.5** | 61.3 | 0.04 | 0.164 / 0.345 |
| fresh4ml.stars.ja (75) | **49.3** | 26.7 | <0.001 | 0.100 / 0.547 |
| fresh4ml.positive.ja (80) | **80.0** | 58.8 | <0.001 | 0.094 / 0.375 |
| fresh4ml.stars.ko (75) | 33.3 | 25.3 | 0.18 | 0.153 / 0.552 |
| fresh4ml.positive.ko (80) | **66.2** | 53.8 | 0.002 | 0.231 / 0.435 |
| fresh4ml.stars.nl (75) | **49.3** | 26.7 | <0.001 | 0.090 / 0.571 |
| fresh4ml.positive.nl (80) | **86.2** | 66.2 | <0.001 | 0.084 / 0.284 |
| fresh4ml.stars.pl (74) | **40.5** | 25.7 | 0.02 | 0.132 / 0.558 |
| fresh4ml.positive.pl (79) | **83.5** | 68.4 | 0.004 | 0.102 / 0.253 |
| fresh4ml.stars.ru (75) | 30.7 | 22.7 | 0.18 | 0.214 / 0.614 |
| fresh4ml.positive.ru (80) | **65.0** | 53.8 | 0.01 | 0.216 / 0.406 |
| fresh4ml.stars.ar (74) | **45.9** | 23.0 | 0.002 | 0.138 / 0.577 |
| fresh4ml.positive.ar (80) | **80.0** | 61.3 | <0.001 | 0.076 / 0.335 |
| fresh4ml.stars.th (75) | 34.7 | 22.7 | 0.08 | 0.116 / 0.591 |
| fresh4ml.positive.th (80) | **87.5** | 58.8 | <0.001 | 0.082 / 0.356 |
| fresh4ml.stars.tr (75) | **37.3** | 18.7 | 0.003 | 0.175 / 0.639 |
| fresh4ml.positive.tr (80) | **72.5** | 53.8 | 0.001 | 0.164 / 0.413 |
| fresh4ml.stars.vi (74) | **37.8** | 21.6 | 0.008 | 0.116 / 0.590 |
| fresh4ml.positive.vi (80) | **78.8** | 55.0 | <0.001 | 0.093 / 0.408 |

### Fourth new-data test, long documents in other languages

| Set (questions) | Judith | Laya | Paired p | Calibration error |
|---|---|---|---|---|
| long4ml.de.news (24) | 75.0 | 58.3 | 0.29 | 0.182 / 0.347 |
| long4ml.fr.news (24) | **75.0** | 41.7 | 0.008 | 0.187 / 0.381 |
| long4ml.es.news (24) | **70.8** | 33.3 | 0.004 | 0.105 / 0.551 |
| long4ml.nl.news (24) | 66.7 | 45.8 | 0.27 | 0.167 / 0.420 |
| long4ml.ja.news (24) | 54.2 | 62.5 | 0.69 | 0.323 / 0.386 |
| long4ml.ko.news (24) | 45.8 | 37.5 | 0.69 | 0.447 / 0.538 |
| long4ml.tr.news (24) | 70.8 | 62.5 | 0.75 | 0.192 / 0.384 |
| long4ml.vi.news (24) | 70.8 | 58.3 | 0.55 | 0.158 / 0.451 |
| long4ml.zh.news (24) | 54.2 | 62.5 | 0.79 | 0.371 / 0.403 |
| long4ml.pl.news (24) | 66.7 | 66.7 | 1.00 | 0.254 / 0.331 |
| long4ml.ru.news (24) | 62.5 | 54.2 | 0.69 | 0.273 / 0.312 |
| long4ml.hi.news (24) | 58.3 | 62.5 | 1.00 | 0.294 / 0.386 |

## 8. Questions written by hand

442 questions in 19 small tasks, written on 1 January 2027 by the AI assistant that helped build Judith, after both models were finished, and scored
once. Judith 81.9% right, Laya 70.8%, Laya's newer engine 63.1%. The lead comes from long logs (86.2 against 57.5) and other languages (short texts: 88.2
against 71.1); on short English texts the difference is not significant (79.0 against 74.5), and Laya is better at sending messages to the right team
(100 against 75). The author knew what each model is good at, so this is a sanity check and not an independent test.

## Raw numbers

In [`results/`](../results/): `v2_vs_laya.json` and `ml_v2_vs_laya.json` (sections 1, 2 and 7), `*_best_mode.json` and
`v2_newer_engine_partial.json` (section 3), `v2_learning_from_labels.json` (section 4), `v2_check.json` (section 5, cutoffs from your own examples), `v2_lite.json` (section 6, lite models), `v2_speed.json` (section 6).

## Caveats

- **Sets that Laya was trained on.** By its own benchmark script AG News, the support tickets, Enron spam, phishing and MS MARCO are part of its training
  data, for the tickets and phishing the very test items. They are marked ¹.
- **Sets that ours may have seen.** judith-v2 starts from vela3.1-fast, whose authors list MASSIVE and parts of the Decision Index in its training
  data, and possibly Banking77. The scopes made of them are no evidence for new data; section 2 is.
- **Overlap.** Our training data was checked against every test item in both directions (10-word sequences, 30%) and overlapping rows were
  removed before training. For judith-v1 a part of this check was missing: 116 of the 6,999 short public test items have a third
  or more of their text in one of its training sets.
- **Looks at the tests.** The first three new-data tests and the public short sets were scored with earlier versions of Judith, so choices made
  in between may lean towards them. The fourth new-data test was built after the models were fixed and scored once.
- **Many comparisons.** With this many sets, a few "significant" differences are chance, in either direction.
- **One laptop.** Times depend on the machine; the ratio between the models is what carries over.
