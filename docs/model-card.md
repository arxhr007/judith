# Model card: judith-v2 and judith-ml-v2

## Summary

| | judith-v2 (English) | judith-ml-v2 (multilingual) |
|---|---|---|
| Task | Typed decisions over text or JSON: choice (one of N options), yes/no, score (one of N ordered levels) | the same |
| Encoder | UltraBERT, 380M parameters | mmBERT-base, 309M parameters |
| Starting point | [`vllm-sr/vela3.1-fast`](https://huggingface.co/vllm-sr/vela3.1-fast) (Apache-2.0), a decision model built on [`dmis-lab/UltraBERT-380M`](https://huggingface.co/dmis-lab/UltraBERT-380M) | [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) (MIT), after our own inference training |
| Scoring head | vela's: marker of the option + marker of the question against the mean of the text, plus a small network on the option | the same design, trained from scratch |
| Context | 16,384 tokens, questions and options included | the same |
| Weights | float16 safetensors, 767 MB | 621 MB |
| Languages | English | Tested in 23: Arabic, Bulgarian, Chinese, Dutch, English, French, German, Greek, Hindi, Indonesian, Italian, Japanese, Korean, Polish, Portuguese, Russian, Spanish, Swahili, Tamil, Thai, Turkish, Urdu, Vietnamese. Questions and options were in English; the texts were in these languages |
| Training | 461,046 cases, 138 million tokens, one pass, AdamW (1.5e-05 encoder, 5e-05 head), eight lowest layers fixed, moving average of the weights; averaging with the starting weights did not help on validation and was not used | 614,363 cases, 121 million tokens, one pass, AdamW (4e-05 encoder, 0.00013 head), all layers, the word table fixed |
| Hardware | one laptop GPU (RTX 5060, 8 GB), 8.2 hours | 4.6 hours |
| Calibration | one temperature per question type, for choices also by the number of options, a shift for yes/no (short and long texts apart); validation data only | the same |

Made by Aaron Thomas (arxhr007). Licence of the weights: [Apache-2.0](../LICENSE); the parts by others keep their own
licences ([NOTICE](../NOTICE)).

## What comes from others

judith-v2 is a further trained version of vela3.1-fast. The encoder (UltraBERT), the input layout with its marker tokens, the
scoring head and a good part of the general ability come from there; its authors' card and licence apply to that part. Ours
are the shared positions that make the order of options irrelevant, the training data and training below, the calibration and
this package. vela3.1-fast had itself seen some public benchmarks in training: MASSIVE, parts of the Decision Index and possibly
Banking77 are therefore not unseen for judith-v2.

## Intended use

Fast, cheap, calibrated decisions inside software: routing, triage, filtering, moderation, guardrails, intent,
relevance checks, simple ratings. Use the probabilities: route low-confidence cases to a person or a larger model.

Not intended for decisions that need reasoning over many steps, or facts not in the input. Do not use it as the only safeguard where a wrong answer causes serious harm.

## Training data

Public datasets recast as typed questions, 461,046 cases for the English model and 614,363 for the multilingual one:

- **General mix:** `tasksource/tasksource-jev-typed-decisions` (some 570 task labels in English, 151 in other languages, capped per source) and
  `tasksource/procedural-typed-decisions` (English model only).
  Despite its name, the first holds no answers from TypeSafe's Jev: by its authors' account the labels come from the original datasets.
- **Topics, intents, tickets:** AG News, DBpedia, Yahoo Answers, Web of Science, CLINC150, Bitext customer support,
  Tobi-Bueck/customer-support-tickets (English and German), cngchis/Support-Ticket-Router.
- **Email and safety:** SMS spam, UniqueData email spam, Enron, CEAS-08, TREC-05, TREC-06, Ling, phishing collections, Civil Comments,
  jailbreak and prompt injection sets (deepset, neuralchemy, SPML, In-The-Wild Jailbreak Prompts, PromptShield, WildGuardMix).
- **Sentiment, emotion, ratings:** Yelp, IMDB, Amazon reviews, GoEmotions, TweetEval, SemEval-2018 emotions, EmpatheticDialogues.
- **Inference, answers, relevance:** MultiNLI, PAWS, STS-B, SQuAD v2, BoolQ, HotpotQA, ARC, OpenBookQA, CommonsenseQA, MS MARCO.
- **Long documents** (500 to 13,500 tokens): items of known classes one after another, contracts (CUAD, LEDGAR), Wikipedia articles, HotpotQA.
- **Other languages** (multilingual model): translated inference pairs in 29 languages including XNLI's official training translations, MTOP, SIB-200,
  Amazon reviews, TyDi QA, MLSUM news (German, Russian), decisions-de, and machine translations of our own English cases.
- **Yes/no questions asked both ways** ("Is this spam?", "Is this a legitimate email?"), English model only.

**Licences of the data.** Several sets are non-commercial (Tobi-Bueck tickets: CC BY-NC 4.0), one small set does not allow modified versions
(UniqueData email spam: CC BY-NC-ND 4.0, 82 cases), others are share-alike (SQuAD, HotpotQA, BoolQ, Dolly, DBpedia), and many state no licence or one we
did not check one by one (the tasksource collection). What such terms mean for trained weights is legally unsettled. Our
licence does not change the terms of the data: check this list before you use the weights in a business.

Every training item was checked against all evaluation text (10-word shingles, 30% overlap, or exact match for short
fields) and dropped if it overlapped. Laya's test rows were also kept out by split or position.

## Evaluation

See [results.md](results.md). On items newer than Laya's models, the models we started from and our training data, scored once: judith-v2 70.6 against 60.2 for Laya's general checkpoint (mean over nine sets), 63.6 against 58.7 on long
documents (three of four sets level), judith-ml-v2 65.9 against 50.1 in other languages. Laya is ahead on news sections, support tickets, flight
intents, spam and phishing.

## Limitations and risks

- **Confidence is too high on new kinds of text.** The shipped `accept` cutoffs aim at 90% right. On the newest short English items 84% of the accepted
  choices and 83% of the accepted yes/no answers were right, on long documents 64%. Run `check` on your own examples before
  automating anything.
- **Long yes/no questions** ("is there an X somewhere in here?") are right in about 60% to 65% of cases on new long documents.
- **News sections, support queues, spam and phishing** are weaker than Laya's, see [results.md](results.md). Do not use Judith as the only filter against phishing.
- **The multilingual model can miss one dangerous sentence among many harmless ones:** in one check the probability of phishing fell from 0.96 for the sentence alone
  to 0.68 after ten harmless sentences and 0.23 after thirty. Ask about each message separately.
- **The multilingual model is slower than Laya's on long texts:** at 12,000 tokens 1.4 times the time on a GPU and three times on a CPU.
- **Star ratings and other ordered levels** are the weakest question type (45% exactly right on 1 to 5 stars). The multilingual model called all of five messages
  of different urgency "not urgent".
- **The models read text only.** For pictures, recordings and video the package first lets other models put them into words
  ([guide](questions.md#pictures-and-video)); their mistakes become Judith's.
- One training run each; the scores of single sets move by several points between runs.
- Biases of the source datasets carry over, for example what counts as toxic.
