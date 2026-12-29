# Model card: judith-v1

## Summary

| | |
|---|---|
| Task | Typed decisions over text or JSON: choice (one of N options), yes/no, score (one of N ordered levels) |
| Architecture | ModernBERT-large encoder (395M parameters) + a small scoring head (1.1M); all questions in one pass |
| Starting point | [`tasksource/ModernBERT-large-nli`](https://huggingface.co/tasksource/ModernBERT-large-nli) (Apache-2.0) |
| Context | 2,048 tokens, questions and options included |
| Weights | bfloat16 safetensors, 759 MB |
| Language | English |
| Training | 2 epochs, AdamW (3e-5 encoder, 1e-4 head), bottom 10 encoder layers and embeddings frozen, bf16 autocast, cosine schedule; then 1 more epoch from those weights at half the learning rate with long-document and star-rating data added; raw and moving-average weights both scored on validation each epoch, the better kept |
| Calibration | contextual calibration (strength per question type) and one temperature per type, chosen on validation only |

## Intended use

Fast, cheap, calibrated decisions inside software: routing, triage, filtering, moderation, guardrails, intent,
relevance checks, simple ratings. Use the probabilities: route low-confidence cases to a person or a larger model.

Not intended for decisions that need reasoning over many steps, facts not in the input, or languages other than
English. Do not use it as the only safeguard where a wrong answer causes serious harm.

## Training data

About 53,000 cases (103,000 questions), each a state with one to four typed questions, recast from public datasets:

- Topic and category: DBpedia-14, Yahoo Answers topics, AG News (train split), CLINC150, Bitext customer support,
  support-ticket router (cngchis/Support-Ticket-Router-12K-Cleaned), multiclass email classification.
- Sentiment and emotion: Yelp reviews, IMDB, GoEmotions, TweetEval (sentiment, hate, offensive).
- Ratings: Amazon reviews (SetFit/amazon_reviews_multi_en) and Yelp reviews as 1-to-5 and 1-to-3 star scores, Civil
  Comments toxicity in four levels.
- Long documents (1,200 to 7,000 characters): several DBpedia entries, Yahoo Answers posts, Enron emails or Yelp
  reviews joined into one document, asking whether one of a given kind is among them; AG News stories joined, asking
  for the main topic.
- Inference, paraphrase, similarity: MultiNLI, PAWS, STS-B.
- Question answering and relevance: SQuAD v2, BoolQ, HotpotQA, ARC, OpenBookQA, CommonsenseQA, MS MARCO (train split).
- Email: SMS spam, UniqueData email spam, Enron spam (SetFit train split), real email from CEAS-08, TREC-05, TREC-06 and
  Ling (puyang2025/seven-phishing-email-datasets), phishing (zefang-liu/phishing-email-dataset, with every
  SpamAssassin email removed), a benign/phishing email set (darkknight25).
- Safety: Civil Comments, jailbreak-classification, deepset prompt-injections, neuralchemy prompt injections.
- Routing by domain: AQuA-RAT, CodeAlpaca, WritingPrompts, TriviaQA, synthetic text-to-SQL, SODA, Dolly.
- Other: Adult census (tabular as text), template-generated decision cases.

Every training item was checked against all evaluation text (10-word shingles, 30% overlap or exact match for short
fields) and dropped if it overlapped. Laya's test rows were also kept out by split or position.

Several of these datasets carry research-only or non-commercial terms. Check them before any commercial use of the
weights.

## Evaluation

See [results.md](results.md). Headline: on seven test sets built from items posted after the model was frozen, 71.2%
average vs 57.3% for Laya's general checkpoint (a second such test: 76.2% vs 60.2%); on 19 public test sets, 72.9% vs
68.3%.

## Limitations and risks

- English only; behaviour on other languages is untested.
- Inherits biases of its source datasets (for example, toxicity labels from Civil Comments).
- One training run; single test-set scores vary by several points between seeds.
- Score questions (ordered levels) are the weakest type.
- Inputs over the context window are cut (reported in `usage["truncated"]`); `predict_long` reads them in windows but
  gives many false alarms on long yes/no questions.
