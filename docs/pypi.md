# Judith

**A small, fast decision model.** Give it a text and typed questions: pick one option, yes or no, or a score. It answers all of them in one
call, with a probability for every answer. It runs on your own computer.

```
pip install judith
```

```python
import judith

model = judith.load("arxhr007/judith-v2")     # downloaded once from Hugging Face
out = model.predict("My card was charged twice, please refund one.", judith.questions("support"))
out["answers"]["team"]["choice"]              # "billing"
```

- About 40 ms per text on a laptop GPU, half a second or less on its CPU
- Texts up to 16,384 tokens in one piece, recordings with `judith[audio]`, pictures with `judith[images]`
- Lite versions (`judith-v2-lite`, `judith-ml-v2-lite`) that need under 1 GB of memory for short texts and no graphics card
- English (`judith-v2`) and 22 other tested languages (`judith-ml-v2`)
- Learns from your examples in seconds, without training, and tells you how much you can automate
- A [LangChain](https://github.com/arxhr007/judith/blob/main/docs/langchain.md) decision model (`judith[langchain]`)
- Command line (`judith`), HTTP server (`judith-serve`) and a server for AI assistants (`judith-mcp`)

It is too sure of itself on new kinds of text, and it is not a phishing filter on its own: read
[what to know before you use it](https://github.com/arxhr007/judith#know-before-you-use-it).

**Licence:** Apache-2.0, code and model weights. Part of the training data has non-commercial terms, see the model card.

[Guide](https://github.com/arxhr007/judith/blob/main/docs/questions.md) ·
[Results](https://github.com/arxhr007/judith/blob/main/docs/results.md) ·
[Source](https://github.com/arxhr007/judith)
