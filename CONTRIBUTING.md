# Contributing

Issues and pull requests are welcome. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

- **Bugs:** include the state, the questions and the output (or error), plus your OS, Python, PyTorch and device.
- **Wrong answers:** examples where Judith answers badly are useful, especially with the expected answer and where
  the text comes from. Do not post private data.
- **Code:** keep changes small and focused. Run `ruff check judith eval tests examples` and `pytest -q tests` before
  opening a pull request. With a model folder, also run `JUDITH_MODEL=path pytest -q tests/test_api.py`.
- **Licence:** contributions to the code are under [Apache-2.0](LICENSE), like the rest of it.
- **Results:** a claim about accuracy or speed needs the command and the raw output that produced it.
