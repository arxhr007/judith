"""ONNX backend checks. Needs a model folder with an export:
    judith export-onnx models/judith-v1
    JUDITH_MODEL=models/judith-v1 python -m pytest tests/test_onnx.py
Checks that onnxruntime gives the same answers as PyTorch on CPU (batches, both orders, fast mode, long documents),
that the tokenizers-only tokenizer matches transformers, and that the ONNX path never imports PyTorch."""
import os
import random
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import judith  # noqa: E402

MODEL = os.environ.get("JUDITH_MODEL", "models/judith-v1")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(MODEL, "onnx", "encoder.onnx")),
                                reason="no ONNX export (run: judith export-onnx MODEL)")
Q = {"spam": {"type": "noul", "instructions": "Is `email` spam?"},
     "topic": {"type": "choice", "instructions": "What is `email` about?",
               "criteria": {"billing": "invoices and payments", "shipping": "", "account": "", "other": ""}},
     "urgency": {"type": "score", "instructions": "How urgent is `email`?", "criteria": ["not", "somewhat", "very"]}}
WORDS = ("the order invoice refund password account shipping late please help urgent click link free win money "
         "today café naïve 東京 Ünïcödé").split()


def _states(seed=0):
    rng = random.Random(seed)
    return [{"email": " ".join(rng.choice(WORDS) for _ in range(n))} for n in (1, 5, 40, 200, 700, 1600)]


def _pick(a):
    return a.get("choice", a.get("answer", a.get("level")))


@pytest.fixture(scope="module")
def both():
    return judith.load(MODEL, device="cpu"), judith.load(MODEL, backend="onnx")


@pytest.mark.parametrize("fast", [False, True])
def test_same_answers_as_pytorch(both, fast):
    pt, ox = both
    states = _states()
    a = pt.predict_batch(states, Q, batch_size=4, fast=fast)
    b = ox.predict_batch(states, Q, batch_size=4, fast=fast)
    for x, y in zip(a, b):
        for q in Q:
            assert _pick(x["answers"][q]) == _pick(y["answers"][q])
            assert abs(x["answers"][q]["confidence"] - y["answers"][q]["confidence"]) < 2e-3


def test_long_documents_match(both, monkeypatch):
    pt, ox = both
    for m in both:
        monkeypatch.setattr(m, "max_len", 2048)      # shorter than the text, whatever the model's own window
    doc = {"email": " ".join(_states(3)[-1]["email"] for _ in range(3))}
    a, b = pt.predict_long(doc, Q, fast=True), ox.predict_long(doc, Q, fast=True)
    assert a["usage"]["windows"] == b["usage"]["windows"] > 1
    for q in Q:
        assert _pick(a["answers"][q]) == _pick(b["answers"][q])
        assert a["answers"][q]["window"] == b["answers"][q]["window"]


def test_tokenizer_matches_transformers(both):
    pt, ox = both
    for s in _states(5):
        t = s["email"]
        assert pt.tok(t, add_special_tokens=False)["input_ids"] == ox.tok(t, add_special_tokens=False)["input_ids"]


def test_onnx_path_does_not_import_torch():
    code = ("import sys, judith; m = judith.load(%r, backend='onnx'); "
            "m.predict('hello', {'q': {'type': 'noul', 'instructions': 'Is this a greeting?'}}); "
            "print('torch' in sys.modules, 'transformers' in sys.modules)" % MODEL)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.split()[-2:] == ["False", "False"]


def test_bad_backend_arguments():
    with pytest.raises(ValueError):
        judith.load(MODEL, backend="onnx", device="cuda")
    with pytest.raises(ValueError):
        judith.load(MODEL, backend="tensorrt")


def test_several_yes_no_questions_match(both):
    topics = ("football", "cooking", "medicine", "banking")
    qs = {t: {"type": "noul", "instructions": f"Is `text` about {t}?"} for t in topics}
    state = {"text": "The striker scored twice and the home team won the football cup final on Saturday."}
    a, b = (m.predict(state, qs)["answers"] for m in both)
    assert [t for t in qs if b[t]["answer"]] == ["football"]
    for t in qs:
        assert abs(a[t]["noul"] - b[t]["noul"]) < 2e-3
