"""Lite models: a folder with 8-bit weights that runs on ONNX Runtime. Needs the lite folder and the model it was made from:
    judith export-onnx models/judith-v2 && judith export-onnx models/judith-v2 --lite --out models/judith-v2-lite
    JUDITH_MODEL=models/judith-v2 python -m pytest tests/test_lite.py"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import judith  # noqa: E402

MODEL = os.environ.get("JUDITH_MODEL", "models/judith-v2")
LITE = MODEL.rstrip("/\\") + "-lite"
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(LITE, "onnx", "encoder.onnx")), reason="no lite model folder")
Q = {"spam": {"type": "noul", "instructions": "Is this message spam?"},
     "team": {"type": "choice", "instructions": "Which team should read it?",
              "criteria": {"billing": "invoices and payments", "tech support": "bugs and outages", "sales": "pricing and buying"}},
     "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["not urgent", "soon", "right now"]}}
TEXTS = ["My card was charged twice, please refund one.", "YOU WON! Click here to claim $5,000 now!!!",
         "The whole site is down and no customer can log in, please fix it now!", "How much is the plan for 20 people?",
         "Die App stürzt beim Start ab.", "The meeting moved to 3 pm, same room. " * 30]


@pytest.fixture(scope="module")
def lite():
    return judith.load(LITE)


def test_close_to_the_full_model(lite):
    full = judith.load(MODEL, device="cpu")
    for a, b in zip(full.predict_batch(TEXTS, Q), lite.predict_batch(TEXTS, Q)):
        for q in Q:
            x, y = a["answers"][q], b["answers"][q]
            assert abs(x["confidence"] - y["confidence"]) < 0.05
            if x["confidence"] > 0.6:
                assert all(x.get(k) == y.get(k) for k in ("choice", "answer", "level"))


def test_loads_by_itself_without_pytorch():
    code = ("import sys, judith; m = judith.load(%r); print(type(m).__name__, 'torch' in sys.modules, 'transformers' in sys.modules)"
            % LITE)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.split()[-3:] == ["JudithOnnx", "False", "False"]


def test_processor_only():
    with pytest.raises(ValueError, match="processor only"):
        judith.load(LITE, device="cuda")
    with pytest.raises(ValueError, match="lite model"):
        judith.load(LITE, backend="torch")
    with pytest.raises(ValueError, match="lite model"):
        judith.load(MODEL, quantize=True)


def test_is_its_own_model(lite):
    full, small = (json.load(open(os.path.join(p, "judith.json"), encoding="utf8")) for p in (MODEL, LITE))
    assert small["name"] == full["name"] + "-lite" and small["made_from"] == full["weights_sha256"] != small["weights_sha256"]
    examples = [(t, {"spam": Q["spam"]}, {"spam": i % 2 == 0}) for i, t in enumerate(TEXTS[:4] * 3)]
    heads = lite.fit(examples)
    assert lite.predict(TEXTS[0], {"spam": Q["spam"]}, heads=heads)["answers"]["spam"]["confidence"] > 0
    with pytest.raises(ValueError):
        judith.load(MODEL, backend="onnx").predict(TEXTS[0], {"spam": Q["spam"]}, heads=heads)


def test_missing_runtime_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match=r"judith\[onnx\]"):
        judith.load(LITE)


def test_does_not_write_over_a_full_model():
    from judith.onnx_backend import export_lite
    pytest.importorskip("onnx_ir")
    with pytest.raises(ValueError, match="another model"):
        export_lite(MODEL, MODEL)


def test_command_line(tmp_path):
    (tmp_path / "q.json").write_text(json.dumps(Q), encoding="utf8")
    out = subprocess.run([sys.executable, "-m", "judith", LITE, "--questions", str(tmp_path / "q.json"), "--state", TEXTS[0]],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["answers"]["team"]["choice"] == "billing"


def test_order_of_options_does_not_matter(lite):
    team = Q["team"]["criteria"]
    turned = {"team": dict(Q["team"], criteria=dict(reversed(team.items())))}
    for t in TEXTS:
        a, b = (lite.predict(t, q)["answers"]["team"] for q in ({"team": Q["team"]}, turned))
        assert a == b
