"""The System One endpoint (POST /v1/systemone) with a stub model (no weights; run in CI)."""
import gzip
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judith import serve  # noqa: E402

QUESTIONS = {
    "bug": {"type": "noul", "instructions": "Does it report a bug?", "criteria": {"true": "something is broken"}},
    "team": {"type": "choice", "instructions": {"task": "Which team?"}, "criteria": {"billing": None, "tech": {"does": "errors"}}},
    "mood": {"type": "score", "instructions": "How angry?", "criteria": ["calm", {"level": "angry"}]},
}


class _Stub:
    def predict_long(self, state, questions, **kw):
        self.seen = state, questions, kw
        return {"usage": {"state_tokens": 7}, "answers": {
            "bug": {"type": "noul", "noul": 0.9, "answer": True, "confidence": 0.9},
            "team": {"type": "choice", "choice": "tech", "confidence": 0.8, "probabilities": {"billing": 0.2, "tech": 0.8}},
            "mood": {"type": "score", "score": 0.6, "level": 1, "confidence": 0.6, "legend": {"0": "x", "1": "y"},
                     "probabilities": {"0": 0.4, "1": 0.6}}}}


@pytest.fixture
def server():
    stub = _Stub()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(stub, "judith-v2", "s3cret"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield stub, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _call(url, body=None, encoding=None, key="s3cret", path="/v1/systemone"):
    data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
    head = {"Content-Type": "application/json", "Authorization": f"Bearer {key}", "Content-Encoding": encoding or "identity"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url + path, data=data, headers=head)) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_answers_have_the_shape_of_the_format(server):
    stub, url = server
    body = {"model": "jev-latest", "state": {"message": "It crashes"}, "questions": QUESTIONS}
    code, out = _call(url, body, path="/v1/systemone?model=jev-latest")
    assert code == 200
    assert out == {"model": "judith-v2", "usage": {"input_tokens": 7, "output_tokens": 0}, "answers": {
        "bug": {"type": "noul", "noul": 0.9},
        "team": {"type": "choice", "choice": "tech", "confidence": 0.8, "probabilities": {"billing": 0.2, "tech": 0.8}},
        "mood": {"type": "score", "score": 0.6, "confidence": 0.6, "probabilities": {"0": 0.4, "1": 0.6},
                 "legend": {"0": "calm", "1": {"level": "angry"}}}}}
    state, asked, _ = stub.seen
    assert state == {"message": "It crashes"}
    assert asked["bug"]["criteria"] == {"true": "something is broken", "false": "anything else"}
    assert asked["team"] == {"type": "choice", "instructions": '{"task": "Which team?"}',
                             "criteria": {"billing": "", "tech": '{"does": "errors"}'}}


def test_models_and_key(server):
    _, url = server
    code, out = _call(url, path="/v1/models")
    assert code == 200 and [m["name"] for m in out["models"]] == ["judith-v2"]
    assert _call(url, path="/v1/models", key="wrong")[0] == 401
    code, out = _call(url, {"state": "x", "questions": QUESTIONS}, key="wrong")
    assert code == 401 and "API key" in out["detail"]


@pytest.mark.parametrize("body, code, loc", [
    ({"state": "x"}, 422, ["body", "questions"]),
    ({"questions": QUESTIONS}, 422, ["body", "state"]),
    ({"state": "x", "questions": {"q": {"type": "choice", "instructions": "Which?"}}}, 422, ["body", "questions", "q"]),
    ({"state": "x", "questions": {"q": {"type": "noul"}}}, 422, ["body", "questions", "q"]),
    ({"state": "x", "questions": {"q": {"type": "box", "instructions": "the cat"}}}, 422, ["body", "questions", "q"]),
    ({"state": "x", "questions": QUESTIONS, "asets": {}}, 400, None),
    ({"state": "x", "questions": QUESTIONS, "assets": {"a": {"type": "image"}}}, 400, None),
    (b"{", 400, None),
])
def test_refusals(server, body, code, loc):
    got, out = _call(server[1], body)
    assert got == code
    if loc:
        assert out["detail"][0]["loc"] == loc and out["detail"][0]["msg"]
    else:
        assert isinstance(out["detail"], str)


def test_compressed_requests(server, monkeypatch):
    _, url = server
    raw = json.dumps({"state": "x" * 5000, "questions": QUESTIONS}).encode()
    assert _call(url, gzip.compress(raw), "gzip")[0] == 200
    assert _call(url, raw, "gzip")[0] == 400
    assert _call(url, raw, "br")[0] == 415
    monkeypatch.setattr(serve, "MAX_BODY", 4000)            # small when sent, too large when unpacked
    assert _call(url, gzip.compress(raw), "gzip")[0] == 413


def test_zstd(server):
    zstd = pytest.importorskip("compression.zstd" if sys.version_info >= (3, 14) else "backports.zstd")
    raw = json.dumps({"state": "x" * 5000, "questions": QUESTIONS}).encode()
    assert _call(server[1], zstd.compress(raw), "zstd")[0] == 200
    assert _call(server[1], raw, "zstd")[0] == 400


def test_zstd_missing_says_what_to_do(server, monkeypatch):
    for name in ("compression.zstd", "backports.zstd"):
        monkeypatch.setitem(sys.modules, name, None)
    code, out = _call(server[1], b"(\xb5/\xfd", "zstd")
    assert code == 415 and "judith[serve]" in out["detail"]
