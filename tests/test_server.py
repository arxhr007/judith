"""HTTP server tests with stub models (no weights; run in CI)."""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judith.router import Router  # noqa: E402
from judith.serve import make_handler  # noqa: E402


class _Stub:
    def __init__(self, name="stub"):
        self.name, self.seen = name, []

    def predict(self, state, questions, **kw):
        self.seen.append(kw)
        return {"model": self.name, "answers": {q: {"type": "noul", "confidence": 0.9} for q in questions}}

    def predict_batch(self, states, questions, **kw):
        return [self.predict(s, questions, **kw) for s in states]

    def predict_long(self, state, questions, **kw):
        return self.predict(state, questions, **kw)


def _serve(model, key=None):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, "stub", key))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _call(url, path, body=None, key=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


Q = {"q": {"type": "noul", "instructions": "Is this spam?"}}


@pytest.fixture
def plain():
    stub = _Stub()
    srv, url = _serve(stub)
    yield stub, url
    srv.shutdown()


def test_health_and_predict_pass_options(plain):
    stub, url = plain
    assert _call(url, "/health") == (200, {"status": "ok", "model": "stub"})
    code, out = _call(url, "/predict", {"state": "hi", "questions": Q, "fast": True, "thresholds": "default"})
    assert code == 200 and out["answers"]["q"]["confidence"] == 0.9
    assert stub.seen[-1] == {"fast": True, "separate": False, "min_confidence": None, "thresholds": "default"}


def test_bad_requests(plain):
    _, url = plain
    assert _call(url, "/predict", {"state": "hi"})[0] == 400
    assert _call(url, "/predict_batch", {"states": "hi", "questions": Q})[0] == 400
    assert _call(url, "/predict", {"state": "hi", "questions": Q, "model": "english"})[0] == 400
    assert _call(url, "/route", {"state": "hi"})[0] == 404
    assert _call(url, "/nope", {"state": "hi", "questions": Q})[0] == 404


def test_api_key_required_when_set():
    srv, url = _serve(_Stub(), key="s3cret")
    try:
        assert _call(url, "/health")[0] == 200
        assert _call(url, "/predict", {"state": "hi", "questions": Q})[0] == 401
        assert _call(url, "/predict", {"state": "hi", "questions": Q}, key="wrong")[0] == 401
        assert _call(url, "/predict", {"state": "hi", "questions": Q}, key="s3cret")[0] == 200
    finally:
        srv.shutdown()


def test_router_mode_routes_and_reports():
    en, ml = _Stub("en"), _Stub("ml")
    srv, url = _serve(Router(en, ml))
    try:
        code, out = _call(url, "/route", {"state": {"message": "Mein Konto wurde zweimal belastet, bitte helfen Sie"}})
        assert code == 200 and out["model"] == "multilingual"
        code, out = _call(url, "/predict", {"state": "I was charged twice, please help", "questions": Q})
        assert code == 200 and out["routed_to"] == "english" and out["model"] == "en"
        code, out = _call(url, "/predict", {"state": "I was charged twice", "questions": Q, "model": "multilingual"})
        assert out["routed_to"] == "multilingual"
        code, out = _call(url, "/predict_batch", {"states": ["Where is my parcel?", "¿Dónde está mi pedido? No ha llegado"],
                                                   "questions": Q})
        assert [o["routed_to"] for o in out] == ["english", "multilingual"]
    finally:
        srv.shutdown()
