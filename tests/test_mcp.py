"""The MCP server with a stub model (no weights; run in CI)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from judith.mcp import VERSIONS, Server  # noqa: E402

Q = {"q": {"type": "noul", "instructions": "Is this spam?"}}


class Model:
    def predict_long(self, text, questions):
        made = {"noul": {"type": "noul", "answer": True, "noul": 0.91234, "confidence": 0.91234},
                "choice": {"type": "choice", "choice": "a", "confidence": 0.7, "probabilities": {"a": 0.7, "b": 0.25, "c": 0.05}},
                "score": {"type": "score", "level": 1, "confidence": 0.6, "legend": {"0": "low", "1": "high"},
                          "probabilities": {"0": 0.4, "1": 0.6}}}
        return {"answers": {n: made[q["type"]] for n, q in questions.items()}}

    def predict_batch(self, texts, questions):
        return [self.predict_long(t, questions) for t in texts]

    def predict_image(self, path, questions, look):
        return dict(self.predict_long(path, questions), picture={"text": "words", "seen": {"q": "a cat"} if look else {}})

    def predict_audio(self, path, questions):
        return dict(self.predict_long(path, questions), transcript={"text": "words"})


def ask(server, method, params=None, id=1):
    return server.handle({"jsonrpc": "2.0", "id": id, "method": method, "params": params})


def call(server, name, **args):
    r = ask(server, "tools/call", {"name": name, "arguments": args})["result"]
    return r.get("isError", False), r["content"][0]["text"], r.get("structuredContent")


def test_handshake():
    s = Server(Model)
    for v in VERSIONS:
        assert ask(s, "initialize", {"protocolVersion": v})["result"]["protocolVersion"] == v
    assert ask(s, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == VERSIONS[0]
    assert ask(s, "ping")["result"] == {}
    assert ask(s, "nothing")["error"]["code"] == -32601
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert s.handle([1])["error"]["code"] == -32600
    assert [t["name"] for t in ask(s, "tools/list")["result"]["tools"]] == ["decide", "decide_many"]
    assert "decide_recording" in [t["name"] for t in Server(Model, ["audio"]).tools]


def test_answers():
    s = Server(Model)
    qs = dict(Q, c={"type": "choice", "instructions": "?", "criteria": {}}, l={"type": "score", "instructions": "?", "criteria": []})
    bad, text, out = call(s, "decide", text="hi", questions=qs)
    assert not bad and json.loads(text) == out == {
        "q": {"answer": True, "confidence": 0.912}, "c": {"answer": "a", "confidence": 0.7, "others": {"b": 0.25}},
        "l": {"answer": 1, "confidence": 0.6, "meaning": "high", "others": {"0": 0.4}}}
    assert len(call(s, "decide_many", texts=["a", "b"], questions=Q)[2]["results"]) == 2
    assert set(call(s, "decide", text="hi", questions=Q, ready_made="guard")[2]) == {"q", "request"}
    assert call(Server(Model, ["audio"]), "decide_recording", path="a.mp3", questions=Q)[2]["transcript"] == "words"
    s = Server(Model, ["images"])
    assert call(s, "decide_picture", path="a.png", questions=Q)[2]["seen"] == {"q": "a cat"}
    assert call(s, "decide_picture", path="a.png", questions=Q, look=False)[2]["seen"] == {}


@pytest.mark.parametrize("name, args", [
    ("decide", {}), ("decide", {"text": "hi"}), ("decide", {"text": "", "questions": Q}), ("decide", {"text": 5, "questions": Q}),
    ("decide", {"text": "hi", "ready_made": "nope"}), ("decide", {"text": "hi", "questions": "spam?"}),
    ("decide_many", {"texts": ["a", 1], "questions": Q}),
    ("decide_many", {"texts": ["a"] * 201, "questions": Q}),
    ("decide_recording", {"path": "a.mp3", "questions": Q}), ("nope", {})])
def test_mistakes_are_told(name, args):
    assert call(Server(Model), name, **args)[0]


def test_model_that_does_not_load():
    def broken():
        raise OSError("no such model")
    bad, text, _ = call(Server(broken), "decide", text="hi", questions=Q)
    assert bad and "no such model" in text


def test_standard_output_holds_only_replies():
    lines = ['{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}', "", "not json",
             '{"jsonrpc": "2.0", "id": 2, "method": "ping"}']
    run = subprocess.run([sys.executable, "-m", "judith.mcp", "no/such/folder", "--backend", "onnx"], cwd=ROOT, timeout=60,
                         input="\n".join(lines).encode(), capture_output=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    replies = [json.loads(x) for x in run.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, None, 2] and run.returncode == 0


def test_a_slow_model_does_not_silence_the_server():
    import threading
    loaded = threading.Event()

    def get_model():
        loaded.wait(20)
        return Model()
    s = Server(get_model, patience=0.05)
    bad, text, _ = call(s, "decide", text="hi", questions=Q)
    assert bad and "ask again in a minute" in text
    loaded.set()
    s._thread.join(5)
    assert not call(s, "decide", text="hi", questions=Q)[0]
