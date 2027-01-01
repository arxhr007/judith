"""API checks for the judith package. Needs a model folder: JUDITH_MODEL=models/judith-v2 python -m pytest tests/test_api.py
(or run this file directly). Checks the output layout for each question type, batch vs single agreement, error
messages, and a few answers a working model must get right."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judith  # noqa: E402

MODEL = os.environ.get("JUDITH_MODEL", "models/judith-v2")
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="no model folder")
Q = {"spam": {"type": "noul", "instructions": "Is this email spam?"},
     "topic": {"type": "choice", "instructions": "What is the email about?",
               "criteria": {"prize or offer": "", "work meeting": "", "family": ""}},
     "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["not urgent", "somewhat", "very"]}}


@pytest.fixture(scope="module")
def model():
    return judith.load(MODEL)


def test_layout(model):
    out = model.predict({"email": "Congratulations! You won a free iPhone. Click here to claim now."}, Q)
    a = out["answers"]
    assert set(a) == set(Q) and out["model"] == "judith"
    assert 0 <= a["spam"]["noul"] <= 1 and isinstance(a["spam"]["answer"], bool)
    assert a["topic"]["choice"] in Q["topic"]["criteria"]
    assert abs(sum(a["topic"]["probabilities"].values()) - 1) < 1e-3
    assert 0 <= a["urgency"]["score"] <= 2 and a["urgency"]["level"] in (0, 1, 2)
    assert out["usage"]["truncated"] is False


def test_obvious_answers(model):
    spam = model.predict({"email": "WIN $1,000,000 NOW!!! Click this link to claim your prize, limited time"}, Q)
    work = model.predict({"email": "Hi team, the project review moved to 3pm Thursday in room 4. Bring the Q3 slides."}, Q)
    assert spam["answers"]["spam"]["answer"] is True
    assert work["answers"]["spam"]["answer"] is False
    assert spam["answers"]["topic"]["choice"] == "prize or offer"
    assert work["answers"]["topic"]["choice"] == "work meeting"


def test_batch_matches_single(model):
    states = ["The server is down and customers cannot pay.", {"note": "Lunch next week?"}]
    batch = model.predict_batch(states, Q, batch_size=2)
    for st, b in zip(states, batch):
        s = model.predict(st, Q)
        for k in Q:
            assert s["answers"][k]["confidence"] == pytest.approx(b["answers"][k]["confidence"], abs=0.02)


def test_errors(model):
    with pytest.raises(ValueError):
        model.predict("x", {"q": {"type": "choice", "instructions": "?"}})
    with pytest.raises(ValueError):
        model.predict("x", {"q": {"type": "rank", "instructions": "?"}})
    assert model.predict("x", {})["answers"] == {}


def test_truncation_reported(model, monkeypatch):
    monkeypatch.setattr(model, "max_len", 2048)      # shorter than the text, whatever the model's own window
    out = model.predict("word " * 5000, {"q": Q["spam"]})
    assert out["usage"]["truncated"] is True and out["usage"]["state_tokens_dropped"] > 0


def test_min_confidence_marks_abstain(model):
    out = model.predict("Lunch next week?", Q, min_confidence=0.999)
    assert all("abstain" in a for a in out["answers"].values())
    assert any(a["abstain"] for a in out["answers"].values())
    assert "abstain" not in model.predict("Lunch next week?", Q)["answers"]["spam"]


def test_predict_long_finds_a_passage_past_the_window(model, monkeypatch):
    monkeypatch.setattr(model, "max_len", 2048)      # shorter than the text, whatever the model's own window
    filler = " ".join(["The quarterly logistics report lists shipping volumes and warehouse capacity."] * 400)
    needle = " URGENT: your account is suspended. Verify your password at http://secure-login.example now. "
    q = {"phish": {"type": "noul", "instructions": "Does this text contain a phishing or scam attempt?"}}
    doc = filler + needle + filler[:2000]
    cut = model.predict(doc, q)
    assert cut["usage"]["truncated"] is True
    long = model.predict_long(doc, q)
    a = long["answers"]["phish"]
    assert a["window"]["count"] == long["usage"]["windows"] > 1
    if a["answer"] is not True and "judith-ml-v2" in MODEL:
        pytest.xfail("known weakness of judith-ml-v2: one phishing sentence among much other text is missed")
    assert a["answer"] is True
    assert model.predict_long(filler, q)["answers"]["phish"]["answer"] is False


def test_server_roundtrip(model):
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from judith.serve import make_handler
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, "test"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(url + "/health"))["status"] == "ok"
        body = json.dumps({"state": "Win a free phone, click now!", "questions": {"spam": Q["spam"]}}).encode()
        out = json.load(urllib.request.urlopen(urllib.request.Request(url + "/predict", data=body)))
        assert out["answers"]["spam"]["answer"] is True
        bad = urllib.request.Request(url + "/predict", data=b'{"state": "x"}')
        try:
            urllib.request.urlopen(bad)
            raise AssertionError("expected HTTP 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_decisions_and_escalation(model):
    th = {"accept": 0.99, "escalate": 0.98}  # everything below 0.98 escalates
    calls = []

    def bigger_model(state, qid, question, answer):
        calls.append(qid)
        return {"type": answer["type"], "confidence": 1.0, "answer": True} if answer["type"] == "noul" else None

    out = model.predict("Win a free phone now, click here!", Q, thresholds=th, escalate=bigger_model)
    for qid, a in out["answers"].items():
        if qid in calls and a.get("escalated"):
            assert a["judith_answer"]["decision"] == "escalate" and a["answer"] is True
        else:
            assert a["decision"] in ("accept", "verify", "escalate")
    plain = model.predict("Win a free phone now, click here!", Q)
    assert all("decision" not in a for a in plain["answers"].values())


def test_fit_thresholds_on_examples(model):
    ex = [("Win a free phone, click here", {"spam": Q["spam"]}, {"spam": True}),
          ("Meeting moved to 3 pm, see you there", {"spam": Q["spam"]}, {"spam": False})] * 15
    th = model.fit_thresholds(ex)
    assert set(th) == {"noul"} and th["noul"]["n"] == 30
    assert "decision" in model.predict("hello", {"spam": Q["spam"]}, thresholds=th)["answers"]["spam"]


@pytest.mark.parametrize("fast", [False, True])
def test_questions_of_equal_length_keep_their_own_answers(model, fast):
    """Several yes/no questions in one call answer as they do alone (they were mixed up before question blocks were
    walled off from each other)."""
    state = {"text": "The striker scored twice and the home team won the football cup final on Saturday."}
    topics = ["football", "cooking", "medicine", "banking", "gardening"]
    qs = {t: {"type": "noul", "instructions": f"Is `text` about {t}?"} for t in topics}
    together = model.predict_batch([state], qs, fast=fast)[0]["answers"]
    assert [t for t in topics if together[t]["answer"]] == ["football"]
    for t in topics:
        alone = model.predict_batch([state], {t: qs[t]}, fast=fast)[0]["answers"][t]["noul"]
        assert together[t]["noul"] == pytest.approx(alone, abs=0.15)
