"""API checks for the judith package. Needs a model folder: JUDITH_MODEL=models/judith-v1 python -m pytest tests/test_api.py
(or run this file directly). Checks the output layout for each question type, batch vs single agreement, error
messages, and a few answers a working model must get right."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judith  # noqa: E402

MODEL = os.environ.get("JUDITH_MODEL", "models/judith-v1")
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


def test_truncation_reported(model):
    out = model.predict("word " * 5000, {"q": Q["spam"]})
    assert out["usage"]["truncated"] is True and out["usage"]["state_tokens_dropped"] > 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
