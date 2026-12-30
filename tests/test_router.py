"""Router tests with stub models (no weights; run in CI)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judith.router import Router, detect  # noqa: E402


@pytest.mark.parametrize("state", [
    {"message": "I was charged twice for my order, please refund one of them"},
    {"email": "Win a free phone, click here"},
    "The meeting is moved to Friday at 3 pm.",
    {"id": 42, "status": "open"},
    "",
    "Reset my password",
    "Flight to São Paulo with Müller and García on Tuesday",
    "for i in range(10): print(i)",
])
def test_english_and_undecided_go_to_english(state):
    assert detect(state)["english"]


@pytest.mark.parametrize("state", [
    {"message": "Mein Konto wurde zweimal belastet, bitte erstatten Sie mir das Geld"},
    {"message": "Je ne peux pas me connecter à mon compte depuis hier"},
    {"review": "El producto llegó roto y nadie responde mis correos"},
    {"review": "Ürün çok kötü, hiç memnun kalmadım ve iade etmek istiyorum"},
    {"text": "这个产品质量很好，我很满意"},
    {"text": "Это сообщение о проблеме с оплатой"},
    {"text": "配達がとても遅くて残念でした"},
    {"utterance": "Was ist die Zeitzone in Las Vegas?"},
    {"utterance": "Berapa umur anak saya?"},
    {"utterance": "Chi può accedere al mio conto?"},
    {"utterance": "Schakel naar fluistermodus"},
    {"utterance": "Necesito encontrar mi teléfono"},
])
def test_other_languages_go_to_multilingual(state):
    assert not detect(state)["english"]


def test_json_keys_do_not_count_as_english():
    assert not detect({"customer_message": "Bonjour, je voudrais annuler ma commande s'il vous plaît"})["english"]


class _Stub:
    def __init__(self, name):
        self.name, self.calls = name, []

    def predict(self, state, questions, **kw):
        self.calls.append(state)
        return {"model": self.name, "answers": {}}

    def predict_batch(self, states, questions, **kw):
        self.calls.extend(states)
        return [{"model": self.name, "answers": {}, "state": s} for s in states]


def test_router_routes_and_keeps_batch_order():
    en, ml = _Stub("en"), _Stub("ml")
    r = Router(en, ml)
    states = ["I was charged twice, please help", "Mein Konto wurde zweimal belastet und ich bin sauer",
              "Where is my parcel?", "Mi pedido no ha llegado todavía y estoy esperando"]
    out = r.predict_batch(states, {})
    assert [o["state"] for o in out] == states
    assert [o["routed_to"] for o in out] == ["english", "multilingual", "english", "multilingual"]
    assert len(en.calls) == 2 and len(ml.calls) == 2


def test_router_explicit_model_and_bad_name():
    en, ml = _Stub("en"), _Stub("ml")
    r = Router(en, ml)
    assert r.predict("I was charged twice", {}, model="multilingual")["routed_to"] == "multilingual"
    with pytest.raises(ValueError):
        r.predict("hello", {}, model="typed")
