"""Send each state to the English or the multilingual Judith model.

    from judith import Router
    r = Router("models/judith-v1", "models/judith-ml-v1")
    r.predict({"message": "Mein Konto wurde zweimal belastet"}, questions)   # -> multilingual
    r.predict({"message": "I was charged twice"}, questions)                 # -> english

Detection reads only the state's text values (JSON keys such as "email" are usually English whatever the
language of the content). Text mostly in a non-Latin script goes to the multilingual model. Latin-script text goes
there when it has clearly more function words of another language than of English, or many letters with
diacritics. Anything undecided (short, numeric, code) goes to the English model.
"""
import json
import re
import unicodedata
from typing import Any, Dict, List, Union

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

# Common function words per language; any word that is also in the English list is dropped from the others.
_STOP = {
    "en": "the and of is are were been being this that these those with from have has had would could should "
          "they their them you your what which who when where why how there here about into than then because "
          "please thanks thank just not it its our we he she his any some very also only after before over "
          "been does did doesn't don't i'm it's can't won't my a i in is to on an at as it be do so of or no me us "
          "am was will for but if all can get one out up".split(),
    "de": "der die das und ist nicht ich sie es ein eine einen dem den des mit auf für sich auch wie wir ihr "
          "aber oder wenn noch nur schon bei nach vom zum zur ist sind war hat haben wird werden kein keine mein "
          "dass bitte danke".split(),
    "fr": "le la les et est une des du un dans pour pas que qui sur avec il elle nous vous ils sont mais ou "
          "très aussi mon ma mes ce cette au aux être avoir fait plus merci je ne".split(),
    "es": "el la los las y es una del que en por para con no se su sus muy pero como más está son mi lo al "
          "también gracias estoy tengo esta este yo".split(),
    "it": "il lo la gli le e è di che un una per non con del della sono ma anche come più mi ho questo questa "
          "molto grazie nel alla io".split(),
    "pt": "o os as e é um uma do da dos das que em no na não com para por mais muito mas como meu minha está "
          "são eu obrigado obrigada você isso".split(),
    "nl": "de het een en van ik je niet dat die op te zijn met voor maar ook als er wat bij nog geen dit deze "
          "heb hebben wordt mijn".split(),
    "tr": "ve bir bu da de için ile çok ama ben sen ne gibi daha olan var yok değil mi mı en şey ki".split(),
    "id": "dan yang di ini itu dengan untuk tidak dari ke ada saya akan juga atau sudah bisa karena pada "
          "kami mereka sangat aku kamu tak nak dah lah sih banget gak nggak dgn yg utk".split(),
    "pl": "i w nie na z że się jest to jak ale do od po tak czy jestem był była przez dla mnie bardzo".split(),
    "vi": "và của là có không được cho một những các này với trong người tôi đã rất".split(),
    "sv": "och att det är som en på inte jag med för har till av den om var men så de".split(),
    "ro": "și în de la nu este cu pe un o că se care mai sunt pentru foarte".split(),
    "cs": "a je se na v že to s z do jsem jako ale by jsou pro které".split(),
    "hu": "a az és hogy nem egy is van meg de ez csak már nagyon".split(),
    "fi": "ja on ei se että oli ole mutta kun niin myös hän minä tämä".split(),
    "sw": "na ya wa kwa ni la za katika hii kuwa au lakini sana yake".split(),
    "tl": "ang ng sa na at mga ay hindi ko ako siya ito".split(),
}
_STOP = {lang: frozenset(w for w in words if lang == "en" or w not in _STOP["en"]) for lang, words in _STOP.items()}
_OTHER = [lang for lang in _STOP if lang != "en"]


def _texts(state: Any) -> List[str]:
    if isinstance(state, str):
        try:
            state = json.loads(state)
        except (ValueError, TypeError):
            return [state]
        if isinstance(state, str):
            return [state]
    if isinstance(state, dict):
        return [t for v in state.values() for t in _texts(v)]
    if isinstance(state, (list, tuple)):
        return [t for v in state for t in _texts(v)]
    return [state] if isinstance(state, str) else []


def detect(state: Union[str, dict, list]) -> Dict[str, Any]:
    """Guess whether a state is English. Returns {"english": bool, "reason": str, ...counts}."""
    text = " ".join(_texts(state))
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return {"english": True, "reason": "no letters"}
    latin = sum(1 for c in letters if "LATIN" in unicodedata.name(c, ""))
    non_latin = 1 - latin / len(letters)
    if non_latin > 0.3:
        return {"english": False, "reason": "non-Latin script", "non_latin": round(non_latin, 3)}
    marked = sum(1 for c in letters if c not in "ıİ" and unicodedata.decomposition(c) and ord(c) > 127)
    marked += sum(1 for c in letters if c in "ßıİłŁđĐøØæÆœŒ")
    diacritics = marked / max(1, latin)
    words = [w.lower() for w in _WORD.findall(text)]
    en = sum(w in _STOP["en"] for w in words)
    other = {lang: sum(w in _STOP[lang] for w in words) for lang in _OTHER}
    best = max(other, key=other.get)
    info = {"non_latin": round(non_latin, 3), "diacritics": round(diacritics, 3), "english_words": en,
            "other_words": other[best], "other_language": best}
    if other[best] >= 2 and other[best] > 1.5 * en:
        return {"english": False, "reason": "function words", **info}
    if diacritics > 0.03 and en <= other[best] + 1:
        return {"english": False, "reason": "diacritics", **info}
    return {"english": True, "reason": "default" if en == 0 else "function words", **info}


class Router:
    """Holds an English and a multilingual Judith model and sends each state to one of them.

    english / multilingual: a loaded model, or a path or Hugging Face id (loaded on first use). The answers carry
    "routed_to" so the caller can see which model answered."""

    def __init__(self, english, multilingual, device: str = None, **load_kwargs):
        self._models = {"english": english, "multilingual": multilingual}
        self._load_kwargs = dict(load_kwargs, device=device)

    def model(self, name: str):
        m = self._models[name]
        if isinstance(m, str):
            from .core import load
            m = self._models[name] = load(m, **self._load_kwargs)
        return m

    @staticmethod
    def route(state) -> str:
        return "english" if detect(state)["english"] else "multilingual"

    def _pick(self, state, model):
        name = model or self.route(state)
        if name not in self._models:
            raise ValueError(f"model must be 'english' or 'multilingual', not {name!r}")
        return name

    def predict(self, state, questions, model: str = None, **kw) -> Dict[str, Any]:
        """Like Judith.predict; model="english" or "multilingual" skips detection."""
        name = self._pick(state, model)
        out = self.model(name).predict(state, questions, **kw)
        out["routed_to"] = name
        return out

    def predict_long(self, state, questions, model: str = None, **kw) -> Dict[str, Any]:
        name = self._pick(state, model)
        out = self.model(name).predict_long(state, questions, **kw)
        out["routed_to"] = name
        return out

    def predict_batch(self, states, questions, model: str = None, **kw) -> List[Dict[str, Any]]:
        """Like Judith.predict_batch: each model gets its share of the states in one call; order is kept."""
        names = [self._pick(s, model) for s in states]
        out = [None] * len(states)
        for name in ("english", "multilingual"):
            idx = [i for i, n in enumerate(names) if n == name]
            if idx:
                for i, r in zip(idx, self.model(name).predict_batch([states[i] for i in idx], questions, **kw)):
                    r["routed_to"] = name
                    out[i] = r
        return out

    system_one = predict
