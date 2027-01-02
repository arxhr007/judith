"""Send each state to the English or the multilingual Judith model.

    from judith import Router
    r = Router("models/judith-v2", "models/judith-ml-v2")
    r.predict({"message": "Wo bleibt mein Paket? Es sollte gestern kommen."}, questions)     # -> multilingual
    r.predict({"message": "Where is my parcel? It was due yesterday."}, questions)           # -> english

Detection reads only the state's text values (JSON keys such as "email" are usually English whatever the
language of the content). Text mostly in a non-Latin script goes to the multilingual model. For Latin script a small
linear model on character n-grams decides (router.npy, 32 kB, trained on English and 14 other languages). Text without
letters goes to the English model, and so do a few letters that could be either ("open", "status").
"""
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Union

import numpy as np

SIZE = 1 << 15
_WEIGHTS = None
_NOISE = re.compile(r"https?://\S+|www\.\S+|[@#&]\w+|\S+@\S+")
_GAP = re.compile(r"[^\w'’]+|[\d_]+")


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


def latin_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c < "\u0250" or "LATIN" in unicodedata.name(c, "") for c in letters) / max(1, len(letters))


def grams(text: str) -> np.ndarray:
    """Buckets of the character n-grams (1 to 4, with word limits) of a text."""
    t = f" {_GAP.sub(' ', _NOISE.sub(' ', text)).replace('’', chr(39)).lower().strip()} "
    c = np.frombuffer(t.encode("utf-32-le"), np.uint32)
    if len(c) < 3:
        return np.zeros(0, np.int64)
    out, h = [], c * np.uint32(2654435761)
    for n in range(4):
        if n:
            if len(h) < 2:
                break
            h = (h[:-1] ^ np.uint32(n * 97)) * np.uint32(16777619) + c[n:] * np.uint32(2654435761)
        out.append(h >> np.uint32(17))
    return np.concatenate(out).astype(np.int64)


def _p_english(text: str) -> float:
    global _WEIGHTS
    if _WEIGHTS is None:
        raw = np.load(os.path.join(os.path.dirname(__file__), "router.npy"))
        scale, bias = np.frombuffer(raw[:8].tobytes(), np.float32)
        _WEIGHTS = raw[8:], float(scale), float(bias)
    w, scale, bias = _WEIGHTS
    g = grams(text)
    z = float(w[g].sum(dtype=np.int64)) * scale / max(1, len(g)) ** 0.5 + bias if len(g) else 9.0
    return float(1 / (1 + np.exp(-np.clip(z, -30, 30))))


def detect(state: Union[str, dict, list]) -> Dict[str, Any]:
    """Guess whether a state is English: {"english": bool, "reason": str, "p_english": float}."""
    text = " ".join(_texts(state))[:20_000]
    letters = sum(c.isalpha() for c in text)
    if not letters:
        return {"english": True, "reason": "no letters", "p_english": 1.0}
    share = latin_share(text)
    if share < 0.7:
        return {"english": False, "reason": "script", "p_english": 0.0}
    p = _p_english(text)
    return {"english": p >= (0.5 if letters >= 30 else 0.3), "reason": "letters", "p_english": round(p, 4)}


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
            from . import load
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

    def fit(self, examples, model: str = None, **kw) -> list:
        """Like Judith.fit: each model learns from the examples it would answer. Returns a list for heads=."""
        parts = {}
        for e in examples:
            parts.setdefault(self._pick(e[0], model), []).append(e)
        return [self.model(name).fit(part, **kw) for name, part in parts.items()]

    def _own(self, name, kw):
        """heads= may be one or several: each model uses the one fitted on it, or answers alone."""
        heads = kw.get("heads")
        if heads is None:
            return kw
        mine = self.model(name)._name()
        heads = heads if isinstance(heads, (list, tuple)) else [heads]
        return dict(kw, heads=next((h for h in heads if h.model == mine), None))

    def predict(self, state, questions, model: str = None, **kw) -> Dict[str, Any]:
        """Like Judith.predict; model="english" or "multilingual" skips detection."""
        name = self._pick(state, model)
        out = self.model(name).predict(state, questions, **self._own(name, kw))
        out["routed_to"] = name
        return out

    def predict_long(self, state, questions, model: str = None, **kw) -> Dict[str, Any]:
        name = self._pick(state, model)
        out = self.model(name).predict_long(state, questions, **self._own(name, kw))
        out["routed_to"] = name
        return out

    def predict_batch(self, states, questions, model: str = None, **kw) -> List[Dict[str, Any]]:
        """Like Judith.predict_batch: each model gets its share of the states in one call; order is kept."""
        names = [self._pick(s, model) for s in states]
        out = [None] * len(states)
        for name in ("english", "multilingual"):
            idx = [i for i, n in enumerate(names) if n == name]
            if idx:
                part = [states[i] for i in idx]
                for i, r in zip(idx, self.model(name).predict_batch(part, questions, **self._own(name, kw))):
                    r["routed_to"] = name
                    out[i] = r
        return out

    def predict_audio(self, audio, questions, language: str = None, sampling_rate: int = None, listener=None, **kw) -> Dict[str, Any]:
        """Write down a recording (path, bytes or waveform), then predict_long on its words; adds "transcript". Raises
        audio.NoSpeech (a ValueError) if nothing is said. See judith/audio.py; needs judith[audio]."""
        from .audio import predict_audio
        return predict_audio(self, audio, questions, language, sampling_rate, listener, **kw)

    def predict_image(self, image, questions, look: bool = True, viewer=None, **kw) -> Dict[str, Any]:
        """Answer questions about a picture (path, bytes, PIL image or RGB array) from its text and, unless look=False, from what a
        small picture model sees in it; adds "picture". See judith/images.py; needs judith[images]."""
        from .images import predict_image
        return predict_image(self, image, questions, look, viewer, **kw)

    def predict_video(self, path, questions, look: bool = True, frames: int = 4, language: str = None, viewer=None, listener=None,
                      **kw) -> Dict[str, Any]:
        """Like predict_image for a video file: `frames` still pictures, their text and the speech; adds "video". Needs
        judith[images,audio] and ffmpeg."""
        from .images import predict_video
        return predict_video(self, path, questions, look, frames, language, viewer, listener, **kw)

    system_one = predict
