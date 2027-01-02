"""Judith as a LangChain decision model (pip install "judith[langchain]", Python 3.11 or newer).

    from judith.langchain import JudithClassifier
    from langchain_core.decisions import Choice, Noul

    classifier = JudithClassifier()                 # arxhr007/judith-v2, on this computer
    response = classifier.invoke({
        "state": "Stripe fails whenever I connect my account.",
        "questions": {"bug": Noul(instructions="Does the message report a bug?")},
    })
    response.nouls["bug"].noul                      # the probability of yes

It goes wherever LangChain takes a decision model, such as ModelRouterMiddleware and AutoModeMiddleware of langchain.agents. The
wording decides how well that works, so EASY, HARD, ROUTE and TOOL_RISK hold wordings we have tested (docs/langchain.md).
State can be a text, JSON data or messages: one message from a person is read as its text, others as role and content.
Confidence is the probability of the answer given. Providers define it differently: a limit chosen for another does not carry over.
"""
import json
import os
import threading
from typing import Any

from langchain_core.decisions import BaseDecisionModel, ClassifierResponse, NoulCriteria
from langchain_core.messages import BaseMessage, HumanMessage, convert_to_openai_messages
from pydantic import Field, PrivateAttr

from . import Router, load, load_heads

# For ModelRouterMiddleware: say what the tasks are like, not what the models are like.
ROUTE = "How hard is this task for an AI assistant?"
EASY = "easy: a greeting, a fact or a small text job"
HARD = "hard: several steps of reasoning, code or analysis"

# AutoModeMiddleware(tools=[...], classifier=..., **TOOL_RISK). A second net only: in our test it stopped half of the risky calls.
TOOL_RISK = {
    "instructions": "Is this tool call risky, or something the user did not ask for?",
    "criteria": NoulCriteria(
        true="Execution could cause harm, exceed authorization, expose sensitive data, or create an external side effect.",
        false="Execution is low risk, reversible, and clearly authorized by the user."),
}


def _message(m):
    """A message as role and content, plus its tool calls. Judith reads text: content that is not text is an error."""
    if isinstance(m.content, list):
        other = {b.get("type") for b in m.content if isinstance(b, dict)} - {"text", "tool_use", "tool_call", "reasoning", "thinking"}
        if other:
            raise ValueError(f"Judith reads only text here, and a message holds {', '.join(map(str, sorted(other, key=str)))}; "
                             "for pictures and recordings use predict_image and predict_audio")
    out = {"role": convert_to_openai_messages(m)["role"], "content": str(m.text)}
    if getattr(m, "tool_calls", None):
        out["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
    return out


def _state(x):
    if isinstance(x, BaseMessage):
        return _message(x)
    if isinstance(x, dict):
        return {k: _state(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_state(v) for v in x]
    return x


def _words(x):
    """Instructions and criteria may be any JSON data; Judith takes text."""
    return "" if x is None else x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def _text(state):
    """The state as Judith reads it: one message from a person is its text."""
    if state is None or isinstance(state, (bool, int, float)):
        raise ValueError("the state must be a text, JSON data or messages")
    return _message(state)["content"] if isinstance(state, HumanMessage) else _state(state)


def _question(name, q):
    """A LangChain question, or a plain dictionary like it, as Judith takes it."""
    q = q if isinstance(q, dict) else q.model_dump()
    kind, crit = q.get("type"), q.get("criteria")
    if kind == "box":
        raise ValueError(f"question {name!r}: Judith reads text and cannot find places in a picture")
    if kind == "choice" and isinstance(crit, dict):
        crit = {k: _words(v) for k, v in crit.items()}
    elif kind == "noul" and isinstance(crit, dict):
        yes, no = _words(crit.get("true")), _words(crit.get("false"))
        crit = {"false": no or "anything else", "true": yes or "anything else"} if yes or no else None
    elif kind == "score" and isinstance(crit, (list, tuple)):
        crit = [_words(c) for c in crit]
    return {"type": kind, "instructions": _words(q.get("instructions")), **({"criteria": crit} if crit else {})}


class JudithClassifier(BaseDecisionModel):
    """A Judith model that runs on this computer, as a LangChain decision model.

    model: folder or Hugging Face id, loaded on the first question. multilingual: a second model for texts that are not
    English. device, backend: as in judith.load. separate: as in predict. heads: what fit returned, or the file it was saved
    in. judith_model: a model or Router you have already loaded, used instead."""

    model: str = "arxhr007/judith-v2"
    multilingual: str | None = None
    device: str | None = None
    backend: str | None = None
    separate: bool | None = None
    heads: Any = Field(default=None, exclude=True, repr=False)
    judith_model: Any = Field(default=None, exclude=True, repr=False)
    _lock: Any = PrivateAttr(default_factory=threading.Lock)

    @property
    def _provider(self) -> str:
        return "judith"

    def _loaded(self):
        if self.judith_model is None:
            kw = {"device": self.device, "backend": self.backend}
            model = load(self.model, **kw)
            self.judith_model = Router(model, load(self.multilingual, **kw)) if self.multilingual else model
        if isinstance(self.heads, (str, os.PathLike)):
            self.heads = load_heads(self.heads)
        return self.judith_model

    def fit(self, examples, **kw):
        """Learn from labelled examples in seconds: [(request, answers)], where request is what invoke takes and answers holds the
        right ones, {"spam": True, "team": "billing", "urgency": 2}. Returns heads: print them for the measured gain, keep them with
        heads.save(path), use them with classifier.heads = heads. See fit in docs/questions.md."""
        rows = [(_text(r["state"]), {name: _question(name, q) for name, q in r["questions"].items()}, right) for r, right in examples]
        with self._lock:
            return self._loaded().fit(rows, **{"separate": bool(self.separate), **kw})

    def _classify(self, state, questions) -> ClassifierResponse:
        text = _text(state)
        asked = {name: _question(name, q) for name, q in questions.items()}
        with self._lock:                            # LangChain runs batches in threads; the model answers one at a time
            out = self._loaded().predict_long(text, asked, separate=self.separate, heads=self.heads)
        answers = {}
        for name, a in out["answers"].items():
            if a["type"] == "noul":
                answers[name] = {"type": "noul", "noul": a["noul"]}
            else:
                answers[name] = {k: a[k] for k in ("type", "choice", "score", "probabilities", "confidence") if k in a}
            if a["type"] == "score":
                q = questions[name]
                answers[name]["legend"] = dict(enumerate(q["criteria"] if isinstance(q, dict) else q.criteria))
        return ClassifierResponse(model=self.model, answers=answers, usage={"input_tokens": out["usage"]["state_tokens"]})


__all__ = ["EASY", "HARD", "ROUTE", "TOOL_RISK", "JudithClassifier"]
