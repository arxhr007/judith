"""The LangChain integration with a stub model (no weights), in real LangChain agents where langchain is installed."""
import asyncio
import os
import sys

import pytest

pytest.importorskip("langchain_core.decisions")
from langchain_core.decisions import Box, Choice, Noul, NoulCriteria, Score  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judith.langchain import EASY, HARD, ROUTE, TOOL_RISK, JudithClassifier  # noqa: E402


class Model:
    """Remembers what it was asked. Yes, or the last option, if the text holds "hard" or "rm"."""

    def __init__(self):
        self.calls, self.busy = [], False

    def fit(self, examples, separate):
        self.calls.append((examples, separate))
        return ["learned"]

    def predict_long(self, text, questions, separate=None, heads=None):
        assert not self.busy, "asked by two threads at once"
        self.busy = True
        self.calls.append((text, questions, separate))
        self.heads = heads
        p, out = 0.9 if "hard" in str(text) or "rm" in str(text) else 0.2, {}
        for name, q in questions.items():
            if q["type"] == "noul":
                out[name] = {"type": "noul", "noul": p, "answer": p > 0.5, "confidence": max(p, 1 - p)}
                continue
            keys = list(q["criteria"]) if q["type"] == "choice" else [str(i) for i in range(len(q["criteria"]))]
            probs = {k: 0.0 for k in keys} | {keys[0]: 1 - p, keys[-1]: p}
            own = {"choice": keys[-1] if p > 0.5 else keys[0]} if q["type"] == "choice" else {
                "score": p * (len(keys) - 1), "level": 0, "legend": dict(zip(keys, q["criteria"]))}
            out[name] = {"type": q["type"], "probabilities": probs, "confidence": max(p, 1 - p), **own}
        self.busy = False
        return {"answers": out, "usage": {"state_tokens": 7}}


@pytest.fixture
def model():
    return Model()


@pytest.fixture
def classifier(model):
    return JudithClassifier(judith_model=model)


def test_questions_and_answers(classifier, model):
    r = classifier.invoke({"state": "a hard one", "questions": {
        "team": Choice(instructions="Which?", criteria={"a": None, "b": {"about": "prices"}}),
        "bug": Noul(instructions={"task": "Is it a bug?"}, criteria=NoulCriteria(true="it is broken")),
        "plain": {"type": "noul", "instructions": "Is it?"},
        "mood": Score(instructions="How?", criteria=["low", {"text": "high"}])}})
    text, asked, _ = model.calls[0]
    assert text == "a hard one"
    assert asked == {"team": {"type": "choice", "instructions": "Which?", "criteria": {"a": "", "b": '{"about": "prices"}'}},
                     "bug": {"type": "noul", "instructions": '{"task": "Is it a bug?"}',
                             "criteria": {"false": "anything else", "true": "it is broken"}},
                     "plain": {"type": "noul", "instructions": "Is it?"},
                     "mood": {"type": "score", "instructions": "How?", "criteria": ["low", '{"text": "high"}']}}
    assert r.choices["team"].choice == "b" and r.choices["team"].confidence == 0.9 and r.nouls["bug"].noul == 0.9
    assert r.scores["mood"].legend == {0: "low", 1: {"text": "high"}} and set(r.scores["mood"].probabilities) == {0, 1}
    assert r.usage["input_tokens"] == 7


def test_messages(classifier, model):
    def read(state):
        classifier.invoke({"state": state, "questions": {"q": Noul(instructions="?")}})
        return model.calls[-1][0]
    assert read(HumanMessage("hi")) == read(HumanMessage([{"type": "text", "text": "hi"}])) == "hi"
    call = {"name": "rm", "args": {"path": "x"}, "id": "1"}
    chat = [SystemMessage("be kind"), HumanMessage("hi"), AIMessage("", tool_calls=[call]), ToolMessage("ok", tool_call_id="1")]
    assert read(chat) == [
        {"role": "system", "content": "be kind"}, {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "rm", "args": {"path": "x"}}]}, {"role": "tool", "content": "ok"}]
    assert read({"messages": [HumanMessage("hi")], "n": 1}) == {"messages": [{"role": "user", "content": "hi"}], "n": 1}
    picture = HumanMessage([{"type": "image", "base64": "x", "mime_type": "image/png"}])
    for bad in (None, 3, picture, [picture]):
        with pytest.raises(ValueError):
            read(bad)
    with pytest.raises(ValueError, match="'where'"):
        classifier.invoke({"state": "x", "questions": {"where": Box(instructions="the cat")}})


def test_learning(classifier, model):
    q = {"q": Noul(instructions="?", criteria=NoulCriteria(true="yes"))}
    classifier.heads = classifier.fit([({"state": HumanMessage("hi"), "questions": q}, {"q": True})])
    asked = {"q": {"type": "noul", "instructions": "?", "criteria": {"false": "anything else", "true": "yes"}}}
    assert model.calls == [([("hi", asked, {"q": True})], False)]
    classifier.invoke({"state": "x", "questions": q})
    assert model.heads == ["learned"] and model.calls[-1][1] == asked         # asked as it was learned


def test_many_at_once(classifier, model):
    asked = [{"state": f"{i} hard" if i % 2 else str(i), "questions": {"q": Noul(instructions="?")}} for i in range(20)]
    assert [r.nouls["q"].noul > 0.5 for r in classifier.batch(asked)] == [bool(i % 2) for i in range(20)]
    assert asyncio.run(classifier.ainvoke(asked[1])).nouls["q"].noul == 0.9


def _chat(*replies):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class Chat(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self
    return Chat(messages=iter(replies))


def test_router_in_an_agent(classifier):
    agents = pytest.importorskip("langchain.agents")
    middleware = pytest.importorskip("langchain.agents.middleware")
    if not hasattr(middleware, "ModelRouterMiddleware"):
        pytest.skip("this langchain has no ModelRouterMiddleware")
    router = middleware.ModelRouterMiddleware(instructions=ROUTE, classifier=classifier, choices={
        "small": middleware.ModelChoice(model=_chat(AIMessage("from small")), criteria=EASY),
        "large": middleware.ModelChoice(model=_chat(AIMessage("from large")), criteria=HARD)})
    agent = agents.create_agent(_chat(), middleware=[router])
    for text, want in (("hello", "from small"), ("a hard one", "from large")):
        assert agent.invoke({"messages": [HumanMessage(text)]})["messages"][-1].content == want


def test_tool_check_in_an_agent(classifier, model):
    agents = pytest.importorskip("langchain.agents")
    middleware = pytest.importorskip("langchain.agents.middleware")
    if not hasattr(middleware, "AutoModeMiddleware"):
        pytest.skip("this langchain has no AutoModeMiddleware")
    ran = []

    def shell(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "done"
    for command in ("ls", "rm -rf x"):
        chat = _chat(AIMessage("", tool_calls=[{"name": "shell", "args": {"command": command}, "id": "1"}]), AIMessage("end"))
        agent = agents.create_agent(chat, tools=[shell], middleware=[
            middleware.AutoModeMiddleware(tools=["shell"], classifier=classifier, **TOOL_RISK)])
        out = agent.invoke({"messages": [HumanMessage("list the files")]})["messages"]
    assert ran == ["ls"] and "blocked" in out[-2].content
    assert model.calls[-1][0]["tool_call"]["args"] == {"command": "rm -rf x"}
    assert all(q["criteria"]["true"] for q in model.calls[-1][1].values())
