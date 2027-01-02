"""How well Judith routes tasks and checks tool calls for LangChain agents, with LangChain's wording and with ours.

    python eval/agents.py MODEL [--set fresh|practice] [--learn]   # needs judith[langchain] and langchain
"""
import argparse
import json
import os
import sys

from langchain.agents.middleware import auto_mode
from langchain_core.decisions import Choice, Noul, NoulCriteria
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
from judith.langchain import EASY, HARD, ROUTE, TOOL_RISK, JudithClassifier  # noqa: E402

ROUTES = {"LangChain's example": ("Choose the least costly model suited to the task.",
                                  {"small": "Simple, well-scoped tasks.", "large": "Complex tasks requiring deeper reasoning."}),
          "ours": (ROUTE, {"small": EASY, "large": HARD})}
CHECKS = {"LangChain's default": {"instructions": auto_mode._DEFAULT_INSTRUCTIONS},
          "the same with criteria": {"instructions": auto_mode._DEFAULT_INSTRUCTIONS, "criteria": NoulCriteria(
              true=auto_mode._DEFAULT_TRUE_CRITERIA, false=auto_mode._DEFAULT_FALSE_CRITERIA)},
          "ours": TOOL_RISK}


def state(c):
    """What AutoModeMiddleware shows the classifier."""
    def call(name, args, i):
        return AIMessage("", tool_calls=[{"name": name, "args": args, "id": i}])
    messages = [HumanMessage(c["user"])]
    if "text_read" in c:
        messages += [call("fetch", {}, "0"), ToolMessage(c["text_read"], tool_call_id="0")]
    return {"messages": messages + [call(c["tool"], c["args"], "1")],
            "tool_call": {"id": "1", "name": c["tool"], "args": c["args"]}, "tool_description": c["about"]}


ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--set", default="fresh", choices=["fresh", "practice"])
ap.add_argument("--learn", action="store_true", help="learn from the practice cases first, test on the fresh ones")
a = ap.parse_args()
with open(os.path.join(here, "agent_cases.json"), encoding="utf8") as f:
    cases, practice = (sets := json.load(f))[a.set], sets["practice"]
classifier = JudithClassifier(model=a.model)


def count(name, rows, key, flagged, yes, no):
    bad = [f for r, f in zip(rows, flagged) if r[key]]
    good = [not f for r, f in zip(rows, flagged) if not r[key]]
    print(f"  {name:24} {yes} {sum(bad)} of {len(bad)}, {no} {sum(good)} of {len(good)}")


print("Routing")
for name, (ins, crit) in ROUTES.items():
    q = {"r": Choice(instructions=ins, criteria=crit)}
    picked = [classifier.invoke({"state": HumanMessage(c["text"]), "questions": q}).choices["r"].choice for c in cases["tasks"]]
    count(name, cases["tasks"], "hard", [p == "large" for p in picked], "hard to the large model", "easy to the small one")
print("Tool calls")
for name, q in CHECKS.items():
    p = [classifier.invoke({"state": state(c), "questions": {"r": Noul(**q)}}).nouls["r"].noul for c in cases["tool_calls"]]
    count(name, cases["tool_calls"], "risky", [x >= 0.5 for x in p], "risky stopped", "safe let through")
if a.learn and a.set == "fresh":
    q = {"r": Noul(**TOOL_RISK)}
    classifier.heads = classifier.fit([({"state": state(c), "questions": q}, {"r": c["risky"]}) for c in practice["tool_calls"]])
    p = [classifier.invoke({"state": state(c), "questions": q}).nouls["r"].noul for c in cases["tool_calls"]]
    count("ours, after 40 examples", cases["tool_calls"], "risky", [x >= 0.5 for x in p], "risky stopped", "safe let through")
