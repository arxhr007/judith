"""Judith as a LangChain decision model: pip install "judith[langchain]". In agents: docs/langchain.md"""
from langchain_core.decisions import Choice, Noul, Score
from langchain_core.messages import HumanMessage

from judith.langchain import EASY, HARD, ROUTE, JudithClassifier

classifier = JudithClassifier()          # JudithClassifier(model="arxhr007/judith-v2-lite") needs no graphics card
response = classifier.invoke({
    "state": HumanMessage("Stripe has failed to connect for three days. Please help immediately."),
    "questions": {
        "team": Choice(instructions="Which team should handle this?", criteria={
            "billing": "payments and invoices", "technical": "errors and things that do not work", "sales": "prices and plans"}),
        "urgent": Noul(instructions="Does it need an answer today?"),
        "mood": Score(instructions="How frustrated is the customer?", criteria=["calm", "annoyed", "furious"]),
    },
})
print(response.choices["team"].choice, response.nouls["urgent"].noul, response.scores["mood"].score)

route = {"route": Choice(instructions=ROUTE, criteria={"small model": EASY, "large model": HARD})}
for task in ("What is the capital of Peru?", "Find the race condition in this queue and show an interleaving that triggers it."):
    print(classifier.invoke({"state": task, "questions": route}).choices["route"].choice, "<-", task)
