"""One text, three kinds of question."""
import judith

model = judith.load("arxhr007/judith-v2")
out = model.predict("Invoice 4471 was charged twice. Please refund one of them today.", {
    "team": {"type": "choice", "instructions": "Which team should read it?",
             "criteria": {"billing": "invoices and payments", "tech support": "bugs and outages", "sales": "pricing and buying"}},
    "refund": {"type": "noul", "instructions": "Does the customer want money back?"},
    "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["not urgent", "somewhat urgent", "very urgent"]},
})
answers = out["answers"]
print("team:   ", answers["team"]["choice"], answers["team"]["probabilities"])
print("refund: ", answers["refund"]["answer"], answers["refund"]["noul"])
print("urgency:", answers["urgency"]["level"], "of 0 to 2")
