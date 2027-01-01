"""Quickstart: python examples/quickstart.py MODEL_FOLDER"""
import json
import os
import sys

import judith

HERE = os.path.dirname(os.path.abspath(__file__))

model = judith.load(sys.argv[1] if len(sys.argv) > 1 else "arxhr007/judith-v2")
questions = json.load(open(os.path.join(HERE, "questions.json"), encoding="utf8"))

emails = [
    {"subject": "Invoice 4471 charged twice", "body": "My card was charged two times this month. Please refund one."},
    {"subject": "You won!", "body": "Congratulations, you were selected for a $1,000 gift card. Click here to claim."},
    {"subject": "Site down", "body": "Since 9am our dashboard returns error 502 for every user. Please help, urgent."},
]
for email, out in zip(emails, model.predict_batch(emails, questions)):
    a = out["answers"]
    print(f"{email['subject']!r:32}  spam {a['spam']['noul']:.2f}  team {a['team']['choice']:<12}"
          f"  urgency level {a['urgency']['level']} ({a['urgency']['confidence']:.2f})")
