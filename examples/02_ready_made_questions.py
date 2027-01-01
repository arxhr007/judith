"""Questions you do not have to write: email, support, moderation, guard, model_choice."""
import judith

model = judith.load("arxhr007/judith-v2")
questions = judith.questions("support")
questions["product"] = {"type": "choice", "instructions": "Which product is it about?",      # add your own
                        "criteria": {"app": "the phone app", "website": "", "unclear": "not said"}}
out = model.predict("The app logs me out every five minutes. Fix it or I am cancelling!", questions)
for name, a in out["answers"].items():
    print(f"{name:12} {a.get('choice', a.get('answer', a.get('level')))!s:12} {a['confidence']:.2f}")
