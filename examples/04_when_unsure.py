"""Hand the answers Judith is not sure about to a person (or to a larger model)."""
import judith

model = judith.load("arxhr007/judith-v2")
questions = {"team": judith.questions("support")["team"]}


def ask_a_person(state, question_id, question, answer):
    print(f"  not sure ({answer['confidence']:.2f}), please look: {state!r}")
    return {"type": "choice", "choice": "checked by a person"}


for text in ("My card was charged twice", "Hi, I have a question about the thing from last time"):
    out = model.predict(text, questions, min_confidence=0.6, escalate=ask_a_person)
    print(out["answers"]["team"]["choice"], "<-", text)
