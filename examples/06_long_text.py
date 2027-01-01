"""Questions about a long text. Up to 16,000 tokens are read in one piece, longer texts in overlapping parts.

It is good at what a text is about, weaker at finding one sentence in it or weighing several topics: see docs/results.md."""
import judith

model = judith.load("arxhr007/judith-v2")
page = ("The committee discussed the garden, the new benches, the apple trees and who waters the plants in July. "
        "Two members offered to build a compost box, and the roses will be cut back in March. ")
question = {"topic": {"type": "choice", "instructions": "What is this report mostly about?",
                      "criteria": {"garden": "plants and outdoor space", "money": "budget and fees",
                                   "sports": "matches and training"}}}
for pages in (30, 600):
    out = model.predict_long(page * pages, question)
    topic, usage = out["answers"]["topic"], out["usage"]
    print(f"{usage['state_tokens']} tokens in {usage['windows']} part(s): {topic['choice']} ({topic['confidence']:.2f})")
