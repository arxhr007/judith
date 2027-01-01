"""Learn your own rules from labelled examples, without training. Real use wants some hundred examples; this shows the calls."""
import judith

model = judith.load("arxhr007/judith-v2")
question = {"desk": {"type": "choice", "instructions": "Which desk takes this request?", "criteria": {"north": "", "south": ""}}}
things = ["a broken chair", "a lost key", "a new laptop", "a parking card", "a loud fan", "an empty printer", "a meeting room",
          "a cold office", "a second screen", "a locked door", "a slow computer", "a missing parcel", "a dead battery",
          "a dirty carpet", "a headset", "a flickering light", "a visitor badge", "a stuck window", "a software licence",
          "a whiteboard"]
examples = [(f"{who} asks about {t}", question, {"desk": desk})           # the rule Judith cannot guess: who asks decides
            for t in things for who, desk in (("An engineer", "north"), ("A designer", "south"))]
heads = model.fit(examples)
print(heads)
for text in ("An engineer asks about a desk lamp", "A designer asks about a desk lamp"):
    alone, fitted = (model.predict(text, question, heads=h)["answers"]["desk"] for h in (None, heads))
    print(f"{text}: alone {alone['choice']} ({alone['confidence']:.2f}), after fit {fitted['choice']} ({fitted['confidence']:.2f})")
