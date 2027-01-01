"""How much can run without a person? A test on your own labelled texts. Real use wants a few hundred; this shows the calls."""
import judith

model = judith.load("arxhr007/judith-v2")
question = {"spam": {"type": "noul", "instructions": "Is this message spam?"}}
things = ["the invoice", "the meeting", "my order", "the contract", "the photos", "the keys", "the report", "lunch", "the tickets",
          "the parcel"]
examples = [(text.format(t), question, {"spam": spam}) for t in things for text, spam in (
    ("Hi, a quick question about {}: can we talk tomorrow?", False), ("Thanks for {}, that helped a lot.", False),
    ("YOU WON! Click here to claim {} worth $5,000 now!!!", True),
    ("Cheap pills and {}, 90% off, only today, reply with your card number", True))]
report = model.check(examples, target_accuracy=0.9)
print(report)
out = model.predict("Can you send me the address again?", question, thresholds=report.thresholds)["answers"]["spam"]
print("\nnew message: spam", out["answer"], "->", out["decision"])      # "accept": act on it; "verify": show it to a person
