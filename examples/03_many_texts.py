"""The same questions for many texts in one call."""
import judith

model = judith.load("arxhr007/judith-v2")
emails = ["Lunch on Friday?", "You won a $1,000 gift card! Click here to claim it.", "Your order 5521 has been shipped.",
          "Your mailbox will be closed today. Confirm your password here: http://mail-check.example"]
questions = {q: judith.questions("email")[q] for q in ("spam", "kind")}
for email, out in zip(emails, model.predict_batch(emails, questions)):
    print(f"{out['answers']['spam']['noul']:.2f} spam  {out['answers']['kind']['choice']:15} {email}")
