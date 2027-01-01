"""The Router sends each text to the English or the multilingual model. Both are downloaded on first use."""
import judith

router = judith.Router("arxhr007/judith-v2", "arxhr007/judith-ml-v2")
questions = {"team": judith.questions("support")["team"]}
texts = ["My card was charged twice", "Meine Karte wurde zweimal belastet", "La aplicación se cierra sola", "पासवर्ड भूल गया हूँ"]
for text, out in zip(texts, router.predict_batch(texts, questions)):
    print(f"{out['routed_to']:12} {out['answers']['team']['choice']:10} {text}")
