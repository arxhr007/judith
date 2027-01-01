"""Questions about a picture: python 10_picture.py photo.jpg
Needs pip install "judith[images] @ git+https://github.com/arxhr007/judith";
the picture model (1.7 GB) is downloaded on first use. With look=False only the text in the
picture is used: faster, no download, and enough for screenshots."""
import sys

import judith

model = judith.load("arxhr007/judith-v2")
questions = {"kind": {"type": "choice", "instructions": "What kind of picture is this?",
                      "criteria": {"photo": "people, places or things", "screenshot": "a computer or phone screen",
                                   "document": "a letter, form or bill", "drawing": "a logo, chart or illustration"}},
             "person": {"type": "noul", "instructions": "Is there a person in the picture?"}}
out = model.predict_image(sys.argv[1], questions)
print("text in it:", out["picture"]["text"][:200] or "none")
for name, a in out["answers"].items():
    print(f"{name}: {a.get('choice', a.get('answer'))} ({a['confidence']:.2f})  seen: {out['picture']['seen'][name]}")
