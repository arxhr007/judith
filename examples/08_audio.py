"""Questions about a recording: python 08_audio.py call.mp3
Needs pip install "judith[audio] @ git+https://github.com/arxhr007/judith"; the speech model (1.6 GB) is downloaded on first use."""
import sys

import judith

model = judith.load("arxhr007/judith-v2")
out = model.predict_audio(sys.argv[1], judith.questions("support"))
print(out["transcript"])
for name, a in out["answers"].items():
    print(f"{name:12} {a.get('choice', a.get('answer', a.get('level')))!s:12} {a['confidence']:.2f}")
