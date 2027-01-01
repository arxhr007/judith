"""Questions about a video: python 11_video.py clip.mp4
Needs pip install "judith[images,audio] @ git+https://github.com/arxhr007/judith" and ffmpeg (https://ffmpeg.org)."""
import sys

import judith

model = judith.load("arxhr007/judith-v2")
questions = {"kind": {"type": "choice", "instructions": "What is this video?",
                      "criteria": {"talk": "someone explains or presents something", "sport": "a game or exercise",
                                   "screen recording": "a program is shown", "other": "none of these"}},
             "asks": {"type": "noul", "instructions": "Does someone ask the viewer to buy something?"}}
out = model.predict_video(sys.argv[1], questions)
print("said:", out["video"]["speech"][:200] or "nothing")
for name, a in out["answers"].items():
    print(f"{name}: {a.get('choice', a.get('answer'))} ({a['confidence']:.2f})  seen: {out['video']['seen'][name]}")
