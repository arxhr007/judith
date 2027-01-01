"""Ask a running server, from any program that can send JSON. Start it first: judith-serve arxhr007/judith-v2"""
import json
import os
import urllib.request

body = {"state": "You won a prize, click here", "questions": "email"}
headers = {"Content-Type": "application/json"}
if os.environ.get("JUDITH_API_KEY"):
    headers["Authorization"] = "Bearer " + os.environ["JUDITH_API_KEY"]
request = urllib.request.Request("http://127.0.0.1:8000/predict", json.dumps(body).encode(), headers)
with urllib.request.urlopen(request) as answer:
    for name, a in json.load(answer)["answers"].items():
        print(name, a.get("choice", a.get("noul")))
