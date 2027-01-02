"""MCP server (standard library only): lets AI assistants such as Claude ask Judith.

    judith-mcp [MODEL] [--multilingual ML_MODEL] [--device cuda|cpu] [--backend torch|onnx]
               [--audio] [--images] [--video]

The assistant's program starts this command itself and talks to it over standard input and output. Its settings need, for example:

    {"mcpServers": {"judith": {"command": "judith-mcp", "args": ["arxhr007/judith-v2"]}}}

Without Python, for lite models: npx -y judith mcp (js/src/mcp.mjs has the same two text tools).

Tools: decide (one text) and decide_many (a list of texts). --audio, --images and --video add decide_recording, decide_picture
and decide_video, which open files on this computer by their path: the assistant can then learn what any recording, picture or
video you can open holds. Nothing else is read. The assistant gets the words found in the file; if it
runs in the cloud, they go there.
"""
import argparse
import json
import sys
import threading

from . import __version__, load
from .presets import PRESETS, questions

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")       # of the protocol; the newest first
MAX_TEXTS = 200
PATIENCE = 40         # seconds to wait for the model before saying so: assistants give up after about a minute
QUESTIONS = {
    "questions": {
        "type": "object",
        "description": 'Your own questions, {name: question}. Type "choice" picks one option (criteria: {option: short description}), '
                       '"noul" is yes/no (criteria optional), "score" picks a level (criteria: list of levels, lowest first). '
                       'Write them in English.',
        "additionalProperties": {
            "type": "object", "required": ["type", "instructions"],
            "properties": {"type": {"type": "string", "enum": ["choice", "noul", "score"]},
                           "instructions": {"type": "string", "description": "the question"},
                           "criteria": {"description": "the options or levels", "type": ["object", "array"]}}}},
    "ready_made": {"type": "string", "enum": list(PRESETS),
                   "description": "A ready-made set instead of, or together with, your own: " + "; ".join(
                       f"{name} ({', '.join(qs)})" for name, qs in PRESETS.items())},
}
ABOUT = ("Judith is a small local model for quick decisions about text: sorting, filtering, yes/no checks, urgency. It answers only "
         "from the text, does not reason, and gives a confidence with every answer; treat answers below about 0.7 as unsure.")


def _tool(name, title, description, field, schema):
    return {"name": name, "title": title, "description": description,
            "inputSchema": {"type": "object", "properties": {field: schema, **QUESTIONS}, "required": [field]},
            "annotations": {"readOnlyHint": True, "openWorldHint": False}}


TOOLS = [
    _tool("decide", "Decide about a text", "Answer typed questions about one text. " + ABOUT, "text", {"type": "string"}),
    _tool("decide_many", "Decide about many texts", f"Answer the same questions about up to {MAX_TEXTS} texts in one call. " + ABOUT,
          "texts", {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_TEXTS}),
]
PATH = {"type": "string", "description": "full path of the file"}
FILES = {
    "audio": _tool("decide_recording", "Decide about a recording", "Write down the speech in a sound file on this computer and answer "
                   "typed questions about it. " + ABOUT, "path", PATH),
    "images": _tool("decide_picture", "Decide about a picture", "Answer typed questions about a picture file on this computer, from "
                    "its text and what a small picture model sees. For screenshots, scans and simple photos. " + ABOUT, "path", PATH),
    "video": _tool("decide_video", "Decide about a video", "Answer typed questions about a video file on this computer, from its "
                   "speech, its text and a few still pictures. " + ABOUT, "path", PATH),
}

FILES["images"]["inputSchema"]["properties"]["look"] = {
    "type": "boolean", "default": True,
    "description": "false uses only the text in the picture: faster, and better for screenshots of messages"}


def brief(answers):
    """An answer, how sure it is, and the other options that are still possible: what an assistant needs to read."""
    out = {}
    for name, a in answers.items():
        value = {"noul": a.get("answer"), "choice": a.get("choice"), "score": a.get("level")}[a["type"]]
        out[name] = {"answer": value, "confidence": round(a["confidence"], 3)}
        if a["type"] == "score":
            out[name]["meaning"] = a["legend"][str(a["level"])]
        others = {k: round(p, 3) for k, p in a.get("probabilities", {}).items() if p >= 0.1 and str(k) != str(value)}
        if others:
            out[name]["others"] = others
    return out


class Server:
    """get_model is called once, in the background: assistants give up on a server that is silent while a model loads."""

    def __init__(self, get_model, files=(), patience=PATIENCE):
        self.patience = patience
        self.tools = TOOLS + [FILES[f] for f in files]
        self._model, self._error = None, None
        self._thread = threading.Thread(target=self._load, args=(get_model,), daemon=True)
        self._thread.start()

    def _load(self, get_model):
        try:
            self._model = get_model()
        except Exception as e:  # noqa: BLE001 - told to the assistant on its first question
            self._error = f"the model could not be loaded: {e}"

    def call(self, name, args):
        if name not in [t["name"] for t in self.tools]:
            raise ValueError(f"there is no tool called {name!r}")
        own = args.get("questions") or {}
        if not isinstance(own, dict):
            raise ValueError('"questions" must be an object {name: question}')
        asked = {**(questions(args["ready_made"]) if args.get("ready_made") else {}), **own}
        if not asked:
            raise ValueError('give "questions", "ready_made" or both')
        field, kind = {"decide": ("text", str), "decide_many": ("texts", list)}.get(name, ("path", str))
        given = args.get(field)
        if not isinstance(given, kind) or not given:
            raise ValueError(f'"{field}" is missing or empty')
        if kind is list and (len(given) > MAX_TEXTS or not all(isinstance(t, str) for t in given)):
            raise ValueError(f'"texts" must be a list of at most {MAX_TEXTS} strings')
        self._thread.join(self.patience)
        if self._thread.is_alive():
            raise RuntimeError("the model is still being loaded, and downloaded if this is the first time; ask again in a minute")
        if self._error:
            raise RuntimeError(self._error)
        if name == "decide_many":
            return {"results": [brief(r["answers"]) for r in self._model.predict_batch(given, asked)]}
        if name == "decide":
            return brief(self._model.predict_long(given, asked)["answers"])
        if name == "decide_recording":
            out = self._model.predict_audio(given, asked)
            return {"transcript": out["transcript"]["text"], "answers": brief(out["answers"])}
        if name == "decide_picture":
            out = self._model.predict_image(given, asked, look=args.get("look") is not False)
            return {**out["picture"], "answers": brief(out["answers"])}
        out = self._model.predict_video(given, asked)
        return {**out["video"], "answers": brief(out["answers"])}

    def handle(self, message):
        """The reply to one message, or None if it wants none."""
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            if isinstance(message, dict) and "method" not in message and ("result" in message or "error" in message):
                return None
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "not a request"}}
        if "id" not in message:
            return None
        method, params = message["method"], message.get("params") or {}
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "initialize":
            wanted = params.get("protocolVersion")
            reply["result"] = {"protocolVersion": wanted if wanted in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}},
                               "serverInfo": {"name": "judith", "version": __version__}, "instructions": ABOUT}
        elif method == "ping":
            reply["result"] = {}
        elif method == "tools/list":
            reply["result"] = {"tools": self.tools}
        elif method == "tools/call":
            try:
                out = self.call(params.get("name"), params.get("arguments") or {})
                text = json.dumps(out, ensure_ascii=False)
                reply["result"] = {"content": [{"type": "text", "text": text}], "structuredContent": out}
            except Exception as e:  # noqa: BLE001 - the assistant reads the message and can correct itself
                reply["result"] = {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
        else:
            reply["error"] = {"code": -32601, "message": f"unknown method {method}"}
        return reply

    def run(self, lines, write):
        for line in lines:
            if not line.strip():
                continue
            try:
                reply = self.handle(json.loads(line))
            except ValueError:
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not valid JSON"}}
            if reply is not None:
                write(json.dumps(reply, ensure_ascii=False).encode("utf8") + b"\n")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="judith-mcp",
                                 description="Let AI assistants ask a Judith model (MCP over standard input and output).")
    ap.add_argument("model", nargs="?", default="arxhr007/judith-v2",
                    help="model folder or Hugging Face model id (default: %(default)s)")
    ap.add_argument("--multilingual", default=None, help="second model for texts that are not English")
    ap.add_argument("--device", default=None)
    ap.add_argument("--backend", choices=["torch", "onnx"], default=None)
    for name, what, extra in (("audio", "sound", "audio"), ("images", "picture", "images"), ("video", "video", "images,audio")):
        ap.add_argument(f"--{name}", action="store_true",
                        help=f"let the assistant ask about {what} files on this computer (judith[{extra}])")
    a = ap.parse_args(argv)
    out, sys.stdout = sys.stdout.buffer, sys.stderr              # only replies may reach standard output
    kw = {"backend": "onnx"} if a.backend == "onnx" else {"device": a.device, "backend": a.backend}

    def get_model():
        model = load(a.model, **kw)
        if a.multilingual:
            from .router import Router
            model = Router(model, load(a.multilingual, **kw))
        return model

    def write(data):
        out.write(data)
        out.flush()

    Server(get_model, [f for f in FILES if getattr(a, f)]).run(sys.stdin.buffer, write)


if __name__ == "__main__":
    main()
