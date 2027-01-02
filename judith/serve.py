"""HTTP server for a Judith model (standard library only).

    judith-serve MODEL [--host 127.0.0.1] [--port 8000] [--device cuda|cpu] [--backend torch|onnx]
                       [--multilingual ML_MODEL]

Endpoints (JSON in, JSON out):
    GET  /health          {"status": "ok", "model": "..."}
    POST /predict         {"state": ..., "questions": {...}, "separate": null, "min_confidence": null, "thresholds": null}
    POST /predict_batch   {"states": [...], "questions": {...}, ...same options}
    POST /predict_long    {"state": ..., "questions": {...}, "window": null, "stride": null, "aggregate": "auto", ...}
    POST /predict_audio   {"audio": "<base64 of a recording>", "questions": {...}, "language": null, ...}  (with --audio)
    POST /predict_image   {"image": "<base64 of a picture>", "questions": {...}, "look": true, ...}  (with --images)
    POST /route           {"state": ...} -> {"model": "english" | "multilingual", "detect": {...}}  (router mode)
    POST /v1/systemone    the System One format of TypeSafe's public API, for programs written for it (judith/systemone.py)
    GET  /v1/models       the model's name, in the same format
"questions" may also be the name of a ready-made set, such as "email" (judith/presets.py).
"thresholds" is null, a cutoffs dict (one, or one per question type) or "default" (the model folder's own); answers
then carry "decision": accept / verify / escalate. With --multilingual the server holds two models and routes each
state by language (a request may force one with "model": "english" | "multilingual"); answers carry "routed_to".
Errors come back as {"error": "..."} with status 400 (bad request), 401 (no or wrong key) or 500.

It listens on 127.0.0.1 by default. Set the environment variable JUDITH_API_KEY to require
"Authorization: Bearer <key>" on every POST (/health stays open); without it there is no authentication, so put it
behind your own gateway before exposing it. One model call runs at a time (a lock), so a GPU is never shared.
"""
import argparse
import base64
import binascii
import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import load, load_cutoffs, load_heads, systemone
from .presets import questions as ready_made

MAX_BODY = 10 * 1024 * 1024
MAX_FILE_BODY = 40 * 1024 * 1024


def make_handler(model, name, api_key=None, heads=None, listener=None, viewer=None, cutoffs=None):
    lock = threading.Lock()
    router = hasattr(model, "route")

    class Handler(BaseHTTPRequestHandler):
        server_version = "judith"

        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):  # quieter: one line per request
            print(f"{self.address_string()} {fmt % args}", flush=True)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"status": "ok", "model": name})
            if self.path.split("?")[0] == "/v1/models":
                if not self._authorized():
                    return self._send(401, {"detail": "missing or wrong API key (Authorization: Bearer <key>)"})
                return self._send(200, systemone.models(name))
            return self._send(404, {"error": "not found"})

        def _authorized(self):
            if not api_key:
                return True
            got = self.headers.get("Authorization", "")
            return got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), api_key.encode())

        def _systemone(self):
            """POST /v1/systemone: errors have the shape that clients of this format read, {"detail": ...}."""
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY:
                    raise systemone.Refused(413, f"the body is larger than {MAX_BODY} bytes")
                body = self.rfile.read(max(n, 0))
                if not self._authorized():
                    raise systemone.Refused(401, "missing or wrong API key (Authorization: Bearer <key>)")
                try:
                    body = json.loads(systemone.unpack(body, self.headers.get("Content-Encoding"), MAX_BODY))
                except systemone.Refused:
                    raise
                except (ValueError, RecursionError):
                    raise systemone.Refused(400, "the body is not valid JSON; pictures (multipart) are not supported") from None
                state, questions = systemone.request(body)
                with lock:
                    out = model.predict_long(state, questions, **({"heads": heads} if heads is not None else {}))
                return self._send(200, systemone.response(out, body["questions"], name))
            except systemone.Refused as e:
                return self._send(e.status, {"detail": e.detail})
            except ValueError as e:                 # such as questions that fill the context window
                return self._send(400, {"detail": str(e)})
            except Exception as e:  # noqa: BLE001 - report, keep serving
                return self._send(500, {"detail": f"{type(e).__name__}: {e}"})

        def do_POST(self):
            if self.path.split("?")[0] == "/v1/systemone":
                return self._systemone()
            if not self._authorized():
                return self._send(401, {"error": "missing or wrong API key (Authorization: Bearer <key>)"})
            n = int(self.headers.get("Content-Length") or 0)
            files = {"/predict_audio": ("audio", listener, "--audio"), "/predict_image": ("image", viewer, "--images")}
            field, helper, flag = files.get(self.path, (None, None, None))
            limit = MAX_FILE_BODY if helper is not None else MAX_BODY
            if n <= 0 or n > limit:
                return self._send(400, {"error": f"body must be 1 byte to {limit} bytes of JSON"})
            try:
                req = json.loads(self.rfile.read(n))
                if not isinstance(req, dict):
                    raise ValueError("the body must be a JSON object")
                if self.path == "/route":
                    if not router:
                        return self._send(404, {"error": "/route needs router mode (--multilingual)"})
                    from .router import detect
                    return self._send(200, {"model": model.route(req["state"]), "detect": detect(req["state"])})
                if isinstance(req.get("questions"), str):
                    req["questions"] = ready_made(req["questions"])
                if not isinstance(req.get("questions"), dict):
                    raise ValueError('the body needs a "questions" object')
                common = {"fast": bool(req.get("fast", False)), "separate": req.get("separate"),
                          "min_confidence": req.get("min_confidence"),
                          "thresholds": req.get("thresholds", cutoffs)}
                if heads is not None:
                    common["heads"] = heads
                if router:
                    common["model"] = req.get("model")
                elif req.get("model") is not None:
                    raise ValueError('"model" needs router mode (--multilingual)')
                if field is not None:
                    if helper is None:
                        return self._send(404, {"error": f"{self.path} needs judith-serve {flag}"})
                    if not isinstance(req.get(field), str):     # never a path: the server's own files stay out of reach
                        raise ValueError(f'"{field}" must be the file itself, base64-encoded')
                    try:
                        sent = base64.b64decode(req[field], validate=True)
                    except binascii.Error:
                        raise ValueError(f'"{field}" is not valid base64') from None
                with lock:
                    if self.path == "/predict":
                        out = model.predict(req["state"], req["questions"], **common)
                    elif self.path == "/predict_batch":
                        if not isinstance(req.get("states"), list):
                            raise ValueError('/predict_batch needs a "states" list')
                        out = model.predict_batch(req["states"], req["questions"], **common)
                    elif self.path == "/predict_long":
                        out = model.predict_long(req["state"], req["questions"], window=req.get("window"),
                                                 stride=req.get("stride"), aggregate=req.get("aggregate", "auto"),
                                                 **common)
                    elif self.path == "/predict_audio":
                        out = model.predict_audio(sent, req["questions"], language=req.get("language"), listener=listener, **common)
                    elif self.path == "/predict_image":
                        out = model.predict_image(sent, req["questions"], look=bool(req.get("look", True)), viewer=viewer, **common)
                    else:
                        return self._send(404, {"error": "not found"})
            except (KeyError, ValueError, TypeError) as e:
                return self._send(400, {"error": str(e) if not isinstance(e, KeyError) else f"missing field {e}"})
            except Exception as e:  # noqa: BLE001 - report, keep serving
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            return self._send(200, out)

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(prog="judith-serve", description="Serve a Judith model over HTTP.")
    ap.add_argument("model", help="model folder or Hugging Face model id")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--backend", choices=["torch", "onnx"], default=None)
    ap.add_argument("--multilingual", default=None, help="second model for non-English states (router mode)")
    ap.add_argument("--heads", action="append", help="file from `judith fit` (router mode: once for each model)")
    ap.add_argument("--cutoffs", default=None,
                    help="file from `judith check`, used unless a request has its own thresholds (not in router mode)")
    ap.add_argument("--audio", action="store_true", help="also load a speech model, for POST /predict_audio (needs judith[audio])")
    ap.add_argument("--images", action="store_true", help="also answer about pictures, POST /predict_image (needs judith[images])")
    a = ap.parse_args(argv)
    kw = {"backend": "onnx"} if a.backend == "onnx" else {"device": a.device, "backend": a.backend}
    model = load(a.model, **kw)
    short = lambda p: os.path.basename(p.rstrip("/\\")) or p   # noqa: E731 - never echo the local folder path
    name = short(a.model)
    if a.multilingual:
        from .router import Router
        model = Router(model, load(a.multilingual, **kw))
        name = f"{name} + {short(a.multilingual)}"
    heads = [load_heads(p) for p in a.heads or []] or None
    if heads and not a.multilingual:
        if len(heads) > 1:
            ap.error("several --heads need router mode (--multilingual)")
        heads = heads[0]
        model._heads(heads)         # fitted on another model: say so now
    cutoffs = load_cutoffs(a.cutoffs) if a.cutoffs else None
    if cutoffs:
        if a.multilingual:
            ap.error("--cutoffs belong to one model: not with --multilingual")
        model._thresholds(cutoffs)  # measured on another model: say so now
    listener = viewer = None
    if a.images:
        from .images import Viewer
        viewer = Viewer(device=a.device)
    if a.audio:
        from .audio import Listener
        listener = Listener(device=a.device)
    handler = make_handler(model, name, os.environ.get("JUDITH_API_KEY") or None, heads, listener, viewer, cutoffs)
    srv = ThreadingHTTPServer((a.host, a.port), handler)
    auth = "API key required" if os.environ.get("JUDITH_API_KEY") else "no API key (JUDITH_API_KEY unset)"
    print(f"judith serving {name} on http://{a.host}:{a.port} ({auth})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
