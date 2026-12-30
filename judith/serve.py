"""HTTP server for a Judith model (standard library only).

    judith-serve MODEL [--host 127.0.0.1] [--port 8000] [--device cuda|cpu] [--backend torch|onnx]
                       [--multilingual ML_MODEL]

Endpoints (JSON in, JSON out):
    GET  /health          {"status": "ok", "model": "..."}
    POST /predict         {"state": ..., "questions": {...}, "fast": false, "min_confidence": null, "thresholds": null}
    POST /predict_batch   {"states": [...], "questions": {...}, ...same options}
    POST /predict_long    {"state": ..., "questions": {...}, "window": null, "stride": null, "aggregate": "auto", ...}
    POST /route           {"state": ...} -> {"model": "english" | "multilingual", "detect": {...}}  (router mode)
"thresholds" is null, a cutoffs dict (one, or one per question type) or "default" (the model folder's own); answers
then carry "decision": accept / verify / escalate. With --multilingual the server holds two models and routes each
state by language (a request may force one with "model": "english" | "multilingual"); answers carry "routed_to".
Errors come back as {"error": "..."} with status 400 (bad request), 401 (no or wrong key) or 500.

It listens on 127.0.0.1 by default. Set the environment variable JUDITH_API_KEY to require
"Authorization: Bearer <key>" on every POST (/health stays open); without it there is no authentication, so put it
behind your own gateway before exposing it. One model call runs at a time (a lock), so a GPU is never shared.
"""
import argparse
import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import load, load_heads

MAX_BODY = 10 * 1024 * 1024


def make_handler(model, name, api_key=None, heads=None):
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
            return self._send(404, {"error": "not found"})

        def _authorized(self):
            if not api_key:
                return True
            got = self.headers.get("Authorization", "")
            return got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), api_key.encode())

        def do_POST(self):
            if not self._authorized():
                return self._send(401, {"error": "missing or wrong API key (Authorization: Bearer <key>)"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(400, {"error": f"body must be 1 byte to {MAX_BODY} bytes of JSON"})
            try:
                req = json.loads(self.rfile.read(n))
                if not isinstance(req, dict):
                    raise ValueError("the body must be a JSON object")
                if self.path == "/route":
                    if not router:
                        return self._send(404, {"error": "/route needs router mode (--multilingual)"})
                    from .router import detect
                    return self._send(200, {"model": model.route(req["state"]), "detect": detect(req["state"])})
                if not isinstance(req.get("questions"), dict):
                    raise ValueError('the body needs a "questions" object')
                common = {"fast": bool(req.get("fast", False)), "min_confidence": req.get("min_confidence"),
                          "thresholds": req.get("thresholds")}
                if heads is not None:
                    common["heads"] = heads
                if router:
                    common["model"] = req.get("model")
                elif req.get("model") is not None:
                    raise ValueError('"model" needs router mode (--multilingual)')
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
    ap.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    ap.add_argument("--multilingual", default=None, help="second model for non-English states (router mode)")
    ap.add_argument("--heads", action="append", help="file from `judith fit` (router mode: once for each model)")
    a = ap.parse_args(argv)
    kw = {"backend": "onnx"} if a.backend == "onnx" else {"device": a.device}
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
    handler = make_handler(model, name, os.environ.get("JUDITH_API_KEY") or None, heads)
    srv = ThreadingHTTPServer((a.host, a.port), handler)
    auth = "API key required" if os.environ.get("JUDITH_API_KEY") else "no API key (JUDITH_API_KEY unset)"
    print(f"judith serving {name} on http://{a.host}:{a.port} ({auth})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
