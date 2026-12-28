"""HTTP server for a Judith model (standard library only).

    judith-serve MODEL [--host 127.0.0.1] [--port 8000] [--device cuda|cpu]

Endpoints (JSON in, JSON out):
    GET  /health          {"status": "ok", "model": "..."}
    POST /predict         {"state": ..., "questions": {...}, "fast": false, "min_confidence": null}
    POST /predict_batch   {"states": [...], "questions": {...}, "fast": false, "min_confidence": null}
    POST /predict_long    {"state": ..., "questions": {...}, "window": null, "stride": null, "aggregate": "auto"}
Errors come back as {"error": "..."} with status 400 (bad request) or 500.

It listens on 127.0.0.1 by default. It has no authentication: put it behind your own gateway before exposing it.
One model call runs at a time (a lock), so a GPU is never shared between requests.
"""
import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .core import load

MAX_BODY = 10 * 1024 * 1024


def make_handler(model, name):
    lock = threading.Lock()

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

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(400, {"error": f"body must be 1 byte to {MAX_BODY} bytes of JSON"})
            try:
                req = json.loads(self.rfile.read(n))
                if not isinstance(req, dict) or not isinstance(req.get("questions"), dict):
                    raise ValueError('the body needs a "questions" object')
                common = {"fast": bool(req.get("fast", False)), "min_confidence": req.get("min_confidence")}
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
    a = ap.parse_args(argv)
    model = load(a.model, device=a.device)
    name = os.path.basename(a.model.rstrip("/\\")) or a.model   # never echo the local folder path
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(model, name))
    print(f"judith serving {name} on http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
