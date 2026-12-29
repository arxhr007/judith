"""Command line: answer typed questions about a state and print the result as JSON.

    python -m judith MODEL_DIR --questions questions.json --state '{"email": "Win a free phone"}'
    python -m judith MODEL_DIR --questions questions.json --states states.jsonl     (one state per line)

--state / each line of --states may be JSON (an object or list) or plain text. Options: --device cuda|cpu,
--fast (read each state once instead of twice), --cpu-bf16, --min-confidence X (mark answers below X as abstain),
--long (read a long --state in overlapping windows instead of cutting it).
Serve over HTTP with: judith-serve MODEL [--port 8000].
Export for onnxruntime (no PyTorch needed afterwards): judith export-onnx MODEL [--out DIR]; then --backend onnx.
"""
import argparse
import json
import sys

from . import load


def _state(s):
    try:
        v = json.loads(s)
        return v if isinstance(v, (dict, list)) else s
    except ValueError:
        return s


def export_onnx(argv):
    ap = argparse.ArgumentParser(prog="judith export-onnx", description="Export a model folder for onnxruntime.")
    ap.add_argument("model")
    ap.add_argument("--out", default=None, help="output folder (default: MODEL/onnx)")
    a = ap.parse_args(argv)
    print(load(a.model, device="cpu").export_onnx(a.out))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "export-onnx":
        return export_onnx(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m judith", description="Typed decisions with a Judith model.")
    ap.add_argument("model", help="model folder (made by export_model.py)")
    ap.add_argument("--questions", required=True, help="JSON file: {question_id: question}")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--state", help="one state: JSON or plain text")
    g.add_argument("--states", help="file with one state per line (JSON or plain text)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--cpu-bf16", action="store_true")
    ap.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    ap.add_argument("--min-confidence", type=float, default=None)
    ap.add_argument("--long", action="store_true", help="windows over a long --state (not with --states)")
    a = ap.parse_args(argv)
    questions = json.load(open(a.questions, encoding="utf8"))
    if a.backend == "onnx":
        model = load(a.model, backend="onnx")
    else:
        model = load(a.model, device=a.device, cpu_bf16=a.cpu_bf16)
    if a.state is not None:
        fn = model.predict_long if a.long else model.predict
        out = fn(_state(a.state), questions, fast=a.fast, min_confidence=a.min_confidence)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    states = [_state(line.rstrip("\n")) for line in open(a.states, encoding="utf8") if line.strip()]
    for out in model.predict_batch(states, questions, fast=a.fast, min_confidence=a.min_confidence):
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
