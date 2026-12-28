"""Command line: answer typed questions about a state and print the result as JSON.

    python -m judith MODEL_DIR --questions questions.json --state '{"email": "Win a free phone"}'
    python -m judith MODEL_DIR --questions questions.json --states states.jsonl     (one state per line)

--state / each line of --states may be JSON (an object or list) or plain text. Options: --device cuda|cpu,
--fast (read each state once instead of twice), --cpu-bf16.
"""
import argparse
import json
import sys

from .core import load


def _state(s):
    try:
        v = json.loads(s)
        return v if isinstance(v, (dict, list)) else s
    except ValueError:
        return s


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m judith", description="Typed decisions with a Judith model.")
    ap.add_argument("model", help="model folder (made by export_model.py)")
    ap.add_argument("--questions", required=True, help="JSON file: {question_id: question}")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--state", help="one state: JSON or plain text")
    g.add_argument("--states", help="file with one state per line (JSON or plain text)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--cpu-bf16", action="store_true")
    a = ap.parse_args(argv)
    questions = json.load(open(a.questions, encoding="utf8"))
    model = load(a.model, device=a.device, cpu_bf16=a.cpu_bf16)
    if a.state is not None:
        print(json.dumps(model.predict(_state(a.state), questions, fast=a.fast), ensure_ascii=False, indent=1))
        return
    states = [_state(line.rstrip("\n")) for line in open(a.states, encoding="utf8") if line.strip()]
    for out in model.predict_batch(states, questions, fast=a.fast):
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
