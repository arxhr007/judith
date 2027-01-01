"""Command line: answer typed questions about a state and print the result as JSON.

    python -m judith MODEL_DIR --questions questions.json --state '{"email": "Win a free phone"}'
    python -m judith MODEL_DIR --questions questions.json --states states.jsonl     (one state per line)

--state / each line of --states may be JSON (an object or list) or plain text. Options: --device cuda|cpu,
--fast (format 1 models: read each state once instead of twice), --cpu-bf16, --min-confidence X (mark answers below X as abstain),
--long (read a long --state in overlapping windows instead of cutting it).
--questions also takes a ready-made set (email, support, moderation, guard, model_choice); --audio, --image and --video
take a file (--no-look: only the text and speech in it, without the picture model).
Serve over HTTP with: judith-serve MODEL [--port 8000].
Export for onnxruntime (no PyTorch needed afterwards): judith export-onnx MODEL [--out DIR]; then --backend onnx.
Learn from labelled examples: judith fit MODEL examples.jsonl --out heads.npz; then --heads heads.npz.
"""
import argparse
import json
import os
import sys

from . import load, load_heads, questions


def _state(s):
    try:
        v = json.loads(s)
        return v if isinstance(v, (dict, list)) else s
    except ValueError:
        return s


def _questions(s):
    """A JSON file, or the name of a ready-made set."""
    if not os.path.exists(s) and not s.endswith(".json"):
        return questions(s)
    with open(s, encoding="utf8") as f:
        return json.load(f)


def export_onnx(argv):
    ap = argparse.ArgumentParser(prog="judith export-onnx", description="Export a model folder for onnxruntime.")
    ap.add_argument("model")
    ap.add_argument("--out", default=None, help="output folder (default: MODEL/onnx)")
    a = ap.parse_args(argv)
    print(load(a.model, device="cpu").export_onnx(a.out))


def fit(argv):
    ap = argparse.ArgumentParser(prog="judith fit", description="Learn from labelled examples: a small head per question.")
    ap.add_argument("model")
    ap.add_argument("examples", help='one JSON object per line: {"state": ..., "gold": {id: answer}, "questions": {...}}')
    ap.add_argument("--questions", help="JSON file {question_id: question}, for lines without their own")
    ap.add_argument("--out", default="heads.npz")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    common = json.load(open(a.questions, encoding="utf8")) if a.questions else None
    examples = []
    for n, line in enumerate(open(a.examples, encoding="utf8"), 1):
        if line.strip():
            r = json.loads(line)
            if "state" not in r or "gold" not in r or not (common or r.get("questions")):
                ap.error(f'line {n} needs "state", "gold" and "questions" (or give --questions)')
            examples.append((r["state"], r.get("questions") or common, r["gold"]))
    heads = load(a.model, device=a.device).fit(examples)
    print(heads)
    print("saved:", heads.save(a.out))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "fit":
        return fit(argv[1:])
    if argv and argv[0] == "export-onnx":
        return export_onnx(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m judith", description="Typed decisions with a Judith model.")
    ap.add_argument("model", help="model folder or Hugging Face model id")
    ap.add_argument("--questions", required=True,
                    help="JSON file {question_id: question}, or a ready-made set: email, support, moderation, guard, model_choice")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--state", help="one state: JSON or plain text")
    g.add_argument("--states", help="file with one state per line (JSON or plain text)")
    g.add_argument("--audio", help="a recording (needs judith[audio])")
    g.add_argument("--image", help="a picture (needs judith[images])")
    g.add_argument("--video", help="a video file (needs judith[images,audio] and ffmpeg)")
    ap.add_argument("--no-look", action="store_true", help="for --image and --video: use only the text and speech in it")
    ap.add_argument("--language", default=None, help="language spoken in --audio or --video, such as en (default: recognised)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--cpu-bf16", action="store_true")
    ap.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    ap.add_argument("--min-confidence", type=float, default=None)
    ap.add_argument("--long", action="store_true", help="windows over a long --state (not with --states)")
    ap.add_argument("--heads", default=None, help="file from `judith fit`")
    a = ap.parse_args(argv)
    qs = _questions(a.questions)
    if a.backend == "onnx":
        model = load(a.model, backend="onnx")
    else:
        model = load(a.model, device=a.device, cpu_bf16=a.cpu_bf16)
    kw = {"fast": a.fast, "min_confidence": a.min_confidence, "heads": load_heads(a.heads) if a.heads else None}
    if a.audio is not None:
        print(json.dumps(model.predict_audio(a.audio, qs, language=a.language, **kw), ensure_ascii=False, indent=1))
        return
    if a.image is not None or a.video is not None:
        out = (model.predict_image(a.image, qs, look=not a.no_look, **kw) if a.image is not None else
               model.predict_video(a.video, qs, look=not a.no_look, language=a.language, **kw))
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    if a.state is not None:
        fn = model.predict_long if a.long else model.predict
        out = fn(_state(a.state), qs, **kw)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    states = [_state(line.rstrip("\n")) for line in open(a.states, encoding="utf8") if line.strip()]
    for out in model.predict_batch(states, qs, **kw):
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
