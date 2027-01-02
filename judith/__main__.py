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
A small model folder from that export, with 8-bit weights: judith export-onnx MODEL --lite --out DIR.
Test it on your own labelled examples, and get cutoffs: judith check MODEL examples.jsonl --target 0.9 --out cutoffs.json;
then --cutoffs cutoffs.json.
Learn from labelled examples: judith fit MODEL examples.jsonl --out heads.npz; then --heads heads.npz.
"""
import argparse
import json
import os
import sys

from . import load, load_cutoffs, load_heads, questions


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
    ap.add_argument("--lite", action="store_true", help="make a small model folder (8-bit weights) in --out, from the ONNX export")
    a = ap.parse_args(argv)
    if a.lite:
        if not a.out:
            ap.error("--lite needs --out, a new folder for the small model")
        from .onnx_backend import export_lite
        print(export_lite(a.model, a.out))
        return
    print(load(a.model, device="cpu").export_onnx(a.out))


def _examples(ap, path, common):
    """[(state, questions, gold)] from a file with one JSON object per line."""
    common, out = _questions(common) if common else None, []
    with open(path, encoding="utf8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    r = json.loads(line)
                except ValueError as e:
                    ap.error(f"line {n} is not JSON: {e}")
                if not isinstance(r, dict) or "state" not in r or "gold" not in r or not (common or r.get("questions")):
                    ap.error(f'line {n} needs "state", "gold" and "questions" (or give --questions)')
                out.append((r["state"], r.get("questions") or common, r["gold"]))
    return out


def check(argv):
    ap = argparse.ArgumentParser(prog="judith check",
                                 description="Test a model on your labelled examples: how much can run without a person?")
    ap.add_argument("model", help="model folder or Hugging Face model id")
    ap.add_argument("examples", help='one JSON object per line: {"state": ..., "gold": {id: answer}, "questions": {...}}')
    ap.add_argument("--questions", help="JSON file {question_id: question} or a ready-made set, for lines without their own")
    ap.add_argument("--target", type=float, default=0.9, help="how often accepted answers should be right (default: 0.9)")
    ap.add_argument("--heads", default=None, help="file from `judith fit`, made from other examples than these")
    ap.add_argument("--learn", metavar="HEADS", default=None,
                    help="learn from one half of the examples, check on the other, and save what was learned to this file")
    ap.add_argument("--out", default=None, help="save the cutoffs here, for --cutoffs")
    ap.add_argument("--separate", action="store_true", help="each question reads the text on its own, as with `judith --separate`")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if a.heads and a.learn:
        ap.error("give --heads or --learn, not both")
    examples = _examples(ap, a.examples, a.questions)
    heads = load_heads(a.heads) if a.heads else None
    report = load(a.model, device=a.device).check(examples, a.target, heads=heads, learn=bool(a.learn), separate=a.separate or None)
    print(report)
    if a.learn:
        print("saved:", report.heads.save(a.learn))
    if a.out:
        print("saved:", report.save(a.out))


def fit(argv):
    ap = argparse.ArgumentParser(prog="judith fit", description="Learn from labelled examples: a small head per question.")
    ap.add_argument("model")
    ap.add_argument("examples", help='one JSON object per line: {"state": ..., "gold": {id: answer}, "questions": {...}}')
    ap.add_argument("--questions", help="JSON file {question_id: question} or a ready-made set, for lines without their own")
    ap.add_argument("--out", default="heads.npz")
    ap.add_argument("--separate", action="store_true", help="each question reads the text on its own, as with `judith --separate`")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    examples = _examples(ap, a.examples, a.questions)
    heads = load(a.model, device=a.device).fit(examples, separate=a.separate)
    print(heads)
    print("saved:", heads.save(a.out))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "fit":
        return fit(argv[1:])
    if argv and argv[0] == "check":
        return check(argv[1:])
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
    ap.add_argument("--separate", action=argparse.BooleanOptionalAction, default=None,
                    help="each question reads the text on its own, or all in one pass (default: on its own for short texts on a GPU)")
    ap.add_argument("--cpu-bf16", action="store_true")
    ap.add_argument("--backend", choices=["torch", "onnx"], default=None)
    ap.add_argument("--min-confidence", type=float, default=None)
    ap.add_argument("--long", action="store_true", help="windows over a long --state (not with --states)")
    ap.add_argument("--heads", default=None, help="file from `judith fit`")
    ap.add_argument("--cutoffs", default=None, help='file from `judith check`: marks each answer "accept" or "verify"')
    a = ap.parse_args(argv)
    qs = _questions(a.questions)
    if a.backend == "onnx":
        model = load(a.model, backend="onnx")
    else:
        model = load(a.model, device=a.device, cpu_bf16=a.cpu_bf16, backend=a.backend)
    kw = {"fast": a.fast, "separate": a.separate, "min_confidence": a.min_confidence,
          "heads": load_heads(a.heads) if a.heads else None,
          "thresholds": load_cutoffs(a.cutoffs) if a.cutoffs else None}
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
