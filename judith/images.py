"""Pictures and video: their text is copied, a small picture model says what it sees about each question, then Judith decides.

    out = model.predict_image("invoice.png", questions)      # any Judith model or Router
    out["picture"]       # {"text": "INVOICE 4471 ...", "seen": {"team": "This is an invoice for ..."}}
    out = model.predict_video("clip.mp4", questions)         # a few still pictures, their text, and the speech

Needs `pip install "judith[images] @ git+https://github.com/arxhr007/judith"`
(video also judith[audio] and ffmpeg). Two helpers, both Apache-2.0: RapidOCR for the text, about
30 MB and part of its package, and Qwen3.5-0.8B for what is to be seen, 1.7 GB, downloaded on first use. look=False leaves the second
one out: much faster, and enough for screenshots and scanned letters.

Judith itself never sees the picture. It knows what the helpers tell it, and the picture model can be wrong or invent things.
"""
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, List

import numpy as np

PICTURE_MODEL = "Qwen/Qwen3.5-0.8B"
FORMATS = ["PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF"]
MAX_PIXELS = 50_000_000            # of a file: a small one can unpack to gigabytes
LOOK_PIXELS = 900_000              # larger pictures are made smaller for the picture model
SURE_TEXT = 0.8                    # lines the text reader is less sure of are mostly patterns, not text
_shared, _shared_lock = {}, threading.Lock()


def _needs(e):
    return ImportError(f'pictures need more packages: pip install "judith[images] @ git+https://github.com/arxhr007/judith" ({e})')


def read_image(image):
    """A file path, the bytes of a file, a PIL image or an RGB uint8 array (height, width, 3) as an upright RGB PIL image."""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as e:
        raise _needs(e) from e
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("an image array must be uint8 with the shape (height, width, 3)")
        return Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raw = isinstance(image, (bytes, bytearray))
        if not raw and not os.path.isfile(image):
            raise ValueError("no such picture file")
        try:
            image = Image.open(io.BytesIO(image) if raw else image, formats=FORMATS)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
            raise ValueError(f"cannot read this picture; it must be one of {', '.join(FORMATS)}") from None
    if image.width * image.height > MAX_PIXELS:
        raise ValueError(f"the picture has more than {MAX_PIXELS // 10 ** 6} million pixels")
    try:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            image = image.convert("RGBA")
            white = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(white, image)
        return image.convert("RGB")
    except (OSError, SyntaxError, ValueError):
        raise ValueError("the picture file is damaged") from None


class Viewer:
    """The two helpers, each loaded when first needed. One is shared by all calls; make your own to choose the device or the model.

    model: a picture-and-text model on Hugging Face that transformers can load (tested: the default), or a folder."""

    def __init__(self, model: str = PICTURE_MODEL, device: str = None):
        self.name, self.device, self._ocr, self._model = model, device, None, None
        self._lock = threading.Lock()

    def read_text(self, image) -> str:
        """The text in a picture, line by line; "" if there is none."""
        with self._lock:
            if self._ocr is None:
                try:
                    import logging

                    from rapidocr import RapidOCR
                except ImportError as e:
                    raise _needs(e) from e
                self._ocr = RapidOCR(params={"Global.log_level": "error"})
                logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            found = self._ocr(np.asarray(read_image(image))[:, :, ::-1])
        return "\n".join(t for t, sure in zip(found.txts or (), found.scores or ()) if sure >= SURE_TEXT)

    def _load(self):
        if self._model is None:
            try:
                import torch
                import torchvision  # noqa: F401
                from transformers import AutoModelForImageTextToText, AutoProcessor
            except ImportError as e:
                raise _needs(e) from e
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self._processor = AutoProcessor.from_pretrained(self.name, max_pixels=LOOK_PIXELS, padding_side="left")
            self._model = AutoModelForImageTextToText.from_pretrained(self.name, dtype=self._dtype).to(self.device).eval()

    def look(self, images, questions: Dict[str, Dict[str, Any]], batch_size: int = 4) -> Dict[str, str]:
        """One sentence per question about what is to be seen. images: one picture, or several moments of one video in order."""
        several = isinstance(images, list)
        images = [read_image(i) for i in (images if several else [images])]
        start = "Look closely at the picture."
        if several:
            start = "These pictures are moments of one video, in order. Look closely at them."
        out, ids = {}, list(questions)
        from .audio import quiet
        with self._lock, quiet():
            self._load()
            import torch
            for i in range(0, len(ids), batch_size):
                chats = []
                for q in ids[i:i + batch_size]:
                    ask = f"{start} {questions[q]['instructions']} Answer in one full sentence and say what you see."
                    shown = [{"type": "image", "image": im} for im in images]
                    chats.append([{"role": "user", "content": [*shown, {"type": "text", "text": ask}]}])
                x = self._processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                        return_tensors="pt", enable_thinking=False, processor_kwargs={"padding": True})
                x = x.to(self.device)
                with torch.inference_mode():
                    made = self._model.generate(**x, max_new_tokens=60, do_sample=False)
                texts = self._processor.batch_decode(made[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
                out.update(zip(ids[i:], (t.strip() for t in texts)))
        return out


def shared_viewer() -> Viewer:
    with _shared_lock:
        return _shared.setdefault("viewer", Viewer())


def _decide(model, questions, seen, facts, kw):
    """Judith's answers: about each question's own sentence and the facts they share (or about the facts alone)."""
    if seen is None:
        return model.predict_long(facts if len(facts) > 1 else next(iter(facts.values())), questions, **kw)
    out = None
    for qid, q in questions.items():
        one = model.predict_long({"picture": seen[qid], **facts}, {qid: q}, **kw)
        if out is None:
            out = one
        else:
            out["answers"].update(one["answers"])
    return out


def predict_image(model, image, questions, look=True, viewer=None, **kw) -> Dict[str, Any]:
    _check(questions)
    viewer, image = viewer or shared_viewer(), read_image(image)
    text = viewer.read_text(image)
    if not look and not text:
        raise ValueError("there is no readable text in this picture; look=True also describes what is to be seen")
    seen = viewer.look(image, questions) if look else None
    out = _decide(model, questions, seen, {"text in the picture": text} if text else {}, kw)
    out["picture"] = {"text": text, "seen": seen or {}}
    return out


def _check(questions):
    if not questions:
        raise ValueError("give at least one question")
    for qid, q in questions.items():
        if not isinstance(q, dict) or not isinstance(q.get("instructions"), str):
            raise ValueError(f'question {qid!r} needs "instructions"')


def video_frames(path, count: int = 4, max_minutes: float = 120) -> List:
    """`count` still pictures of a video file, evenly spread, and its length in seconds."""
    from .audio import CONTAINERS
    tools = {n: shutil.which(n) for n in ("ffmpeg", "ffprobe")}
    if not all(tools.values()):
        raise ValueError("video needs ffmpeg (with ffprobe) installed: https://ffmpeg.org")
    if not isinstance(path, (str, os.PathLike)) or not os.path.isfile(path):
        raise ValueError("no such video file")
    path, safe = os.path.abspath(path), ["-v", "error", "-protocol_whitelist", "file", "-format_whitelist", ",".join(CONTAINERS)]
    run = subprocess.run([tools["ffprobe"], *safe, "-select_streams", "v:0", "-show_entries", "stream=codec_type:format=duration",
                          "-of", "json", path], capture_output=True)
    try:
        info = json.loads(run.stdout)
        seconds = float(info["format"]["duration"])
        assert info["streams"]
    except (ValueError, KeyError, AssertionError):
        raise ValueError("cannot read this video: not a video file, damaged, or without pictures") from None
    if seconds > max_minutes * 60:
        raise ValueError(f"the video is longer than {max_minutes:g} minutes")
    frames = []
    with tempfile.TemporaryDirectory() as d:
        for i in range(count):
            target = os.path.join(d, f"{i}.png")
            subprocess.run([tools["ffmpeg"], "-nostdin", *safe, "-ss", f"{seconds * (i + 0.5) / count:.3f}", "-i", path,
                            "-frames:v", "1", "-vf", "scale='min(1280,iw)':-2", target], capture_output=True)
            if os.path.exists(target):
                frames.append(read_image(target).copy())
    if not frames:
        raise ValueError("cannot read this video: no picture could be taken from it")
    return frames, round(seconds, 2)


def predict_video(model, path, questions, look=True, frames=4, language=None, viewer=None, listener=None,
                  **kw) -> Dict[str, Any]:
    from .audio import shared_listener
    _check(questions)
    viewer = viewer or shared_viewer()
    pictures, seconds = video_frames(path, frames)
    lines = dict.fromkeys(line for p in pictures for line in viewer.read_text(p).splitlines())     # each line once
    text = "\n".join(lines)
    try:
        speech = (listener or shared_listener()).transcribe(path, language=language)["text"]
    except ValueError as e:
        if "without sound" not in str(e):
            raise
        speech = ""
    facts = {**({"what is said": speech} if speech else {}), **({"text in the video": text} if text else {})}
    if not look and not facts:
        raise ValueError("nothing is said in this video and it shows no readable text; look=True also describes what is to be seen")
    seen = viewer.look(pictures, questions) if look else None
    out = _decide(model, questions, seen, facts, kw)
    out["video"] = {"speech": speech, "text": text, "seen": seen or {}, "seconds": seconds}
    return out
