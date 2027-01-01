"""Pictures and video with stub helpers (no weights; run in CI)."""
import base64
import io
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judith  # noqa: E402
from judith import images  # noqa: E402

Image = pytest.importorskip("PIL.Image")
video = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is not installed")
Q = {"a": {"type": "noul", "instructions": "Is it red?"}, "b": {"type": "noul", "instructions": "Is it round?"}}


def file_bytes(fmt="PNG", size=(40, 20), color="red", mode="RGB", **kw):
    b = io.BytesIO()
    Image.new(mode, size, color).save(b, fmt, **kw)
    return b.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF"])
def test_read_formats(fmt, tmp_path):
    path = tmp_path / "picture.bin"
    path.write_bytes(file_bytes(fmt))
    for source in (path.read_bytes(), str(path), path, Image.open(path), np.asarray(Image.open(path).convert("RGB"))):
        im = images.read_image(source)
        assert im.mode == "RGB" and im.size == (40, 20) and im.getpixel((5, 5))[0] > 240


def test_transparent_becomes_white_and_photos_stand_upright():
    assert images.read_image(file_bytes(mode="RGBA", color=(0, 0, 0, 0))).getpixel((1, 1)) == (255, 255, 255)
    turned = Image.Exif()
    turned[0x0112] = 6
    assert images.read_image(file_bytes("JPEG", exif=turned)).size == (20, 40)


@pytest.mark.parametrize("bad", [b"", b"hello", file_bytes()[:60], "missing.png", np.zeros((5, 5)), np.zeros((5, 5, 3)),
                                 b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 9 9\n"])
def test_bad_pictures_are_refused(bad):
    with pytest.raises(ValueError):
        images.read_image(bad)


def test_huge_pictures_are_refused(monkeypatch):
    monkeypatch.setattr(images, "MAX_PIXELS", 500)
    with pytest.raises(ValueError, match="million pixels"):
        images.read_image(file_bytes())


class Eyes:
    def __init__(self, text="INVOICE"):
        self.text, self.looked = text, []

    def read_text(self, image):
        return self.text

    def look(self, pictures, questions):
        self.looked.append(pictures)
        return {q: f"about {q}" for q in questions}


class Model(judith.Router):
    def __init__(self):
        self.asked = []

    def predict_long(self, state, questions, **kw):
        self.asked.append((state, list(questions), kw))
        return {"model": "judith", "answers": {q: {"type": "noul"} for q in questions}}


def test_each_question_gets_its_own_sentence():
    m = Model()
    out = m.predict_image(file_bytes(), Q, viewer=Eyes(), min_confidence=0.5)
    assert m.asked == [({"picture": "about a", "text in the picture": "INVOICE"}, ["a"], {"min_confidence": 0.5}),
                       ({"picture": "about b", "text in the picture": "INVOICE"}, ["b"], {"min_confidence": 0.5})]
    assert list(out["answers"]) == ["a", "b"] and out["picture"] == {"text": "INVOICE", "seen": {"a": "about a", "b": "about b"}}
    m = Model()
    m.predict_image(file_bytes(), Q, viewer=Eyes(""))
    assert m.asked[0][0] == {"picture": "about a"}


def test_text_only():
    m, eyes = Model(), Eyes()
    out = m.predict_image(file_bytes(), Q, look=False, viewer=eyes)
    assert m.asked == [("INVOICE", ["a", "b"], {})] and not eyes.looked and out["picture"]["seen"] == {}
    with pytest.raises(ValueError, match="no readable text"):
        m.predict_image(file_bytes(), Q, look=False, viewer=Eyes(""))


@pytest.mark.parametrize("questions", [{}, {"a": {"type": "noul"}}, {"a": "red?"}])
def test_bad_questions(questions):
    with pytest.raises(ValueError):
        Model().predict_image(file_bytes(), questions, viewer=Eyes())


class Ears:
    def __init__(self, text):
        self.text = text

    def transcribe(self, path, language=None):
        if self.text is None:
            raise ValueError("cannot read this recording: not an audio file, damaged, or without sound")
        return {"text": self.text}


@video
def test_video(tmp_path):
    clip, late, m3u = tmp_path / "a.mp4", tmp_path / "b.avi", tmp_path / "a.m3u8"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x48:d=2",
                    "-f", "lavfi", "-i", "color=blue:s=64x48:d=2", "-filter_complex", "[0][1]concat=n=2", str(clip)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), str(late)], check=True)
    for path in (clip, late):
        frames, seconds = images.video_frames(path)
        assert len(frames) == 4 and abs(seconds - 4) < 0.3
        assert frames[0].getpixel((9, 9))[0] > 200 and frames[3].getpixel((9, 9))[2] > 200
    with pytest.raises(ValueError, match="longer than"):
        images.video_frames(clip, max_minutes=0.01)
    m3u.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\n{clip.as_posix()}\n#EXT-X-ENDLIST\n")
    for bad in (m3u, __file__, "missing.mp4", b"bytes"):
        with pytest.raises(ValueError):
            images.video_frames(bad)
    m, eyes = Model(), Eyes("SALE\nSALE")
    out = m.predict_video(clip, Q, viewer=eyes, listener=Ears("hello"))
    assert m.asked[1][0] == {"picture": "about b", "what is said": "hello", "text in the video": "SALE"} and len(eyes.looked[0]) == 4
    assert out["video"]["speech"] == "hello" and list(out["answers"]) == ["a", "b"]
    assert m.predict_video(clip, Q, viewer=eyes, listener=Ears(None))["video"]["speech"] == ""
    with pytest.raises(ValueError, match="nothing is said"):
        m.predict_video(clip, Q, look=False, viewer=Eyes(""), listener=Ears(""))


def test_server_images():
    import threading
    from http.server import ThreadingHTTPServer

    from test_server import _call, _Stub

    from judith.serve import make_handler

    class Stub(_Stub):
        predict_image = images.predict_image

    for eyes in (Eyes(), None):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Stub(), "stub", viewer=eyes))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        body = {"image": base64.b64encode(file_bytes()).decode(), "questions": Q}
        code, out = _call(url, "/predict_image", body)
        if eyes is None:
            assert code == 404 and "--images" in out["error"]
        else:
            assert code == 200 and out["picture"]["text"] == "INVOICE"
            for bad in ("C:/secret.png", base64.b64encode(b"no picture").decode(), 5, None):
                assert _call(url, "/predict_image", dict(body, image=bad))[0] == 400
        srv.shutdown()
