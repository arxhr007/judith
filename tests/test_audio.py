"""Reading recordings, the audio calls and the ready-made questions, with stub models (no weights; run in CI)."""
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
from judith import audio  # noqa: E402
from judith.presets import PRESETS  # noqa: E402

sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")
ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


def tone(seconds=2, rate=8000, channels=1):
    x = 0.3 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate)
    return np.stack([x] * channels, 1) if channels > 1 else x


def file_bytes(fmt="WAV", **kw):
    b = io.BytesIO()
    sf.write(b, tone(**kw), kw.get("rate", 8000), format=fmt)
    return b.getvalue()


@pytest.mark.parametrize("fmt", ["WAV", "FLAC", "OGG", "MP3"])
def test_read_formats(fmt, tmp_path):
    raw = file_bytes(fmt, channels=2)
    path = tmp_path / "a.bin"
    path.write_bytes(raw)
    for source in (raw, str(path), path):
        x = audio.read_audio(source)
        assert x.dtype == np.float32 and x.ndim == 1 and abs(len(x) / audio.RATE - 2) < 0.2


def test_resampling_keeps_the_pitch():
    x = audio.read_audio(tone(rate=44100), sampling_rate=44100)
    assert len(x) == 2 * audio.RATE
    assert abs(np.argmax(np.abs(np.fft.rfft(x))) / 2 - 440) < 1


@pytest.mark.parametrize("bad, kw", [
    (b"hello", {}), (b"", {}), ("missing.wav", {}), (tone(), {}), (tone(channels=2), {"sampling_rate": 8000}),
    ((tone() * 1000).astype(np.int16), {"sampling_rate": 8000}), (np.array([np.nan] * 9000), {"sampling_rate": 8000})])
def test_bad_audio_is_refused(bad, kw):
    with pytest.raises(ValueError):
        audio.read_audio(bad, **kw)


def test_length_limit():
    for source, kw in ((file_bytes("FLAC", seconds=9), {}), (tone(9), {"sampling_rate": 8000})):
        with pytest.raises(ValueError, match="longer than"):
            audio.read_audio(source, max_minutes=0.1, **kw)


@ffmpeg
def test_ffmpeg_formats_and_no_playlists(tmp_path):
    wav, m4a, m3u = tmp_path / "a.wav", tmp_path / "a.m4a", tmp_path / "a.m3u8"
    wav.write_bytes(file_bytes(seconds=9))
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), str(m4a)], check=True)
    for source in (str(m4a), m4a.read_bytes()):
        assert abs(len(audio.read_audio(source)) / audio.RATE - 9) < 0.2
    with pytest.raises(ValueError, match="longer than"):
        audio.read_audio(str(m4a), max_minutes=0.1)
    m3u.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:9\n#EXTINF:9,\n{m4a.as_posix()}\n#EXT-X-ENDLIST\n")
    for source in (str(m3u), m3u.read_bytes()):        # a playlist could point at any other file
        with pytest.raises(ValueError, match="cannot read"):
            audio.read_audio(source)


def test_pieces_cut_in_the_pauses():
    x = np.full(700 * audio.RATE, 0.1, np.float32)
    x[285 * audio.RATE:286 * audio.RATE] = 0
    parts = list(audio.pieces(x))
    assert np.array_equal(np.concatenate(parts), x) and all(len(p) <= audio.PIECE * audio.RATE for p in parts)
    assert 285 <= len(parts[0]) / audio.RATE <= 286 and len(list(audio.pieces(x[:audio.PIECE * audio.RATE]))) == 1


def test_repeats():
    assert audio.repeats("Thank you very much. " * 12) and audio.repeats("鶏肉の鶏肉を入れて、" * 12)
    assert not audio.repeats("No, no, no, I said the blue one, not the red one, and I said it twice on the phone last week already.")


class Ears:
    def __init__(self, text="I was charged twice"):
        self.text, self.got = text, None

    def transcribe(self, sound, language=None, sampling_rate=None):
        self.got = (sound, language, sampling_rate)
        return {"text": self.text, "language": language or "en", "seconds": 2.0}


class Model(judith.Router):
    def __init__(self):
        pass

    def predict_long(self, state, questions, **kw):
        return {"answers": {q: state for q in questions}, "kw": kw}


def test_predict_audio():
    ears = Ears()
    out = Model().predict_audio("call.mp3", {"q": {}}, language="de", listener=ears, min_confidence=0.5)
    assert out["answers"] == {"q": ears.text} and out["kw"] == {"min_confidence": 0.5}
    assert out["transcript"]["text"] == ears.text and ears.got == ("call.mp3", "de", None)
    with pytest.raises(audio.NoSpeech):
        Model().predict_audio("call.mp3", {"q": {}}, listener=Ears(""))


def test_server_audio():
    import threading
    from http.server import ThreadingHTTPServer

    from test_server import _Stub, _call

    from judith.serve import make_handler

    class Stub(_Stub):
        predict_audio = audio.predict_audio

    for ears in (Ears(), None):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Stub(), "stub", "key", None, ears))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        body = {"audio": base64.b64encode(b"sound").decode(), "questions": "email"}
        assert _call(url, "/predict_audio", body)[0] == 401
        code, out = _call(url, "/predict_audio", body, key="key")
        if ears is None:
            assert code == 404 and "--audio" in out["error"]
        else:
            assert code == 200 and set(out["answers"]) == set(PRESETS["email"]) and ears.got[0] == b"sound"
            for bad in ("C:/secret.wav", "../a.wav", 5, None):
                assert _call(url, "/predict_audio", dict(body, audio=bad), key="key")[0] == 400
        assert _call(url, "/predict", {"state": "hi", "questions": "nothing"}, key="key")[0] == 400
        srv.shutdown()


@pytest.mark.parametrize("name", PRESETS)
def test_ready_made_questions(name):
    q = judith.questions(name)
    for spec in q.values():
        assert spec["type"] in ("choice", "noul", "score") and spec["instructions"].endswith("?")
        assert spec["type"] == "noul" or len(spec["criteria"]) >= 2
    next(iter(q.values()))["instructions"] = "changed"
    assert judith.questions(name) == PRESETS[name]


def test_unknown_ready_made_questions():
    with pytest.raises(ValueError, match="email"):
        judith.questions("nothing")
