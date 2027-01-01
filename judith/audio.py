"""Speech: recordings are written down by a Whisper model, then Judith answers questions about the text.

    out = model.predict_audio("call.mp3", questions)     # any Judith model or Router
    out["transcript"]                                     # {"text": ..., "language": "en", "seconds": 41.2}

Needs `pip install "judith[audio] @ git+https://github.com/arxhr007/judith"`.
The speech model (openai/whisper-large-v3-turbo, MIT, 1.6 GB) is downloaded on first
use. Judith reads only the words: tone of voice, music and other sounds are lost, and who is speaking is not marked.
"""
import io
import os
import shutil
import subprocess
import tempfile
import threading
import zlib
from contextlib import contextmanager
from typing import Any, Dict

import numpy as np

RATE = 16_000
SPEECH_MODEL = "openai/whisper-large-v3-turbo"
# What ffmpeg may open. Playlists and the like are left out: they can make it read other files or addresses.
CONTAINERS = ["mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm",
              "aac", "amr", "asf", "aiff", "caf", "mp3", "wav", "ogg", "flac", "avi", "mpegts", "flv"]
# The languages Judith is tested in. Choosing among all 99 of Whisper's, it took some short English calls for Icelandic.
LANGUAGES = "ar bg de el en es fr hi id it ja ko nl pl pt ru sw ta th tr ur vi zh".split()
UNSURE = -0.9                      # mean log-probability of a sentence's words; the surest one of each of 300 calls was above -0.6
FILLER = {"so", "you", "thank you", "thanks", "bye", "okay", "thank you for watching",
          "thanks for watching"}   # Whisper's words for noise
PIECE = 300                        # seconds written down at a time, so that a long recording does not fill the memory
_shared, _shared_lock = {}, threading.Lock()


class NoSpeech(ValueError):
    """Nothing was said in the recording, so there is nothing to answer questions about."""


def _too_long(minutes):
    return ValueError(f"the recording is longer than {minutes:g} minutes; give Listener a larger max_minutes")


def _ffmpeg(path, max_minutes):
    exe = shutil.which("ffmpeg")
    if not exe:
        raise ValueError("cannot read this audio format without ffmpeg (WAV, FLAC, OGG and MP3 work without it)")
    cmd = [exe, "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", ",".join(CONTAINERS), "-i", path,
           "-map", "0:a:0", "-t", str(max_minutes * 60 + 1), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"]
    run = subprocess.run(cmd, capture_output=True)
    if run.returncode or not run.stdout:
        raise ValueError("cannot read this recording: not an audio file, damaged, or without sound")
    return np.frombuffer(run.stdout, "<f4")


def read_audio(audio, sampling_rate: int = None, max_minutes: float = 120) -> np.ndarray:
    """A file path, the bytes of a file, or a numpy waveform (with its sampling_rate) as 16 kHz mono float32."""
    if isinstance(audio, np.ndarray):
        if not sampling_rate:
            raise ValueError("a waveform needs its sampling_rate")
        if not np.issubdtype(audio.dtype, np.floating):
            raise ValueError("a waveform must hold floats between -1 and 1")
        if audio.ndim != 1:
            raise ValueError("a waveform must have one channel (one dimension)")
        x, rate = audio.astype(np.float32), int(sampling_rate)
        if len(x) > max_minutes * 60 * rate:
            raise _too_long(max_minutes)
    else:
        import soundfile
        raw = isinstance(audio, (bytes, bytearray))
        if not raw and not os.path.isfile(audio):
            raise ValueError("no such audio file")
        try:
            with soundfile.SoundFile(io.BytesIO(audio) if raw else os.fspath(audio)) as f:
                rate, limit = f.samplerate, int(max_minutes * 60 * f.samplerate)
                parts, n = [], 0                       # read in pieces: a small file can unpack to hours of sound
                while len(block := f.read(rate * 60, dtype="float32", always_2d=True)):
                    parts.append(block.mean(1))
                    n += len(block)
                    if n > limit:
                        raise _too_long(max_minutes)
                x = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        except soundfile.LibsndfileError:
            rate = RATE
            if raw:
                with tempfile.TemporaryDirectory() as d:
                    path = os.path.join(d, "recording")
                    with open(path, "wb") as f:
                        f.write(audio)
                    x = _ffmpeg(path, max_minutes)
            else:
                x = _ffmpeg(os.path.abspath(audio), max_minutes)
            if len(x) > max_minutes * 60 * RATE:
                raise _too_long(max_minutes) from None
    if not np.isfinite(x).all():
        raise ValueError("the waveform holds values that are not numbers")
    if rate != RATE and len(x):
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g).astype(np.float32)
    return x


class Listener:
    """A speech-to-text model. One is made and shared on the first predict_audio; make your own to choose the model or device.

    model: any Whisper model on Hugging Face, or a folder. "openai/whisper-small" is smaller and less exact.
    max_minutes: longer recordings are refused."""

    def __init__(self, model: str = SPEECH_MODEL, device: str = None, max_minutes: float = 120):
        try:
            import scipy  # noqa: F401
            import soundfile  # noqa: F401
            import torch
            from transformers import AutoProcessor, WhisperForConditionalGeneration
        except ImportError as e:
            raise ImportError('audio needs more packages: pip install "judith[audio] @ git+https://github.com/arxhr007/judith"'
                              f' ({e})') from e
        self.torch, self.max_minutes = torch, max_minutes
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, dtype=self.dtype).to(self.device).eval()

    def _language(self, x):
        g = self.model.generation_config
        f = self.processor.feature_extractor(x[:30 * RATE], sampling_rate=RATE, return_tensors="pt").input_features
        start = self.torch.tensor([[g.decoder_start_token_id]], device=self.device)
        z = self.model(input_features=f.to(self.device, self.dtype), decoder_input_ids=start).logits[0, -1]
        return max(LANGUAGES, key=lambda name: z[g.lang_to_id[f"<|{name}|>"]].item())

    def _write_down(self, x, language):
        """The sentences of one piece of sound, without those the model is unsure of."""
        long = {"truncation": False, "padding": "longest"} if len(x) > 30 * RATE else {}
        f = self.processor.feature_extractor(x, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True, **long)
        kw = {"language": language, "task": "transcribe"} if self.model.generation_config.is_multilingual else {}
        out = self.model.generate(f.input_features.to(self.device, self.dtype), attention_mask=f.attention_mask.to(self.device),
                                  return_timestamps=True, condition_on_prev_tokens=False, temperature=0.0,
                                  return_dict_in_generate=True, output_logits=True, **kw)
        tok, kept = self.processor.tokenizer, []
        for part in out["segments"][0]:
            ids, logits = part["result"]["sequences"], part["result"]["logits"]
            skip = len(ids) - len(logits)
            words = [i for i in range(*part["idxs"]) if i >= skip and ids[i] < tok.convert_tokens_to_ids("<|endoftext|>")]
            text = tok.decode(ids[words], skip_special_tokens=True).strip() if words else ""
            if any(c.isalnum() for c in text):
                sure = sum(logits[i - skip].float().log_softmax(-1)[ids[i]].item() for i in words) / len(words)
                if sure >= UNSURE and not repeats(text) and kept[-2:] != [text, text]:
                    kept.append(text)
        return kept

    def transcribe(self, audio, language: str = None, sampling_rate: int = None) -> Dict[str, Any]:
        """{"text", "language", "seconds"}. language: a code such as "en"; None recognises one of LANGUAGES from the first 30
        seconds. "text" is empty if nothing was said."""
        x = read_audio(audio, sampling_rate, self.max_minutes)
        seconds, multilingual = round(len(x) / RATE, 2), self.model.generation_config.is_multilingual
        if multilingual and language is not None and f"<|{language}|>" not in self.model.generation_config.lang_to_id:
            raise ValueError(f'language must be a code such as "en" or "de", not {language!r}')
        if len(x) < RATE // 10 or np.abs(x).max() < 1e-3:
            return {"text": "", "language": language, "seconds": seconds}
        kept = []
        with self.torch.inference_mode(), quiet():
            if language is None:
                language = self._language(x) if multilingual else "en"
            for piece in pieces(x):
                kept += self._write_down(piece, language)
        text = " ".join(kept)
        if text.lower().strip(" .,!?") in FILLER:
            text = ""
        return {"text": text, "language": language, "seconds": seconds}


def repeats(text):
    """Lost in noise, Whisper says one phrase over and over. Such text shrinks far more than speech when packed (Whisper's test)."""
    raw = text.encode("utf8")
    return len(raw) / len(zlib.compress(raw)) > 2.4


def pieces(x):
    """Cut a long recording into parts of at most PIECE seconds, each time at the quietest moment of the last 30 seconds."""
    while len(x) > PIECE * RATE:
        step = RATE // 10
        tail = x[(PIECE - 30) * RATE:PIECE * RATE].reshape(-1, step)
        loud = np.convolve((tail ** 2).mean(1), np.ones(5), "valid")           # half a second
        cut = (PIECE - 30) * RATE + int(np.argmin(loud) + 2) * step
        yield x[:cut]
        x = x[cut:]
    yield x


@contextmanager
def quiet():
    """transformers warns about the models' own default settings on every call."""
    from transformers.utils import logging
    level = logging.get_verbosity()
    logging.set_verbosity_error()
    try:
        yield
    finally:
        logging.set_verbosity(level)


def shared_listener() -> Listener:
    with _shared_lock:
        if "listener" not in _shared:
            _shared["listener"] = Listener()
        return _shared["listener"]


def predict_audio(model, audio, questions, language=None, sampling_rate=None, listener=None, **kw) -> Dict[str, Any]:
    heard = (listener or shared_listener()).transcribe(audio, language=language, sampling_rate=sampling_rate)
    if not heard["text"]:
        raise NoSpeech("no speech in this recording")
    out = model.predict_long(heard["text"], questions, **kw)
    out["transcript"] = heard
    return out
