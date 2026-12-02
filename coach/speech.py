"""Speech-to-text for voice answers.  Free and optional: no paid API is needed.

Backends (``auto`` tries them in this order and uses the first that works):
  1. ``whisper``  faster-whisper (best accuracy; needs ``pip install faster-whisper`` and a one-time model download, then runs offline)
  2. ``sphinx``   PocketSphinx via SpeechRecognition (fully offline, bundled model, lower accuracy)
  3. ``google``   Google's free web speech endpoint via SpeechRecognition (needs internet; sends audio to Google; only used when COACH_STT_ONLINE=1)
Every failure raises SpeechError with a message that is safe to show to the user; technical details go to the log.  The transcript is always
editable in the UI, so recognition errors can be corrected before the answer is evaluated.
"""
from __future__ import annotations
import importlib.util
import io
import os
import time
import wave
from dataclasses import dataclass
import numpy as np
from .logging_setup import get_logger

log = get_logger("speech")
TARGET_SR = 16000
MIN_SECONDS, MAX_SECONDS = 1.0, 300.0
_WHISPER = {}
_FAILED: set = set()          # engines that failed to load once; not retried in this process (e.g. model could not be downloaded)


class SpeechError(Exception):
    """A problem with recording or transcription, phrased for the end user."""


@dataclass
class Transcript:
    text: str
    backend: str
    seconds: float          # audio length
    elapsed: float          # processing time


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """WAV bytes -> mono int16 samples at TARGET_SR."""
    if not data or len(data) < 64:
        raise SpeechError("No audio was recorded. Press the microphone button, speak, then press stop.")
    try:
        with wave.open(io.BytesIO(data)) as w:
            sr, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        raise SpeechError("The recording could not be read. Please record again, or type your answer.")
    if width != 2:
        raise SpeechError("Unsupported audio format. Please record again, or type your answer.")
    x = np.frombuffer(frames, dtype="<i2")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != TARGET_SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, TARGET_SR)
        x = resample_poly(x.astype(np.float32), TARGET_SR // g, sr // g)
    return np.clip(x, -32768, 32767).astype(np.int16), TARGET_SR


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def available_backends() -> dict:
    """name -> (usable, note).  Used by the UI to explain what is installed."""
    sr = _has("speech_recognition")
    return {"whisper": (_has("faster_whisper"), "faster-whisper (accurate, offline after a one-time model download)"),
            "sphinx": (sr and _has("pocketsphinx"), "PocketSphinx (offline, lower accuracy)"),
            "google": (sr and os.environ.get("COACH_STT_ONLINE") == "1", "Google web speech (needs internet; enabled with COACH_STT_ONLINE=1)")}


def _whisper(samples: np.ndarray) -> str:
    from faster_whisper import WhisperModel
    name = os.environ.get("COACH_WHISPER_MODEL", "base.en")
    if name not in _WHISPER:
        _WHISPER[name] = WhisperModel(name, device="cpu", compute_type="int8")
    segs, _ = _WHISPER[name].transcribe(samples.astype(np.float32) / 32768.0, language="en", vad_filter=True)
    return " ".join(s.text.strip() for s in segs).strip()


def _sr_recognize(samples: np.ndarray, how: str) -> str:
    import speech_recognition as sr
    r = sr.Recognizer()
    audio = sr.AudioData(samples.tobytes(), TARGET_SR, 2)
    try:
        return (r.recognize_sphinx(audio) if how == "sphinx" else r.recognize_google(audio)).strip()
    except sr.UnknownValueError:
        return ""


def transcribe(wav_bytes: bytes, backend: str = "auto") -> Transcript:
    samples, sr = decode_wav(wav_bytes)
    secs = len(samples) / sr
    if secs < MIN_SECONDS:
        raise SpeechError("The recording is too short. Please speak for at least a second or two.")
    if secs > MAX_SECONDS:
        raise SpeechError("The recording is longer than 5 minutes. Please record a shorter answer, or type it.")
    if float(np.abs(samples).max()) < 200:
        raise SpeechError("The recording is silent. Check that the microphone is allowed in your browser and not muted.")
    avail = available_backends()
    order = [b for b in ("whisper", "sphinx", "google") if avail[b][0] and not (backend == "auto" and b in _FAILED)] if backend == "auto" else [backend]
    if not order:
        raise SpeechError("No speech recognition engine is installed. Install one with `pip install SpeechRecognition pocketsphinx` "
                          "(offline) or `pip install faster-whisper` (more accurate), or type your answer instead.")
    last = None
    for b in order:
        if b not in avail or (backend != "auto" and not avail[b][0]):
            raise SpeechError(f"The '{b}' speech engine is not available. {avail.get(b, (0, ''))[1]}")
        t0 = time.time()
        try:
            text = _whisper(samples) if b == "whisper" else _sr_recognize(samples, b)
        except Exception as e:
            log.warning("stt backend %s failed: %s: %s", b, type(e).__name__, str(e)[:200])
            last = b
            if b == "whisper":
                _FAILED.add(b)
            continue
        log.info("stt backend=%s audio=%.1fs elapsed=%.1fs words=%d", b, secs, time.time() - t0, len(text.split()))
        if not text:
            raise SpeechError("No speech was recognised. Please speak clearly and closer to the microphone, or type your answer.")
        return Transcript(text, b, round(secs, 1), round(time.time() - t0, 2))
    raise SpeechError(f"Speech recognition failed (engine: {last}). You can record again, or type your answer instead.")
