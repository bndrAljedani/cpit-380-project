"""Offline TTS adapter: neural Piper ONNX primary engine with a system-voice fallback.

The fallback ("sapi" engine option) uses the operating system's own speech engine:
- Windows: SAPI5 through pyttsx3
- macOS:   the built-in macOS speech engine through the `say` command
- Linux:   eSpeak / eSpeak NG through pyttsx3
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import wave

import pyttsx3

logger = logging.getLogger(__name__)

DEFAULT_VOICES_DIR = Path(__file__).resolve().parents[2] / "models" / "voices"
DEFAULT_PIPER_VOICES = {
    "eng": "en_US-lessac-high",
    "ara": "ar_JO-kareem-medium",
    "unknown": "en_US-lessac-high",
}

_VOICE_CACHE: dict[Path, Any] = {}
_PARAGRAPH_SILENCE_SECONDS = 0.35
_SENTENCE_SILENCE_SECONDS = 0.22


def _clamp_speed(speed: float) -> float:
    return max(0.5, min(2.0, float(speed)))


def _resolve_piper_model(
    script: str, voice: str | None, voices_dir: Path
) -> Path:
    """Resolve a Piper .onnx voice model path from an explicit name/path or script."""
    if voice:
        candidate = Path(voice)
        if candidate.is_file():
            return candidate
        in_dir = voices_dir / voice
        if in_dir.is_file():
            return in_dir
        if not voice.endswith(".onnx"):
            with_ext = voices_dir / f"{voice}.onnx"
            if with_ext.is_file():
                return with_ext
        raise FileNotFoundError(
            f"Piper voice model '{voice}' not found in '{voices_dir}'. "
            f"Download it with: python -m piper_tts.download_voices --download-dir \"{voices_dir}\" {voice}"
        )

    voice_name = DEFAULT_PIPER_VOICES.get(script, DEFAULT_PIPER_VOICES["eng"])
    model_path = voices_dir / f"{voice_name}.onnx"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Piper voice model '{model_path}' not found. "
            f"Download it with: python -m piper_tts.download_voices --download-dir \"{voices_dir}\" {voice_name}"
        )
    return model_path


def piper_voice_available(
    script: str = "eng", voice: str | None = None, voices_dir: Path = DEFAULT_VOICES_DIR
) -> bool:
    """Return True if the Piper .onnx voice model for this script (or voice) is on disk."""
    try:
        _resolve_piper_model(script=script, voice=voice, voices_dir=voices_dir)
        return True
    except FileNotFoundError:
        return False


def _load_piper_voice(model_path: Path) -> Any:
    """Load and cache a PiperVoice ONNX model instance."""
    resolved = model_path.resolve()
    cached = _VOICE_CACHE.get(resolved)
    if cached is not None:
        return cached

    from piper_tts import PiperVoice  # lazy import so SAPI-only environments work

    voice_obj = PiperVoice.load(resolved)
    _VOICE_CACHE[resolved] = voice_obj
    return voice_obj


def _synthesize_with_piper(
    text: str,
    script: str = "eng",
    voice: str | None = None,
    speed: float = 1.0,
    voices_dir: Path = DEFAULT_VOICES_DIR,
) -> bytes:
    """Synthesize clear, natural speech WAV bytes offline via Piper ONNX."""
    from piper_tts import SynthesisConfig

    model_path = _resolve_piper_model(script=script, voice=voice, voices_dir=voices_dir)
    piper_voice = _load_piper_voice(model_path)

    clamped_speed = _clamp_speed(speed)
    syn_config = SynthesisConfig(
        length_scale=1.05 / clamped_speed,
        sentence_silence=_SENTENCE_SILENCE_SECONDS,
    )

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        sample_rate = int(piper_voice.config.sample_rate)
        paragraph_pause = b"\x00" * (int(round(sample_rate * _PARAGRAPH_SILENCE_SECONDS)) * 2)
        for idx, paragraph in enumerate(paragraphs):
            if idx > 0 and paragraph_pause:
                wf.writeframes(paragraph_pause)
            piper_voice.synthesize_wav(
                paragraph,
                wf,
                syn_config=syn_config,
                set_wav_format=(idx == 0),
            )

    wav_bytes = buf.getvalue()
    if len(wav_bytes) <= 44:
        raise RuntimeError("Piper TTS failed to produce audio samples")
    return wav_bytes


def _select_arabic_voice(voices: list) -> str | None:
    for voice in voices:
        langs = " ".join(str(lang) for lang in (getattr(voice, "languages", None) or []))
        descriptor = f"{voice.id} {voice.name} {langs}".lower()
        if any(token in descriptor for token in ("arabic", "ar-sa", "ar-eg", "ar_", "naayf", "hoda")):
            return voice.id
    return None


def _find_macos_arabic_voice() -> str | None:
    """Return the name of an installed Arabic macOS voice (e.g. 'Majed'), or None."""
    # `say -v ?` prints one voice per line, e.g. "Majed    ar_001    # مرحبًا! اسمي ماجد."
    listing = subprocess.run(
        ["say", "-v", "?"], capture_output=True, text=True, check=False
    ).stdout
    for line in listing.splitlines():
        parts = line.split("#")[0].split()
        # The last word before '#' is the locale (ar_001, ar_SA, ...); the rest is the name.
        if len(parts) >= 2 and parts[-1].lower().startswith("ar"):
            return " ".join(parts[:-1])
    return None


def _synthesize_with_macos_say(
    text: str, script: str = "eng", speed: float = 1.0
) -> bytes:
    """Synthesize speech with the built-in macOS speech engine (`say` command).

    Why not pyttsx3 on macOS? pyttsx3's macOS driver saves AIFF audio (not WAV), and when
    it runs outside the main thread (as it does inside Streamlit) it returns before any
    audio is written. Calling `say` directly uses the same macOS voices, works from any
    thread, and can write 16-bit PCM WAV that our parser in audio_ops understands.
    """
    rate_wpm = int(round(165 * _clamp_speed(speed)))  # same base rate as the pyttsx3 path
    with tempfile.TemporaryDirectory() as tmp_dir:
        text_path = Path(tmp_dir) / "tts_input.txt"
        wav_path = Path(tmp_dir) / "tts_raw.wav"
        text_path.write_text(text, encoding="utf-8")

        command = [
            "say",
            "-r", str(rate_wpm),  # speaking rate in words per minute
            "-f", str(text_path),  # read the text from a file (safe for long/Arabic text)
            "-o", str(wav_path),  # write audio to a file instead of the speakers
            "--data-format=LEI16@22050",  # little-endian 16-bit PCM WAV at 22.05 kHz
        ]
        if script == "ara":
            arabic_voice = _find_macos_arabic_voice()
            if arabic_voice:
                command += ["-v", arabic_voice]
            else:
                logger.warning(
                    "Arabic text detected, but no Arabic macOS voice is installed "
                    "(add one in System Settings > Accessibility > Spoken Content); "
                    "using default voice."
                )

        subprocess.run(command, check=True, capture_output=True)
        if not wav_path.is_file() or wav_path.stat().st_size <= 44:
            raise RuntimeError("macOS speech engine failed to produce a WAV output file")
        return wav_path.read_bytes()


def _synthesize_with_sapi(
    text: str, script: str = "eng", speed: float = 1.0
) -> bytes:
    """Synthesize spoken audio with the operating system's speech engine (fallback).

    The engine name "sapi" is kept for backwards compatibility with the CLI option, but
    it means "system voice": SAPI5 on Windows, the macOS speech engine on macOS, and
    eSpeak on Linux.
    """
    if sys.platform == "darwin" and shutil.which("say"):
        return _synthesize_with_macos_say(text, script=script, speed=speed)

    engine = pyttsx3.init()
    try:
        clamped_speed = _clamp_speed(speed)
        engine.setProperty("rate", int(round(165 * clamped_speed)))

        if script == "ara":
            voices = engine.getProperty("voices") or []
            arabic_voice_id = _select_arabic_voice(voices)
            if arabic_voice_id:
                engine.setProperty("voice", arabic_voice_id)
            else:
                logger.warning(
                    "Arabic text detected, but no Arabic system voice is installed; "
                    "using default voice."
                )

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "tts_raw.wav"
            engine.save_to_file(text, str(wav_path))
            engine.runAndWait()

            if not wav_path.is_file() or wav_path.stat().st_size == 0:
                raise RuntimeError("TTS engine failed to produce a WAV output file")
            return wav_path.read_bytes()
    finally:
        try:
            engine.stop()
        except Exception:
            pass


def synthesize_wav_bytes(
    text: str,
    script: str = "eng",
    *,
    engine: str = "auto",
    voice: str | None = None,
    speed: float = 1.0,
) -> bytes:
    """Synthesize spoken audio for text and return raw 16-bit PCM WAV bytes."""
    if not text.strip():
        raise ValueError("Cannot synthesize empty text")

    mode = engine.lower().strip()
    if mode not in ("auto", "piper", "sapi"):
        raise ValueError(f"Unsupported TTS engine '{engine}'; expected 'auto', 'piper', or 'sapi'")

    if mode == "sapi":
        return _synthesize_with_sapi(text, script=script, speed=speed)

    if mode == "piper":
        return _synthesize_with_piper(text, script=script, voice=voice, speed=speed)

    try:
        return _synthesize_with_piper(text, script=script, voice=voice, speed=speed)
    except (ImportError, FileNotFoundError) as exc:
        logger.warning(
            "Piper neural TTS unavailable (%s). Install 'piper-tts' and download voices "
            "with 'python -m piper_tts.download_voices --download-dir models/voices "
            "en_US-lessac-high ar_JO-kareem-medium'. Falling back to the system voice "
            "(SAPI5 on Windows, macOS speech on Mac, eSpeak on Linux).",
            exc,
        )
        return _synthesize_with_sapi(text, script=script, speed=speed)
