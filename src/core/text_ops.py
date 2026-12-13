"""Pure-Python OCR text cleanup, normalization, and script detection."""

from __future__ import annotations

import re

_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\n([a-z])")
_INLINE_SPACES_RE = re.compile(r"[ \t]+")
_ARABIC_CLASS = r"\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF"
_STRAY_ARABIC_TOKEN_RE = re.compile(
    rf"(?:^|(?<=[\s.,;:!?()\[\]{{}}\"'\-/]))[{_ARABIC_CLASS}]{{1,2}}(?=$|[\s.,;:!?()\[\]{{}}\"'\-/])"
)
_NOISE_SYMBOLS_RE = re.compile(r"[©®™«»•▪◦|~^_*]+")
_MULTI_DOT_RE = re.compile(r"\.{2,}")
_MULTI_DASH_RE = re.compile(r"-{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;!?])")
_DIRECTIONAL_MARKS_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_TERMINAL_PUNCT = frozenset(".!?:;؟،")


def _is_arabic_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def _is_latin_letter(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def strip_ocr_artifacts(text: str) -> str:
    """Remove control characters and form feeds while keeping newlines and tabs."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_chars: list[str] = []
    for ch in normalized:
        code = ord(ch)
        if ch in ("\n", "\t"):
            cleaned_chars.append(ch)
        elif code < 32 or code == 127 or ch == "\ufeff":
            continue
        else:
            cleaned_chars.append(ch)
    return "".join(cleaned_chars)


def normalize_whitespace(text: str) -> str:
    """Collapse inline spaces and unwrap mid-sentence line breaks."""
    if not text:
        return ""

    lines = [_INLINE_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]

    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line:
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    unwrapped_paragraphs: list[str] = []
    for para_lines in paragraphs:
        joined = "\n".join(para_lines)
        joined = _HYPHEN_WRAP_RE.sub(r"\1\2", joined)
        joined = joined.replace("\n", " ")
        joined = _INLINE_SPACES_RE.sub(" ", joined).strip()
        if joined:
            unwrapped_paragraphs.append(joined)

    return "\n\n".join(unwrapped_paragraphs)


def clean_ocr_text(text: str) -> str:
    """Strip OCR artifacts and normalize whitespace into clean paragraphs."""
    return normalize_whitespace(strip_ocr_artifacts(text))


def detect_script(text: str) -> str:
    """Detect dominant script ('ara', 'eng', or 'unknown') from character counts."""
    arabic_count = 0
    latin_count = 0
    for ch in text:
        if _is_arabic_char(ch):
            arabic_count += 1
        elif _is_latin_letter(ch):
            latin_count += 1

    if arabic_count == 0 and latin_count == 0:
        return "unknown"
    return "ara" if arabic_count > latin_count else "eng"


def prepare_text_for_speech(text: str, script: str = "eng") -> str:
    """Sanitize OCR symbols and ensure natural paragraph pauses for TTS."""
    if not text or not text.strip():
        return ""

    cleaned = _DIRECTIONAL_MARKS_RE.sub("", text)
    cleaned = cleaned.replace("—", ", ")
    cleaned = _NOISE_SYMBOLS_RE.sub(" ", cleaned)
    cleaned = _MULTI_DOT_RE.sub(".", cleaned)
    cleaned = _MULTI_DASH_RE.sub(", ", cleaned)

    if script == "eng":
        cleaned = _STRAY_ARABIC_TOKEN_RE.sub(" ", cleaned)

    paragraphs: list[str] = []
    for raw_para in cleaned.split("\n\n"):
        para = _INLINE_SPACES_RE.sub(" ", raw_para.replace("\n", " ")).strip()
        para = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", para).strip(" ,")
        if not para:
            continue
        if para[-1] not in _TERMINAL_PUNCT:
            para = f"{para}."
        paragraphs.append(para)

    if not paragraphs:
        return text.strip()
    return "\n\n".join(paragraphs)
