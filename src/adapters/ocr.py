"""pytesseract adapter for locating Tesseract and extracting text."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from PIL import Image
import pytesseract

_WINDOWS_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)

# Homebrew install locations on macOS. Apps started from Finder/the Dock (or some IDEs)
# often do not have Homebrew on PATH, so we check these folders directly.
_MACOS_TESSERACT_PATHS = (
    Path("/opt/homebrew/bin/tesseract"),  # Apple Silicon (M1/M2/M3/...) Macs
    Path("/usr/local/bin/tesseract"),  # Intel Macs
)


def find_tesseract_binary() -> str:
    """Locate the Tesseract executable on PATH or standard Windows/macOS install paths."""
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd

    for candidate in (*_WINDOWS_TESSERACT_PATHS, *_MACOS_TESSERACT_PATHS):
        if candidate.is_file():
            return str(candidate)

    raise FileNotFoundError(
        "Tesseract OCR executable not found. Install Tesseract "
        "(macOS: 'brew install tesseract tesseract-lang') or add it to PATH."
    )


def available_languages() -> list[str]:
    """Return the OCR language codes installed for Tesseract (e.g. ['ara', 'eng'])."""
    pytesseract.pytesseract.tesseract_cmd = find_tesseract_binary()
    return pytesseract.get_languages(config="")


def run_ocr(image: Image.Image, lang: str = "eng+ara") -> str:
    """Run Tesseract OCR on a preprocessed Pillow image."""
    pytesseract.pytesseract.tesseract_cmd = find_tesseract_binary()
    return pytesseract.image_to_string(image, lang=lang)
