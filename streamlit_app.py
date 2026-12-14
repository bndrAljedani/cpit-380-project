"""Entry point for the ONLINE copy of the app (Streamlit Community Cloud).

On your own computer, keep using:  streamlit run app.py

The cloud server starts from an empty copy of the GitHub repository. The Piper voice
models are too big for Git (see .gitignore), so this file downloads them once when the
server starts, then runs the normal app. System programs (Tesseract with Arabic data,
eSpeak) are installed by the cloud from packages.txt.
"""
import os
from pathlib import Path
import subprocess
import sys

import streamlit as st

# Tell app.py that this is the online copy (it changes the privacy wording).
os.environ["IMAGE_TO_SPEECH_ONLINE"] = "1"

VOICES = ["en_US-lessac-high", "ar_JO-kareem-medium"]
VOICES_DIR = Path(__file__).resolve().parent / "models" / "voices"


@st.cache_resource(show_spinner="Preparing the voices (first start only, about a minute)...")
def download_voices() -> None:
    """Download any missing Piper voice. Runs once per server, not once per visitor.

    If the download fails, the app still works: "Auto" falls back to the system voice.
    """
    missing = [v for v in VOICES if not (VOICES_DIR / f"{v}.onnx").exists()]
    if missing:
        subprocess.run(
            [sys.executable, "-m", "piper_tts.download_voices",
             "--download-dir", str(VOICES_DIR), *missing],
            check=False,
        )


download_voices()

import app  # noqa: E402  (imported after the environment variable is set)

app.main()
