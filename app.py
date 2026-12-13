"""Streamlit GUI for the offline Image-to-Speech application.

Run it from the project root with:

    streamlit run app.py

The GUI reuses the same building blocks as the CLI (src/adapters and src/core).
It does NOT contain any image/text/audio algorithms of its own; it only calls the
existing functions step by step so every stage can be shown and timed.
"""

from __future__ import annotations

import html
import io
from pathlib import Path
import sys
import time

from PIL import Image, UnidentifiedImageError
import pytesseract
import streamlit as st

from src.adapters.image_io import SUPPORTED_EXTENSIONS, grayscale_to_pil, load_image_rgb
from src.adapters.ocr import available_languages, run_ocr
from src.adapters.tts import (
    DEFAULT_PIPER_VOICES,
    piper_voice_available,
    synthesize_wav_bytes,
)
from src.core.audio_ops import postprocess_wav_bytes
from src.core.image_ops import (
    ensure_dark_text_on_light,
    impulse_denoise_3x3,
    otsu_threshold,
    stretch_contrast,
    to_grayscale,
)
from src.core.text_ops import clean_ocr_text, detect_script, prepare_text_for_speech

# ---------------------------------------------------------------------------------------
# Settings shown in the sidebar
# ---------------------------------------------------------------------------------------

LANGUAGE_OPTIONS = {
    "eng+ara": "English + Arabic (eng+ara)",
    "eng": "English (eng)",
    "ara": "Arabic (ara)",
}

ENGINE_OPTIONS = {
    "auto": "auto: Piper neural voice, else system voice",
    "piper": "piper: Piper neural voice only",
    "sapi": "sapi: system voice (SAPI5 / macOS speech / eSpeak)",
}

# File types for the uploader, e.g. ["bmp", "jpeg", "jpg", ...] (without the dot).
UPLOAD_TYPES = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)

PIPER_DOWNLOAD_COMMAND = (
    "python -m piper_tts.download_voices --download-dir models/voices "
    "en_US-lessac-high ar_JO-kareem-medium"
)


class FriendlyError(Exception):
    """An error with a plain-language message and an optional command that fixes it."""

    def __init__(self, message: str, fix: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.fix = fix


# ---------------------------------------------------------------------------------------
# Processing (no Streamlit calls here, so this part can be tested on its own)
# ---------------------------------------------------------------------------------------

def preprocess_with_stages(
    width: int, height: int, rgb_bytes: bytes
) -> dict[str, bytearray]:
    """Run the image preprocessing steps one by one and keep every intermediate result.

    This calls the same functions, in the same order, as preprocess_image() in
    src/core/image_ops.py. We call them separately only so the GUI can display each stage.
    """
    gray = to_grayscale(width, height, rgb_bytes)
    stretched = stretch_contrast(gray)
    denoised = impulse_denoise_3x3(width, height, stretched)
    binary = ensure_dark_text_on_light(otsu_threshold(denoised))
    return {
        "Grayscale": gray,
        "Contrast-stretched": stretched,
        "Denoised": denoised,
        "Final binary": binary,
    }


def _install_hint(package: str) -> str:
    """Return the Tesseract install command for the current operating system."""
    if sys.platform == "darwin":
        return "brew install tesseract tesseract-lang"
    if sys.platform.startswith("win"):
        return "winget install UB-Mannheim.TesseractOCR"
    return f"sudo apt install {package}"


def check_ocr_ready(lang: str) -> None:
    """Raise FriendlyError if Tesseract or one of the requested languages is missing."""
    try:
        installed = available_languages()
    except FileNotFoundError:
        raise FriendlyError(
            "Tesseract OCR is not installed (or could not be found). "
            "Install it, then restart the app.",
            fix=_install_hint("tesseract-ocr tesseract-ocr-ara"),
        )

    for code in lang.split("+"):
        if code in installed:
            continue
        if code == "ara":
            message = (
                "The Arabic OCR language data (ara) is not installed for Tesseract. "
                "Install it, or choose 'English (eng)' in the sidebar."
            )
            if sys.platform.startswith("win"):
                message += (
                    " On Windows: re-run the Tesseract installer and tick Arabic under "
                    "'Additional language data', or copy ara.traineddata into the "
                    "Tesseract 'tessdata' folder."
                )
            raise FriendlyError(message, fix=_install_hint("tesseract-ocr-ara"))
        raise FriendlyError(
            f"The OCR language data '{code}' is not installed for Tesseract.",
            fix=_install_hint(f"tesseract-ocr-{code}"),
        )


def convert_image(
    image_bytes: bytes, lang: str, engine: str, speed: float
) -> dict:
    """Run the full Image-to-Speech pipeline and return every result the GUI shows.

    The steps match process_image() in src/pipeline.py:
    load -> preprocess -> OCR -> text cleanup -> TTS -> audio post-processing.
    """
    timings: dict[str, float] = {}
    notes: list[str] = []

    # 1) Load: decode the image to RGB bytes (wide images are downscaled to 1400 px).
    start = time.perf_counter()
    try:
        # load_image_rgb() accepts anything Pillow can open, including an in-memory file.
        width, height, rgb_bytes = load_image_rgb(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError):
        raise FriendlyError("This file could not be read as an image. Please try another file.")
    timings["Load"] = time.perf_counter() - start

    # 2) Preprocess: our own pixel algorithms, keeping each stage for display.
    start = time.perf_counter()
    stages = preprocess_with_stages(width, height, rgb_bytes)
    timings["Preprocess"] = time.perf_counter() - start

    # 3) OCR with Tesseract on the final binary image.
    start = time.perf_counter()
    check_ocr_ready(lang)
    ocr_image = grayscale_to_pil(width, height, stages["Final binary"])
    try:
        raw_text = run_ocr(ocr_image, lang=lang)
    except pytesseract.TesseractError as exc:
        raise FriendlyError(f"Tesseract could not read this image: {exc.message}")
    timings["OCR"] = time.perf_counter() - start

    # 4) Text cleanup and script detection (English / Arabic).
    start = time.perf_counter()
    text = clean_ocr_text(raw_text)
    script = detect_script(text)
    timings["Text cleanup"] = time.perf_counter() - start

    result = {
        "width": width,
        "height": height,
        "original": Image.frombytes("RGB", (width, height), rgb_bytes),
        "stages": {name: grayscale_to_pil(width, height, data) for name, data in stages.items()},
        "text": text,
        "script": script,
        "wav": None,
        "voice": None,
        "timings": timings,
        "notes": notes,
    }
    if not text:
        return result  # nothing to speak

    # 5) Text-to-speech. First decide which voice will be used, so we can explain it.
    piper_ready = piper_voice_available(script)
    voice_name = DEFAULT_PIPER_VOICES.get(script, DEFAULT_PIPER_VOICES["eng"])
    if engine == "piper" and not piper_ready:
        raise FriendlyError(
            f"The Piper voice model '{voice_name}' was not found in models/voices/. "
            "Download the voices once (needs internet), or choose 'auto' or 'sapi' "
            "in the sidebar to use the system voice.",
            fix=PIPER_DOWNLOAD_COMMAND,
        )
    if engine == "auto" and not piper_ready:
        notes.append(
            f"Piper voice '{voice_name}' is not downloaded, so the system voice was used. "
            f"For a more natural voice run: {PIPER_DOWNLOAD_COMMAND}"
        )
    result["voice"] = (
        f"Piper neural voice ({voice_name})"
        if engine == "piper" or (engine == "auto" and piper_ready)
        else "System voice (SAPI5 / macOS speech / eSpeak)"
    )

    start = time.perf_counter()
    speech_text = prepare_text_for_speech(text, script=script)
    try:
        raw_wav = synthesize_wav_bytes(speech_text, script=script, engine=engine, speed=speed)
    except ImportError:
        raise FriendlyError(
            "The Piper TTS package is not installed. Install the requirements, or choose "
            "'sapi' in the sidebar.",
            fix="pip install -r requirements.txt",
        )
    except Exception as exc:  # any other TTS problem: show it instead of crashing
        raise FriendlyError(f"Speech synthesis failed: {exc}")
    timings["TTS"] = time.perf_counter() - start

    # 6) Audio post-processing: our own DSP (DC removal, 80 Hz HPF, trim, RMS norm, fades).
    start = time.perf_counter()
    result["wav"] = postprocess_wav_bytes(raw_wav)
    timings["Audio post-processing"] = time.perf_counter() - start
    return result


# ---------------------------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------------------------

BASE_CSS = """
<style>
.ocr-text {
    font-size: 1.15rem; line-height: 1.8; padding: 1rem 1.2rem;
    border: 1px solid rgba(128, 128, 128, 0.4); border-radius: 0.5rem;
    white-space: pre-wrap;
}
</style>
"""

# Extra styles for accessibility mode: bigger text everywhere, big full-width buttons.
ACCESSIBILITY_CSS = """
<style>
html { font-size: 21px; }
.stMarkdown p, .stMarkdown li, label, .stCaption, [data-testid="stMetricValue"] {
    font-size: 1.25rem !important;
}
h1 { font-size: 2.6rem !important; }
.stButton button, .stDownloadButton button {
    width: 100%; min-height: 3.6rem; border-width: 3px;
}
.stButton button p, .stDownloadButton button p {
    font-size: 1.4rem !important; font-weight: 700;
}
.ocr-text { font-size: 1.7rem; line-height: 2; }
</style>
"""

STAGE_CAPTIONS = {
    "Original": "Input image (downscaled if wider than 1400 px)",
    "Grayscale": "Y = 0.299 R + 0.587 G + 0.114 B",
    "Contrast-stretched": "Min-max stretch to the full 0-255 range",
    "Denoised": "3x3 impulse (salt-and-pepper) filter",
    "Final binary": "Otsu threshold + dark-text polarity fix",
}


def show_error(error: FriendlyError) -> None:
    st.error(error.message, icon="⚠️")
    if error.fix:
        st.markdown("**How to fix it** (run in a terminal, then restart the app):")
        st.code(error.fix, language="bash")


def show_result(result: dict, file_stem: str, accessibility: bool) -> None:
    """Display stages, text, audio, downloads and timings for a finished conversion."""
    # --- Image processing stages, side by side ---
    st.subheader("1. Image processing stages")
    images = {"Original": result["original"], **result["stages"]}
    for column, (name, img) in zip(st.columns(len(images)), images.items()):
        with column:
            st.image(img, caption=f"{name}: {STAGE_CAPTIONS[name]}")
    st.caption(f"Processed size: {result['width']} x {result['height']} pixels")

    # --- Extracted text ---
    st.subheader("2. Extracted text")
    script = result["script"]
    script_names = {"eng": "English (Latin script)", "ara": "Arabic script", "unknown": "Unknown"}
    st.markdown(f"**Detected script:** {script_names.get(script, script)}")

    if not result["text"]:
        st.warning(
            "No text was found in this image. Try a clearer, larger, or better-lit photo "
            "of printed text (handwriting is not supported)."
        )
    else:
        # Arabic is shown right-to-left; the lang attribute helps screen readers.
        direction, lang_attr = ("rtl", "ar") if script == "ara" else ("ltr", "en")
        st.markdown(
            f'<div class="ocr-text" dir="{direction}" lang="{lang_attr}">'
            f"{html.escape(result['text'])}</div>",
            unsafe_allow_html=True,
        )

    # --- Audio ---
    if result["wav"]:
        st.subheader("3. Speech audio")
        st.caption(f"Voice: {result['voice']}")
        for note in result["notes"]:
            st.info(note)
        # Auto-play only once, right after a conversion (not on every page refresh).
        autoplay = accessibility and st.session_state.pop("autoplay_pending", False)
        st.audio(result["wav"], format="audio/wav", autoplay=autoplay)

    # --- Downloads ---
    if result["text"]:
        col_txt, col_wav = st.columns(2)
        with col_txt:
            st.download_button(
                "Download text (.txt)",
                data=result["text"].encode("utf-8"),
                file_name=f"{file_stem}.txt",
                mime="text/plain",
                on_click="ignore",  # do not re-run the app when downloading
                width="stretch",
            )
        if result["wav"]:
            with col_wav:
                st.download_button(
                    "Download audio (.wav)",
                    data=result["wav"],
                    file_name=f"{file_stem}.wav",
                    mime="audio/wav",
                    on_click="ignore",
                    width="stretch",
                )

    # --- Processing time per stage ---
    st.subheader("4. Processing time")
    timings = list(result["timings"].items())
    for row_start in range(0, len(timings), 3):  # 3 stages per row so labels fit
        row = timings[row_start : row_start + 3]
        for column, (stage, seconds) in zip(st.columns(3), row):
            column.metric(stage, f"{seconds:.2f} s")
    st.caption(f"Total: {sum(seconds for _, seconds in timings):.2f} s")


def main() -> None:
    st.set_page_config(page_title="Image to Speech", page_icon="🔊", layout="wide")

    # --- Sidebar options ---
    with st.sidebar:
        st.header("Settings")
        accessibility = st.toggle(
            "Accessibility mode",
            help="Larger text and buttons, and the audio plays automatically after conversion.",
        )
        lang = st.selectbox(
            "OCR language", list(LANGUAGE_OPTIONS), format_func=LANGUAGE_OPTIONS.get
        )
        engine = st.selectbox(
            "TTS engine", list(ENGINE_OPTIONS), format_func=ENGINE_OPTIONS.get
        )
        speed = st.slider("Speech speed", min_value=0.5, max_value=2.0, value=1.0, step=0.1)

    st.markdown(BASE_CSS, unsafe_allow_html=True)
    if accessibility:
        st.markdown(ACCESSIBILITY_CSS, unsafe_allow_html=True)

    st.title("🔊 Image to Speech")
    st.write(
        "Upload a photo or scan of printed English or Arabic text. The app cleans the "
        "image, reads the text with OCR, and speaks it aloud. Everything runs offline."
    )

    uploaded = st.file_uploader("Choose an image", type=UPLOAD_TYPES)
    if uploaded is None:
        st.session_state.pop("result", None)
        st.info("Supported formats: " + ", ".join(UPLOAD_TYPES))
        return

    # Forget the previous result when a different file is uploaded.
    saved = st.session_state.get("result")
    if saved and saved["file_id"] != uploaded.file_id:
        st.session_state.pop("result")

    st.image(uploaded, caption=f"Uploaded: {uploaded.name}", width=500)

    button_width = "stretch" if accessibility else "content"  # big button in accessibility mode
    if st.button("Convert to speech", type="primary", width=button_width):
        with st.spinner("Converting image to speech... (large images take a few seconds)"):
            try:
                result = convert_image(uploaded.getvalue(), lang, engine, speed)
            except FriendlyError as error:
                st.session_state.pop("result", None)
                show_error(error)
                return
        result["file_id"] = uploaded.file_id
        st.session_state["result"] = result
        st.session_state["autoplay_pending"] = True

    if "result" in st.session_state:
        show_result(st.session_state["result"], Path(uploaded.name).stem, accessibility)


# Streamlit runs this file as "__main__". Importing it (e.g. from tests) does not start the UI.
if __name__ == "__main__":
    main()
