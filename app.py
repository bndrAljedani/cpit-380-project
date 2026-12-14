"""Streamlit GUI for the offline Image-to-Speech application.

Run it from the project root with:

    streamlit run app.py

The GUI reuses the same building blocks as the CLI (src/adapters and src/core).
It does NOT contain any image/text/audio algorithms of its own; it only calls the
existing functions step by step so every stage can be shown and timed.

Where things are:
    app.py               processing steps + page layout (this file)
    ui/components.py     small functions that build the HTML pieces of the page
    ui/charts.py         matplotlib waveform and histogram images
    assets/styles.css    the visual design; assets/accessible.css for accessibility mode
    assets/player.js     audio player behaviour; assets/copy.js for the Copy button
    .streamlit/config.toml  base theme colours and the font
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import sys
import time
from typing import Callable
import uuid

from PIL import Image, ImageOps, UnidentifiedImageError
import pytesseract
import streamlit as st

from src.adapters.image_io import SUPPORTED_EXTENSIONS, grayscale_to_pil, load_image_rgb
from src.adapters.ocr import available_languages, run_ocr
from src.adapters.tts import (
    DEFAULT_PIPER_VOICES,
    piper_voice_available,
    synthesize_wav_bytes,
)
from src.core.audio_ops import parse_wav, postprocess_wav_bytes
from src.core.image_ops import (
    ensure_dark_text_on_light,
    impulse_denoise_3x3,
    otsu_threshold,
    stretch_contrast,
    to_grayscale,
)
from src.core.text_ops import clean_ocr_text, detect_script, prepare_text_for_speech
from ui import components as ui
from ui.charts import ACCENT, FAINT, histogram_png, waveform_envelope, waveform_png

# ---------------------------------------------------------------------------------------
# Settings and labels
# ---------------------------------------------------------------------------------------

# True when this is the online copy (streamlit_app.py sets this before importing app.py).
# The processing is the same, but the image is sent to the server, so the privacy wording
# "nothing leaves your device" must change.
ONLINE_DEMO = os.environ.get("IMAGE_TO_SPEECH_ONLINE") == "1"

LANGUAGE_OPTIONS = {
    "eng+ara": "English + Arabic",
    "eng": "English",
    "ara": "Arabic",
}

ENGINE_OPTIONS = {
    "auto": "Auto (best available)",
    "piper": "Piper neural voice",
    "sapi": "System voice",
}

# File types for the uploader, e.g. ["bmp", "jpeg", "jpg", ...] (without the dot).
UPLOAD_TYPES = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)

PIPER_DOWNLOAD_COMMAND = (
    "python -m piper_tts.download_voices --download-dir models/voices "
    "en_US-lessac-high ar_JO-kareem-medium"
)

# The six pipeline steps, in order: (short label, status sentence for the stepper).
# The labels are also the keys of the timings dictionary.
STEPS = [
    ("Load", "Loading the image"),
    ("Preprocess", "Cleaning up the image"),
    ("OCR", "Reading the text with OCR"),
    ("Clean text", "Tidying up the text"),
    ("Speech", "Generating speech"),
    ("Audio polish", "Polishing the audio"),
]

# Image stages shown in "How it works": (stage name, short title, technical detail).
STAGE_INFO = [
    ("Original", "Original", "Input image, at most 1400 px wide"),
    ("Grayscale", "Grayscale", "Y = 0.299 R + 0.587 G + 0.114 B"),
    ("Contrast-stretched", "Contrast", "Min-max stretch to the full 0-255 range"),
    ("Denoised", "Denoise", "3x3 impulse filter removes isolated specks"),
    ("Final binary", "Binary", "Otsu threshold, then dark text on light"),
]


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
    "Otsu" is the thresholded image before the polarity fix; we keep it to find the
    threshold value for the histogram.
    """
    gray = to_grayscale(width, height, rgb_bytes)
    stretched = stretch_contrast(gray)
    denoised = impulse_denoise_3x3(width, height, stretched)
    otsu = otsu_threshold(denoised)
    binary = ensure_dark_text_on_light(otsu)
    return {
        "Grayscale": gray,
        "Contrast-stretched": stretched,
        "Denoised": denoised,
        "Otsu": otsu,
        "Final binary": binary,
    }


def find_otsu_threshold(gray_bytes: bytes, otsu_bytes: bytes) -> int | None:
    """Return the threshold t that otsu_threshold() chose, or None if there is none.

    otsu_threshold() only returns the black/white image, not t itself. But it turns every
    pixel with value <= t black (0) and every other pixel white (255). So t is simply the
    brightest grey value that became black.
    """
    black_values = [value for value, out in zip(gray_bytes, otsu_bytes) if out == 0]
    if not black_values or len(black_values) == len(gray_bytes):
        return None  # all black or all white: the image had a single grey level
    return max(black_values)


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
                "Install it, or choose 'English' as the reading language."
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
    image_bytes: bytes,
    lang: str,
    engine: str,
    speed: float,
    on_step: Callable[[int], None] | None = None,
) -> dict:
    """Run the full Image-to-Speech pipeline and return every result the GUI shows.

    The steps match process_image() in src/pipeline.py:
    load -> preprocess -> OCR -> text cleanup -> TTS -> audio post-processing.
    on_step(i) is called when step i of STEPS starts (the GUI uses it for the stepper).
    """
    timings: dict[str, float] = {}
    notes: list[str] = []

    def start_step(index: int) -> float:
        if on_step:
            on_step(index)
        return time.perf_counter()

    # 1) Load: decode the image to RGB bytes (wide images are downscaled to 1400 px).
    start = start_step(0)
    try:
        # load_image_rgb() accepts anything Pillow can open, including an in-memory file.
        width, height, rgb_bytes = load_image_rgb(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError):
        raise FriendlyError("This file could not be read as an image. Please try another file.")
    timings["Load"] = time.perf_counter() - start

    # 2) Preprocess: our own pixel algorithms, keeping each stage for display.
    start = start_step(1)
    stages = preprocess_with_stages(width, height, rgb_bytes)
    timings["Preprocess"] = time.perf_counter() - start

    # 3) OCR with Tesseract on the final binary image.
    start = start_step(2)
    check_ocr_ready(lang)
    ocr_image = grayscale_to_pil(width, height, stages["Final binary"])
    try:
        raw_text = run_ocr(ocr_image, lang=lang)
    except pytesseract.TesseractError as exc:
        raise FriendlyError(f"Tesseract could not read this image: {exc.message}")
    timings["OCR"] = time.perf_counter() - start

    # 4) Text cleanup and script detection (English / Arabic).
    start = start_step(3)
    text = clean_ocr_text(raw_text)
    script = detect_script(text)
    timings["Clean text"] = time.perf_counter() - start

    denoised_image = grayscale_to_pil(width, height, stages["Denoised"])
    result = {
        "width": width,
        "height": height,
        "original": Image.frombytes("RGB", (width, height), rgb_bytes),
        "stages": {name: grayscale_to_pil(width, height, data) for name, data in stages.items()},
        # For the histogram in "How it works" (display only, not part of the pipeline):
        "histogram": denoised_image.histogram(),
        "otsu_threshold": find_otsu_threshold(stages["Denoised"], stages["Otsu"]),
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
    start = start_step(4)
    piper_ready = piper_voice_available(script)
    voice_name = DEFAULT_PIPER_VOICES.get(script, DEFAULT_PIPER_VOICES["eng"])
    if engine == "piper" and not piper_ready:
        raise FriendlyError(
            f"The Piper voice model '{voice_name}' was not found in models/voices/. "
            "Download the voices once (needs internet), or choose 'Auto' or "
            "'System voice' as the voice engine.",
            fix=PIPER_DOWNLOAD_COMMAND,
        )
    if engine == "auto" and not piper_ready:
        notes.append(
            f"Piper voice '{voice_name}' is not downloaded, so the system voice was used. "
            f"For a more natural voice run: {PIPER_DOWNLOAD_COMMAND}"
        )
    result["voice"] = (
        f"Piper · {voice_name}"
        if engine == "piper" or (engine == "auto" and piper_ready)
        else "System voice"
    )

    speech_text = prepare_text_for_speech(text, script=script)
    try:
        raw_wav = synthesize_wav_bytes(speech_text, script=script, engine=engine, speed=speed)
    except ImportError:
        raise FriendlyError(
            "The Piper TTS package is not installed. Install the requirements, or choose "
            "'System voice' as the voice engine.",
            fix="pip install -r requirements.txt",
        )
    except Exception as exc:  # any other TTS problem: show it instead of crashing
        raise FriendlyError(f"Speech synthesis failed: {exc}")
    timings["Speech"] = time.perf_counter() - start

    # 6) Audio post-processing: our own DSP (DC removal, 80 Hz HPF, trim, RMS norm, fades).
    start = start_step(5)
    result["wav"] = postprocess_wav_bytes(raw_wav)
    timings["Audio polish"] = time.perf_counter() - start
    return result


# ---------------------------------------------------------------------------------------
# Preparing pictures for the page
# ---------------------------------------------------------------------------------------

def image_data_url(img: Image.Image, max_width: int | None = None) -> str:
    """Encode a Pillow image for the page. Black/white images as PNG, others as JPEG."""
    if max_width and img.width > max_width:
        img = img.copy()
        img.thumbnail((max_width, max_width * 10))
    buffer = io.BytesIO()
    # getcolors(2) lists the colours if there are at most 2 of them (else None).
    colors = img.getcolors(2) if img.mode == "L" else None
    if colors and {value for _, value in colors} <= {0, 255}:  # black/white: small, sharp PNG
        img.convert("1").save(buffer, format="PNG")
        return ui.data_url(buffer.getvalue(), "image/png")
    img.convert("RGB").save(buffer, format="JPEG", quality=88)
    return ui.data_url(buffer.getvalue(), "image/jpeg")


@st.cache_data(max_entries=8, show_spinner=False)
def make_preview(image_bytes: bytes) -> tuple[str, int, int, str] | None:
    """Small thumbnail + size + format of the chosen image (None if it is not an image)."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            file_type = opened.format or "Image"
            img = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None
    width, height = img.size
    return image_data_url(img, max_width=360), width, height, file_type


def build_visuals(result: dict) -> dict:
    """Make everything the result page draws (done once, right after converting)."""
    visuals: dict = {"token": uuid.uuid4().hex[:8]}  # unique id for this conversion

    if result["wav"]:
        rate, channels, samples = parse_wav(result["wav"])
        visuals["duration"] = len(samples) / channels / rate
        envelope = waveform_envelope(result["wav"])
        visuals["wave_dim"] = waveform_png(envelope, FAINT)
        visuals["wave_lit"] = waveform_png(envelope, ACCENT)

    images = {"Original": result["original"], **result["stages"]}
    visuals["stages"] = [
        {
            "title": title,
            "detail": detail,
            "alt": f"{title} stage of the image",
            "thumb": image_data_url(images[name], max_width=420),
            "full": image_data_url(images[name]),
        }
        for name, title, detail in STAGE_INFO
    ]
    visuals["histogram"] = histogram_png(result["histogram"], result["otsu_threshold"])
    return visuals


# ---------------------------------------------------------------------------------------
# Page sections
# ---------------------------------------------------------------------------------------

def load_styles(accessible: bool) -> None:
    """Add our CSS to the page. Both blocks are always added (the second may be empty) so
    the page layout does not shift when accessibility mode is switched on or off."""
    st.html(f"<style>{ui.read_asset('styles.css')}</style>")
    st.html(f"<style>{ui.read_asset('accessible.css') if accessible else ''}</style>")


def render_sidebar() -> tuple[str, str, float]:
    with st.sidebar:
        st.html('<p class="side-title">Settings</p>')

        st.html('<p class="side-label">Reading</p>')
        lang = st.selectbox(
            "Language",
            list(LANGUAGE_OPTIONS),
            format_func=LANGUAGE_OPTIONS.get,
            help="The language Tesseract OCR reads. Choose English + Arabic if unsure.",
        )

        st.html('<p class="side-label">Voice</p>')
        engine = st.selectbox(
            "Engine",
            list(ENGINE_OPTIONS),
            format_func=ENGINE_OPTIONS.get,
            help="Auto uses the natural Piper voice when it is downloaded, otherwise the "
                 "computer's built-in voice (SAPI5 / macOS speech / eSpeak).",
        )
        speed = st.slider(
            "Speed", min_value=0.5, max_value=2.0, value=1.0, step=0.1, format="%.1f×",
            help="1.0× is normal speed.",
        )

        if ONLINE_DEMO:
            st.html('<p class="side-note">Online demo: your image is processed on the '
                    'server and is not stored. Run the app locally to keep everything '
                    'on your own device.</p>')
        else:
            st.html('<p class="side-note">Everything runs on this device. '
                    'Your images and text are never uploaded.</p>')
    return lang, engine, speed


def render_input_card(settings_line: str):
    """The card with the upload/camera input, a preview and the Convert button.

    Returns (chosen image file or None, True if Convert was clicked).
    """
    with st.container(key="input_card", gap="medium"):
        source = st.segmented_control(
            "Image source",
            ["upload", "camera"],
            format_func={"upload": ":material/upload: Upload image",
                         "camera": ":material/photo_camera: Take photo"}.get,
            default="upload",
            required=True,
            key="source",
            label_visibility="collapsed",
        )
        if source == "camera":
            image = st.camera_input("Take a photo of printed text", key="camera")
        else:
            image = st.file_uploader(
                "Choose an image of printed text",
                type=UPLOAD_TYPES,
                key="upload",
                label_visibility="collapsed",
            )

        if image is not None:
            preview = make_preview(image.getvalue())
            if preview:
                image_url, width, height, file_type = preview
                st.html(ui.preview_html(image_url, width, height, file_type, settings_line))

        clicked = st.button(
            "Convert to speech",
            type="primary",
            icon=":material/graphic_eq:",
            width="stretch",
            disabled=image is None,
            key="convert",
        )
    return image, clicked


def show_error(error: FriendlyError) -> None:
    st.error(error.message, icon=":material/error:")
    if error.fix:
        st.markdown("**How to fix it** (run in a terminal, then restart the app):")
        st.code(error.fix, language="bash")


def render_result(result: dict, file_stem: str) -> None:
    """Result first: the audio card with downloads, then the extracted text."""
    visuals = result["visuals"]
    token = visuals["token"]
    st.html(ui.section_label("Result"))

    if not result["text"]:
        st.html(ui.empty_result_html())
        return

    with st.container(key="audio_card", gap="small"):
        st.html(
            ui.player_html(token, result["wav"], visuals["duration"], result["voice"],
                           visuals["wave_dim"], visuals["wave_lit"]),
            unsafe_allow_javascript=True,
        )
        with st.container(horizontal=True, key="downloads", gap="small"):
            st.download_button(
                "Download text (.txt)",
                data=result["text"].encode("utf-8"),
                file_name=f"{file_stem}.txt",
                mime="text/plain",
                icon=":material/download:",
                on_click="ignore",  # do not re-run the app when downloading
            )
            st.download_button(
                "Download audio (.wav)",
                data=result["wav"],
                file_name=f"{file_stem}.wav",
                mime="audio/wav",
                icon=":material/download:",
                on_click="ignore",
            )
    for note in result["notes"]:
        st.info(note, icon=":material/info:")

    st.html(ui.reading_card_html(token, result["text"], result["script"]),
            unsafe_allow_javascript=True)


def render_how_it_works(result: dict) -> None:
    """The course-demo section: image stages, Otsu histogram and timings."""
    visuals = result["visuals"]
    st.html(ui.section_label("Under the hood"))
    with st.expander("How it works", expanded=True):
        st.html('<p class="how-intro">The image is cleaned in five steps before OCR. '
                'Click a stage to enlarge it.</p>')
        aspect_ratio = result["width"] / result["height"]
        st.html(ui.pipeline_html(visuals["token"], visuals["stages"], aspect_ratio),
                unsafe_allow_javascript=True)
        st.html(ui.histogram_html(visuals["histogram"], result["otsu_threshold"]))
    st.html(ui.timings_html(result["timings"]))


# ---------------------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Image to Speech", page_icon=":material/graphic_eq:",
                       layout="centered")

    accessible = st.session_state.get("a11y", False)
    load_styles(accessible)
    lang, engine, speed = render_sidebar()

    with st.container(horizontal=True, horizontal_alignment="right", key="topbar"):
        st.toggle(
            "Accessibility mode",
            key="a11y",
            help="High contrast, larger text and buttons, and the speech plays "
                 "automatically after converting.",
        )
    st.html(ui.hero_html(online=ONLINE_DEMO))

    settings_line = f"{LANGUAGE_OPTIONS[lang]} · {ENGINE_OPTIONS[engine]} · {speed:.1f}×"
    image, clicked = render_input_card(settings_line)
    progress_slot = st.empty()  # the stepper appears here while converting

    # Forget the previous result when the image is removed or a different one is chosen.
    saved = st.session_state.get("result")
    if saved and (image is None or saved["file_id"] != image.file_id):
        st.session_state.pop("result")

    if clicked and image is not None:
        def show_step(index: int) -> None:
            progress_slot.html(ui.stepper_html(STEPS, index))

        try:
            result = convert_image(image.getvalue(), lang, engine, speed, on_step=show_step)
            show_step(len(STEPS))  # all steps done while the result page is prepared
            result["visuals"] = build_visuals(result)
        except FriendlyError as error:
            st.session_state.pop("result", None)
            with progress_slot.container():
                show_error(error)
        else:
            progress_slot.empty()
            result["file_id"] = image.file_id
            st.session_state["result"] = result
            st.session_state["autoplay_pending"] = True

    result = st.session_state.get("result")
    if result:
        render_result(result, Path(image.name).stem or "speech")
        if not accessible:  # keep the screen simple in accessibility mode
            render_how_it_works(result)

    # In accessibility mode the speech starts by itself, once, right after converting.
    autoplay = st.session_state.pop("autoplay_pending", False)
    if autoplay and accessible and result and result["wav"]:
        st.html(ui.autoplay_html(result["visuals"]["token"]), unsafe_allow_javascript=True)


# Streamlit runs this file as "__main__". Importing it (e.g. from tests) does not start the UI.
if __name__ == "__main__":
    main()
