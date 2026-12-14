# Image-to-Speech (`cpit-380-project`)

A 100% offline Python multimedia application that extracts printed English and Arabic text from images using OCR and synthesizes post-processed spoken WAV audio. It has a **Streamlit graphical interface** (`app.py`, with an accessibility mode for visually impaired users) and a **command-line interface** (`main.py`) for batch processing.

## Features

- **Graphical Interface (`app.py`):** Upload an image, see every image-processing stage side by side, read the extracted text (Arabic shown right-to-left), play and download the audio, and see the processing time of each stage. **Accessibility mode** enlarges text and buttons and plays the audio automatically.
- **Flexible Input:** Process a single image file or an entire folder of images (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`).
- **Bilingual OCR (`eng+ara`):** Extracts printed English and Arabic text via Tesseract OCR with automatic dominant-script detection.
- **Offline Neural TTS with Fallback:** Synthesizes natural speech using offline Piper ONNX voices (`en_US-lessac-high`, `ar_JO-kareem-medium`), with automatic fallback to the operating system's voice (Windows SAPI5 via `pyttsx3`, the macOS speech engine via `say`, or eSpeak via `pyttsx3` on Linux).
- **Custom Pure-Python Signal Processing (`src/core/`):**
  - **Image preprocessing (`src/core/image_ops.py`):** Luminance grayscale conversion, min–max contrast stretching, 3×3 impulse denoising, Otsu binarization, and automatic dark-mode polarity inversion.
  - **Text normalization (`src/core/text_ops.py`):** Control-character stripping, mid-sentence line-break unwrapping, stray artifact cleanup, script detection, and speech-ready punctuation formatting.
  - **WAV audio DSP (`src/core/audio_ops.py`):** Raw 16-bit PCM RIFF/WAV parsing and writing, DC offset removal, 80 Hz high-pass filtering, adaptive silence trimming, soft-knee RMS loudness normalization, and 15 ms fade-in/fade-out.
- **Batch Error Isolation:** In directory mode, non-image files are ignored and per-image errors are logged without stopping the rest of the batch.

---

## Installation on a New Machine

Requires **Python 3.10 or newer** (developed and verified on Python 3.12 and 3.14). Internet is only needed during installation; the app itself runs completely offline.

### macOS (Apple Silicon or Intel)

1. **Install Homebrew** (if you do not have it) from <https://brew.sh>, then install Python and Tesseract OCR with English + Arabic language data:
   ```bash
   brew install python tesseract tesseract-lang
   ```
   The app also finds Tesseract automatically in the Homebrew folders `/opt/homebrew/bin` (Apple Silicon) and `/usr/local/bin` (Intel), even when they are not on `PATH`.

2. **Create a virtual environment and install the Python packages:**
   ```bash
   cd path/to/cpit-380-project
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **(Optional) Arabic system voice:** the fallback voice on macOS is the built-in speech engine. For Arabic it uses the *Majed* voice; if it is missing, add it in *System Settings → Accessibility → Spoken Content → System Voice → Manage Voices*.

### Windows

1. **Install Tesseract OCR:**
   ```powershell
   winget install UB-Mannheim.TesseractOCR
   ```
   Or use the UB Mannheim Windows installer. During setup, select **Arabic (`ara`)** under *Additional language data* if you need Arabic OCR (or copy `ara.traineddata` into `C:\Program Files\Tesseract-OCR\tessdata\`).

   The application automatically searches `PATH`, the `TESSERACT_CMD` environment variable, `C:\Program Files\Tesseract-OCR\tesseract.exe`, and `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`.

2. **Create a virtual environment and install the Python packages (PowerShell):**
   ```powershell
   cd path\to\cpit-380-project
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Linux (Debian/Ubuntu)

1. **Install Tesseract OCR** (and `espeak-ng`, used by the system-voice fallback):
   ```bash
   sudo apt update
   sudo apt install tesseract-ocr tesseract-ocr-ara espeak-ng python3-venv
   ```

2. **Create a virtual environment and install the Python packages:**
   ```bash
   cd path/to/cpit-380-project
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Verify Tesseract (all systems)

```bash
tesseract --version
tesseract --list-langs
```

Confirm that `eng` (and `ara` for Arabic support) appear in the language list.

### Download the Offline Piper Voice Models (all systems)

Piper neural voices are stored in `models/voices/` (each voice is a `.onnx` model file plus its matching `.onnx.json` config file). The `.onnx` files are large (≈180 MB in total) and are **not stored in Git** (see `.gitignore`), so download the default English and Arabic voices once after cloning:

```bash
python -m piper_tts.download_voices --download-dir models/voices en_US-lessac-high ar_JO-kareem-medium
```

> **Note:** This step is optional. Without the Piper models, `auto` mode falls back to the operating system's voice automatically (or choose the `sapi` engine).

### Generate the Sample Images (optional)

The `images/` folder contains three sample inputs (English, Arabic, and white-on-dark text). To recreate them:

```bash
python scripts/make_samples.py
```

---

## Run the GUI

Activate the virtual environment, then from the project root run:

```bash
streamlit run app.py
```

Your browser opens at <http://localhost:8501>. Then:

1. Optionally change the settings in the sidebar: **Reading** (OCR language) and **Voice** (engine and speed). On a phone, open the sidebar with the **»** button in the top-left corner.
2. Drop an image into the upload area (for example `images/sample_english.png`), or switch to **Take photo** to use the camera.
3. Press **Convert to speech**. A six-step progress bar shows each stage. The result comes first: an audio player with the waveform, download buttons, and the extracted text with a **Copy text** button.
4. Open **How it works** to see the five image-processing stages (click one to enlarge it), the grey-level histogram with the Otsu threshold, and the processing time of each stage.

Turn on **Accessibility mode** (top-right) for a high-contrast, large-text layout in which the speech plays automatically after converting.

If Tesseract, the Arabic language data or a Piper voice is missing, the app shows a message with the command that fixes it.

---

## Online Demo (Streamlit Community Cloud)

The same app can run online so it can be opened from any device (phone, laptop) with a link. Three files make this work:

- `streamlit_app.py`: the cloud entry point. It downloads the Piper voices once when the server starts (they are too big for Git), then runs `app.py`. It also switches the privacy wording, because online the image is processed on the server, not on the visitor's device.
- `packages.txt`: system packages the cloud installs (Tesseract with English and Arabic data, and eSpeak for the fallback voice).
- `requirements.txt`: the Python packages, as for a local install.

To deploy: sign in at <https://share.streamlit.io> with GitHub, choose **Create app**, then pick this repository, branch `main` and main file `streamlit_app.py`. Under **Advanced settings**, choose Python 3.12. The first start takes a few minutes. A free app sleeps after a period without visitors; opening the link wakes it up in about a minute.

---

## Command-Line Usage

### Command Syntax

```bash
python main.py <input_path> [--out OUT] [--lang LANG] [--tts-engine {auto,piper,sapi}] [--voice VOICE] [--speed SPEED]
```

### CLI Options

| Argument / Flag | Default | Description |
|---|---|---|
| `input_path` | *(required)* | Path to a single image file or a directory of images. |
| `--out` | `out` | Output directory where `<stem>.txt` and `<stem>.wav` files are saved. |
| `--lang` | `eng+ara` | Tesseract OCR language specification (e.g., `eng`, `ara`, `eng+ara`). |
| `--tts-engine` | `auto` | Offline TTS backend: `auto` prefers Piper neural voices and falls back to the system voice; `piper` requires Piper + model; `sapi` forces the system voice (SAPI5 on Windows, macOS speech on Mac, eSpeak on Linux). |
| `--voice` | `None` *(auto by script)* | Optional Piper voice model name in `models/voices/` (e.g., `en_US-lessac-high`) or path to a `.onnx` file. |
| `--speed` | `1.0` | Speech playback speed multiplier in `[0.5, 2.0]` (values outside this range are clamped). |

### Examples

Process a single image using default settings:

```bash
python main.py images/sample_english.png
```

Process all supported images in the `images/` folder:

```bash
python main.py images
```

Process an English image with a custom output directory and faster playback speed:

```bash
python main.py images/sample_english.png --out results --lang eng --speed 1.15
```

Force Piper TTS with an explicit voice model:

```bash
python main.py images/sample_arabic.png --tts-engine piper --voice ar_JO-kareem-medium
```

Force the system voice (SAPI5 / macOS speech / eSpeak) without using Piper ONNX models:

```bash
python main.py images/sample_dark.png --tts-engine sapi
```

### Output Behavior

- For each input image (e.g., `sample_english.png`), the pipeline writes `<out>/sample_english.txt` (UTF-8 cleaned text) and `<out>/sample_english.wav` (16-bit PCM WAV audio).
- Existing output files with the same stem in the output directory are overwritten.
- In directory mode, non-image files are ignored and individual image failures are logged as warnings without aborting the batch.
- If no text is detected in an image, an empty `<stem>.txt` file is saved and audio synthesis is skipped.

---

## Project Structure & Pipeline

```text
cpit-380-project/
├── app.py               # Streamlit GUI: processing steps + page layout
├── ui/
│   ├── components.py    # HTML building blocks of the page (player, stepper, pipeline, ...)
│   └── charts.py        # Matplotlib waveform and Otsu histogram
├── assets/              # styles.css, accessible.css, player.js, copy.js
├── static/fonts/        # IBM Plex Sans Arabic (served locally, so it works offline)
├── .streamlit/
│   └── config.toml      # Theme colours, font, hidden Streamlit chrome
├── main.py              # CLI entry point (argparse + batch runner)
├── requirements.txt     # Python dependencies (Pillow, pytesseract, pyttsx3, piper-tts, streamlit, matplotlib)
├── src/
│   ├── pipeline.py      # End-to-end orchestrator & batch processor
│   ├── core/            # Pure-Python signal & text processing
│   │   ├── image_ops.py # Grayscale, contrast stretch, 3x3 impulse denoise, Otsu threshold, polarity fix
│   │   ├── text_ops.py  # OCR cleanup, whitespace unwrap, script detection, speech text prep
│   │   └── audio_ops.py # Raw WAV parser/writer, DC offset, 80 Hz HPF, silence trim, RMS norm, fades
│   └── adapters/        # External library wrappers
│       ├── image_io.py  # Pillow image decoding & width downscaling (>1400 px)
│       ├── ocr.py       # Tesseract binary discovery & OCR execution
│       └── tts.py       # Piper ONNX synthesis & system-voice fallback (SAPI5 / macOS say / eSpeak)
├── models/
│   └── voices/          # Offline Piper .onnx and .onnx.json voice models
├── images/              # Sample input images (English, Arabic, dark background)
├── scripts/
│   └── make_samples.py  # Regenerates the sample images with Pillow
├── out/                 # Default output directory for <stem>.txt and <stem>.wav
├── tests/               # Unit tests & end-to-end smoke test
└── docs/
    └── DESIGN.md        # Architecture & design documentation
```

### Pipeline Stages

1. **Load (`src/adapters/image_io.py`):** Decode the image to RGB bytes via Pillow, automatically downscaling images wider than `1400` px.
2. **Preprocess (`src/core/image_ops.py`):** Convert to luminance grayscale, stretch contrast, denoise impulses, apply Otsu thresholding, and ensure dark text on a light background.
3. **OCR (`src/adapters/ocr.py`):** Locate `tesseract` (PATH, `TESSERACT_CMD`, Windows and Homebrew install folders) and extract text with the requested `--lang` setting.
4. **Normalize Text (`src/core/text_ops.py`):** Clean OCR artifacts, unwrap mid-sentence line breaks, detect the dominant script (`eng` or `ara`), and format paragraphs for speech.
5. **Synthesize Speech (`src/adapters/tts.py`):** Generate raw WAV bytes offline via Piper ONNX voices (or the system-voice fallback).
6. **Post-Process Audio (`src/core/audio_ops.py`):** Remove DC offset, apply an 80 Hz high-pass filter, trim leading/trailing silence, normalize active-speech loudness with soft-knee peak limiting, apply 15 ms fades, and write `<stem>.wav`.

For deeper architectural details, see [docs/DESIGN.md](docs/DESIGN.md).

---

## Running Tests

Run the `unittest` suite (unit tests for `image_ops`, `text_ops`, `audio_ops`, a GUI test for `app.py`, plus an end-to-end CLI smoke test):

```bash
python -m unittest discover -s tests -v
```

> **Note:** The end-to-end smoke test (`tests/test_pipeline_smoke.py`) invokes the OCR pipeline and requires Tesseract OCR with English (`eng`) data installed.

---

## Troubleshooting

- **`Error: Tesseract OCR executable not found.`**
  Install Tesseract OCR (macOS: `brew install tesseract tesseract-lang`) and add its directory to `PATH`, or set the `TESSERACT_CMD` environment variable before running:
  ```bash
  export TESSERACT_CMD=/opt/homebrew/bin/tesseract   # macOS / Linux
  ```
  ```powershell
  $env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
  ```
- **Missing Arabic OCR (`ara.traineddata` error)**
  Ensure Arabic language data is installed in Tesseract's `tessdata` directory (macOS: `brew install tesseract-lang`, Linux: `sudo apt install tesseract-ocr-ara`), or run English-only OCR with `--lang eng`.
- **`Piper neural TTS unavailable` / missing `.onnx` voice file**
  Download the voice models into `models/voices/`:
  ```bash
  python -m piper_tts.download_voices --download-dir models/voices en_US-lessac-high ar_JO-kareem-medium
  ```
  Or force the built-in system voice with `--tts-engine sapi` (or pick `sapi` in the GUI sidebar).
- **`Arabic text detected, but no Arabic system voice is installed`**
  When using the system-voice fallback for Arabic text, the operating system needs an Arabic voice: on Windows add one in *Settings → Time & language → Speech*; on macOS add *Majed* in *System Settings → Accessibility → Spoken Content*. Using the default Piper backend with `ar_JO-kareem-medium` avoids this dependency.
- **`streamlit: command not found`**
  Activate the virtual environment first (`source .venv/bin/activate` on macOS/Linux, `.\.venv\Scripts\Activate.ps1` on Windows), or run `python -m streamlit run app.py`.
