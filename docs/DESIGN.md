# Design Document: Offline Image-to-Speech

CPIT-380 Multimedia Technologies, group project

This document explains how the application is built, what each processing stage does, why we chose each algorithm, and what the system's known limitations are.

---

## 1. Goal

The application turns a photo or scan of **printed English or Arabic text** into **spoken audio**, completely offline. Our main target users are people with visual impairments, so the system needs to:

- run without an internet connection (privacy, works anywhere),
- produce clear, evenly loud speech,
- offer a simple, accessible user interface (large text and buttons, audio that plays automatically).

The project covers three kinds of media: **images** (preprocessing), **text** (OCR output cleanup) and **audio** (speech synthesis and signal processing).

---

## 2. Architecture

```text
            ┌──────────────┐      ┌──────────────┐
  User ───▶ │   app.py     │      │   main.py    │ ◀─── User
            │ Streamlit GUI│      │     CLI      │
            └──────┬───────┘      └──────┬───────┘
                   │                     │
                   ▼                     ▼
            ┌─────────────────────────────────────┐
            │          src/pipeline.py            │  orchestration, batch mode,
            │  (the GUI calls the same steps one  │  per-image error isolation
            │   by one to show and time them)     │
            └───────┬─────────────────────┬───────┘
                    │                     │
     ┌──────────────▼──────────┐   ┌──────▼─────────────────────────┐
     │ src/core/  (our own     │   │ src/adapters/ (thin wrappers   │
     │ pure-Python algorithms) │   │ around external libraries)     │
     │  image_ops.py           │   │  image_io.py → Pillow          │
     │  text_ops.py            │   │  ocr.py      → Tesseract       │
     │  audio_ops.py           │   │  tts.py      → Piper / system  │
     └─────────────────────────┘   └────────────────────────────────┘
```

**Design rule:** all of the signal processing that the course is about lives in `src/core/` and is written by us in plain Python, using no NumPy or OpenCV. External libraries are used only for things that are outside the scope of the course: decoding image files (Pillow), character recognition (Tesseract) and speech generation (Piper or the operating system's voice). Each library is hidden behind a small adapter, so it can be replaced without touching the algorithms.

The two user interfaces share the same code:

| Interface | File | Use |
|---|---|---|
| GUI | `app.py` (Streamlit) | Upload one image, see every processing stage, listen to and download the result. Includes an accessibility mode. |
| CLI | `main.py` | Process one image or a whole folder (batch). Useful for testing and automation. |

---

## 3. Pipeline stages

```text
image file ─▶ 1 Load ─▶ 2 Preprocess ─▶ 3 OCR ─▶ 4 Text cleanup ─▶ 5 TTS ─▶ 6 Audio DSP ─▶ .txt + .wav
```

### Stage 1: Load (`src/adapters/image_io.py`)

Pillow decodes the file (PNG, JPEG, BMP, TIFF, WebP) and applies the camera's EXIF rotation. It converts the image to packed RGB bytes. Images **wider than 1400 px are downscaled** with Lanczos resampling, which keeps our pure-Python stages fast while staying sharp enough for OCR.

### Stage 2: Image preprocessing (`src/core/image_ops.py`)

The goal is a clean **black-text-on-white** image, which is what Tesseract reads best.

| Step | Function | What it does |
|---|---|---|
| a | `to_grayscale` | Luminance `Y = 0.299 R + 0.587 G + 0.114 B` (ITU-R BT.601 weights) |
| b | `stretch_contrast` | Min–max stretch: maps the darkest pixel to 0 and the brightest to 255 |
| c | `impulse_denoise_3x3` | Removes isolated salt-and-pepper pixels |
| d | `otsu_threshold` | Automatic global threshold → binary image (0 or 255) |
| e | `ensure_dark_text_on_light` | Inverts the image if most pixels are black (light text on a dark background) |

**Why these algorithms?**

- **Luminance grayscale:** the human eye is most sensitive to green and least to blue. Weighting the channels this way keeps the text/background contrast a person sees, where a plain average of R, G and B can lose it.
- **Min–max contrast stretching:** photos of paper are often grey-on-grey (low contrast). Stretching the range to 0–255 separates the two peaks of the histogram, which makes the threshold in step d more reliable. It is a single 256-entry look-up table, so it is very cheap.
- **Impulse denoising instead of a plain median filter:** a normal 3×3 median filter replaces *every* pixel with the median of its neighbourhood. That removes noise, but it also wears away thin character strokes, dots and corners (a 1-pixel line is fully erased). Our impulse filter only replaces a pixel when it is **more than 40 grey levels outside the min–max range of its 8 neighbours**, which means it is an isolated spike. Real strokes have similar neighbours, so they are kept. The unit test `test_impulse_denoise_3x3_removes_spike_and_preserves_line` shows both behaviours. (`median_denoise_3x3` is kept in the code for comparison.)
- **Otsu thresholding:** text images have a two-peaked (bimodal) histogram: ink and paper. Otsu's method tries every threshold `t` from 0 to 255 and picks the one that maximises the *between-class variance* `w_bg · w_fg · (μ_bg − μ_fg)²`. It needs **no manual tuning**, adapts to each image's brightness, and runs in one pass over a 256-bin histogram.
- **Polarity fix:** in normal text the ink covers far less area than the background. If more than half of the binary image is black, the background must be dark (for example a dark-mode screenshot or a sign), so we invert it. Tesseract expects dark text on a light background.

### Stage 3: OCR (`src/adapters/ocr.py`)

The binary image is passed to **Tesseract** through `pytesseract` with the selected language (`eng`, `ara` or `eng+ara`). The adapter finds the Tesseract program on `PATH`, through the `TESSERACT_CMD` variable, in the standard Windows install folders, or in the Homebrew folders on macOS (`/opt/homebrew/bin`, `/usr/local/bin`). The GUI checks before running OCR that the needed language data is installed, so it can show a clear message if it is missing.

### Stage 4: Text cleanup (`src/core/text_ops.py`)

OCR output is messy, so we clean it in steps:

1. **`strip_ocr_artifacts`:** removes control characters, form feeds and byte-order marks, and normalises line endings.
2. **`normalize_whitespace`:** collapses repeated spaces and **unwraps** lines that were broken in the middle of a sentence (OCR keeps the printed line breaks). It also re-joins hyphenated words (`inter-\nnational` → `international`) and keeps blank-line paragraph breaks.
3. **`detect_script`:** counts Arabic-block characters against Latin letters and returns `ara`, `eng` or `unknown`. The result picks the voice, and the GUI uses it to display Arabic right-to-left.
4. **`prepare_text_for_speech`:** removes symbols that a TTS engine would read aloud or stumble over (`© | • ~ _ *`), turns `..` and `--` into natural pauses, and removes stray 1–2 letter Arabic fragments from English text (a typical mistake when running `eng+ara`). It also makes sure every paragraph ends with punctuation, so the voice pauses between paragraphs.

### Stage 5: Text-to-speech (`src/adapters/tts.py`)

- **Primary engine: Piper**, an offline neural TTS model (ONNX). We use `en_US-lessac-high` for English and `ar_JO-kareem-medium` for Arabic. The speed slider changes Piper's `length_scale` (`1.05 / speed`). We add 0.22 s of silence between sentences and 0.35 s between paragraphs.
- **Fallback engine: the system voice** (the `sapi` option). It is used when the Piper voice files have not been downloaded:
  - **Windows:** SAPI5 through `pyttsx3`
  - **macOS:** the built-in macOS speech engine through the `say` command (Arabic uses the *Majed* voice if it is installed). We call `say` directly instead of using `pyttsx3`, because pyttsx3's macOS driver writes AIFF instead of WAV. It also produces no audio when it runs outside the main thread, which is how Streamlit runs our code.
  - **Linux:** eSpeak / eSpeak NG through `pyttsx3`

Every engine returns 16-bit PCM WAV bytes, which then go to stage 6.

### Stage 6: Audio post-processing (`src/core/audio_ops.py`)

We parse the WAV file ourselves (`parse_wav`: reads the RIFF chunks and handles the extra chunks that SAPI5 and macOS add), process the samples, and write a standard 44-byte-header WAV (`write_wav`).

| Step | Function | Purpose |
|---|---|---|
| a | `remove_dc_offset` | Subtract the mean so the waveform is centred on 0 |
| b | `high_pass_filter` (80 Hz) | Remove low-frequency rumble and hum |
| c | `trim_silence` | Remove leading and trailing silence |
| d | `normalize_loudness` | Make every output equally loud (RMS-based) without clipping |
| e | `apply_fades` (15 ms) | Prevent clicks at the start and end |

**Why these algorithms?**

- **DC offset removal:** a constant offset wastes headroom and causes a click when playback starts or stops. Subtracting the average sample value fixes it.
- **80 Hz high-pass filter:** the lowest fundamental frequency of an adult voice is about 85 Hz (lower male voices), and the important speech information lies well above that. Anything below 80 Hz is rumble, hum or leftover DC, which is energy you cannot hear on small speakers but which still uses up loudness headroom. We use a simple **first-order IIR filter**:

  `y[n] = α · (y[n−1] + x[n] − x[n−1])`, where `α = 1 / (1 + 2π·fc / fs)`

  It costs one multiply per sample, is stable, and its gentle 6 dB/octave slope does not colour the voice. (At `fs` = 22 050 Hz and `fc` = 80 Hz, α ≈ 0.978.)
- **Adaptive silence trimming:** TTS engines often add silence at the start and end, which feels like lag to a blind user waiting for the audio. The threshold adapts to the clip: **1% of the peak, limited to 80–300** (out of 32 767), so a quiet voice is not cut off and noisy silence is still removed. We keep **25 ms of padding** so word onsets are not clipped.
- **RMS loudness normalisation:** peak normalisation alone gives uneven loudness, because one loud plosive ("p", "t") sets the gain for the whole clip. We measure the **RMS of the active speech only** (samples above 5% of the peak) and set the gain so it reaches **0.16 of full scale** (about −16 dBFS), which makes different voices and engines equally loud. The gain is limited to at most 2.5× the plain peak-normalisation gain. Peaks above 0.82 are softly compressed with a `tanh` **soft-knee limiter** towards a 0.92 ceiling, so loud parts never hard-clip.
- **15 ms linear fades:** cutting audio at a non-zero sample creates an audible click. A 15 ms ramp is too short to hear as a fade, but long enough to remove the click.

---

## 4. Graphical user interface (`app.py`)

**Design concept: "from light to sound".** The app turns printed text (light) into speech (sound). It uses a calm, warm dark theme with one accent colour (amber, used only for actions and progress) and the IBM Plex Sans Arabic font, which suits both English and Arabic. Under the title, a small sound-wave line starts flat ("light") and grows into sound bars. It is pure CSS and stays still when the system's *reduce motion* setting is on.

Page layout, top to bottom:

1. **Hero:** title, one line in English and one in Arabic.
2. **Input card:** upload area or camera, a small preview with the current settings, and one big **Convert to speech** button.
3. **Progress:** a six-step stepper (Load → Preprocess → OCR → Clean text → Speech → Audio polish) that lights up as each stage runs.
4. **Result first:** an audio card with a big play button, the voice name and a **waveform** drawn from the WAV samples (parsed by our own `parse_wav`). The waveform fills with amber while playing, and clicking it jumps to that position. Below are small download buttons (.txt, .wav) and the extracted text in a reading card (right-to-left for Arabic) with a **Copy text** button.
5. **How it works** (for the course demo): the five image stages as equal-size thumbnails with arrows (click to enlarge). Below them is the grey-level **histogram** of the denoised image, with a line at the **Otsu threshold t**. `otsu_threshold()` returns only the black/white image, so `find_otsu_threshold()` in `app.py` recovers t: it is the brightest grey value that became black.
6. **Processing time:** one stacked bar showing each stage's share of the total time.

**Accessibility mode** (toggle in the top-right) switches to pure black and white with amber, text about 1.4× larger, extra-large buttons and thick focus outlines. It hides the decoration and the "How it works" section, and **plays the speech automatically** after converting. All buttons have screen-reader labels (the play button says "Play speech" / "Pause speech"), images have alt text, the waveform works as a keyboard slider (arrow keys), and the progress and "Copied" messages are announced.

Missing Tesseract, missing Arabic language data or a missing Piper voice show a **plain-language message together with the command that fixes it**, instead of a Python error.

**Code organisation:** `app.py` holds the processing steps and the page layout. `ui/components.py` builds the HTML pieces, `ui/charts.py` draws the matplotlib charts, `assets/*.css` holds all styling, and `assets/*.js` adds the player and Copy behaviour. The GUI does not contain any algorithms of its own. It calls the same `src/core` functions as the pipeline, step by step, so it can show and time each stage. A unit test (`tests/test_app.py`) checks that its final binary image is identical to `preprocess_image()`.

---

## 5. Testing

`python -m unittest discover -s tests -v`

- `test_image_ops.py`, `test_text_ops.py`, `test_audio_ops.py`: unit tests for every core algorithm, including edge cases (empty input, flat images, silent audio, unusual WAV headers).
- `test_pipeline_smoke.py`: end-to-end CLI run on a generated image (needs Tesseract), including a blank image and a non-image file in batch mode.
- `test_app.py`: the GUI module imports cleanly, its stages match the pipeline, the Otsu threshold helper is correct, the CSS files contain no HTML tags (Streamlit would drop them), and the result page renders without errors.

Sample inputs can be regenerated with `python scripts/make_samples.py` (English with noise and low contrast, Arabic, and white-on-dark text).

---

## 6. Known limitations

- **Speed of the pure-Python pixel loops:** we wrote the image algorithms in plain Python on purpose, so they can be read and explained. They are therefore much slower than NumPy/OpenCV, and the time grows with the number of pixels. Measured on an Apple M3:

  | Image size | Preprocessing time |
  |---|---|
  | 1000 × 337 | ≈ 0.4 s |
  | 1400 × 1000 | ≈ 1.7 s |
  | 1400 × 1980 (A4 page) | ≈ 3.3 s |

  The 3×3 denoise filter takes most of this time. Downscaling to 1400 px wide keeps the time reasonable.
- **OCR accuracy depends on image quality:** blur, low resolution, strong shadows, curved pages, perspective distortion or decorative fonts reduce accuracy. Otsu uses **one global threshold**, so unevenly lit photos (for example half in shadow) can lose text in the dark area. An adaptive (local) threshold would handle this better.
- **Handwritten text is not supported:** Tesseract is trained on printed fonts.
- **Layout:** multi-column pages, tables and text mixed with pictures may be read in the wrong order.
- **Mixed-language text** is read with a single voice, chosen by the dominant script. English words inside an Arabic text (or the other way round) may be mispronounced.
- **System-voice fallback quality** depends on the operating system's installed voices. Arabic needs an Arabic voice to be installed (Windows: Settings → Speech, macOS: *Majed*). Piper voices give the best and most consistent quality, but they have to be downloaded once (about 180 MB).
