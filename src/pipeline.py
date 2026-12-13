"""End-to-end Image-to-Audio processing pipeline and batch runner."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

from src.adapters.image_io import (
    SUPPORTED_EXTENSIONS,
    grayscale_to_pil,
    is_supported_image,
    load_image_rgb,
)
from src.adapters.ocr import run_ocr
from src.adapters.tts import synthesize_wav_bytes
from src.core.audio_ops import postprocess_wav_bytes
from src.core.image_ops import preprocess_image
from src.core.text_ops import clean_ocr_text, detect_script, prepare_text_for_speech

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessResult:
    """Outcome of processing a single image."""

    image_path: Path
    txt_path: Path
    wav_path: Path | None
    script: str
    text_length: int


@dataclass
class BatchSummary:
    """Summary of a single-image or directory batch run."""

    results: list[ProcessResult] = field(default_factory=list)
    errors: list[tuple[Path, str]] = field(default_factory=list)


def collect_images(input_path: Path) -> list[Path]:
    """Resolve a single image or directory of images into a sorted list of paths."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        if not is_supported_image(input_path):
            exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported image file '{input_path.name}'. Supported formats: {exts}"
            )
        return [input_path]

    if input_path.is_dir():
        images = sorted(
            (p for p in input_path.iterdir() if is_supported_image(p)),
            key=lambda p: p.name.lower(),
        )
        if not images:
            exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"No supported images found in '{input_path}'. Supported formats: {exts}"
            )
        return images

    raise ValueError(f"Input path is neither a file nor a directory: {input_path}")


def process_image(
    image_path: Path,
    out_dir: Path,
    lang: str = "eng+ara",
    *,
    tts_engine: str = "auto",
    voice: str | None = None,
    speed: float = 1.0,
) -> ProcessResult:
    """Run load -> preprocess -> OCR -> text clean -> TTS -> audio DSP for one image."""
    width, height, rgb_bytes = load_image_rgb(image_path)
    binary_bytes = preprocess_image(width, height, rgb_bytes)
    ocr_image = grayscale_to_pil(width, height, binary_bytes)

    raw_text = run_ocr(ocr_image, lang=lang)
    cleaned_text = clean_ocr_text(raw_text)
    script = detect_script(cleaned_text)

    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / f"{image_path.stem}.txt"
    txt_path.write_text(cleaned_text, encoding="utf-8")

    if not cleaned_text:
        logger.warning(
            "No text extracted from '%s'; saved empty text file and skipped TTS.",
            image_path.name,
        )
        return ProcessResult(
            image_path=image_path,
            txt_path=txt_path,
            wav_path=None,
            script=script,
            text_length=0,
        )

    speech_text = prepare_text_for_speech(cleaned_text, script=script)
    raw_wav = synthesize_wav_bytes(
        speech_text, script=script, engine=tts_engine, voice=voice, speed=speed
    )
    processed_wav = postprocess_wav_bytes(raw_wav)

    wav_path = out_dir / f"{image_path.stem}.wav"
    wav_path.write_bytes(processed_wav)

    return ProcessResult(
        image_path=image_path,
        txt_path=txt_path,
        wav_path=wav_path,
        script=script,
        text_length=len(cleaned_text),
    )


def run_batch(
    input_path: Path,
    out_dir: Path,
    lang: str = "eng+ara",
    *,
    tts_engine: str = "auto",
    voice: str | None = None,
    speed: float = 1.0,
) -> BatchSummary:
    """Process one image or all supported images in a directory with error isolation."""
    images = collect_images(input_path)
    summary = BatchSummary()

    for image_path in images:
        try:
            result = process_image(
                image_path,
                out_dir=out_dir,
                lang=lang,
                tts_engine=tts_engine,
                voice=voice,
                speed=speed,
            )
            summary.results.append(result)
            if result.wav_path is not None:
                logger.info(
                    "Processed '%s' (%s, %d chars) -> %s, %s",
                    image_path.name,
                    result.script,
                    result.text_length,
                    result.txt_path,
                    result.wav_path,
                )
        except Exception as exc:
            logger.warning("Failed to process '%s': %s", image_path.name, exc)
            summary.errors.append((image_path, str(exc)))

    return summary
