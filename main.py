"""CLI entry point for the Image-to-Audio multimedia application."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from src.pipeline import run_batch


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Extract printed text from images and synthesize post-processed speech WAVs."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to an image file or a directory of images.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("out"),
        help="Output directory for <stem>.txt and <stem>.wav files (default: out).",
    )
    parser.add_argument(
        "--lang",
        default="eng+ara",
        help="Tesseract OCR language specification (default: eng+ara).",
    )
    parser.add_argument(
        "--tts-engine",
        choices=("auto", "piper", "sapi"),
        default="auto",
        help=(
            "Offline TTS backend: 'auto' prefers Piper neural voices and falls back to the "
            "system voice; 'sapi' forces the system voice (SAPI5 on Windows, macOS speech "
            "on Mac, eSpeak on Linux)."
        ),
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Optional Piper voice model name or .onnx path.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech playback speed multiplier in [0.5, 2.0] (default: 1.0).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Image-to-Audio CLI and return an exit status code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        summary = run_batch(
            args.input_path,
            out_dir=args.out,
            lang=args.lang,
            tts_engine=args.tts_engine,
            voice=args.voice,
            speed=args.speed,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total = len(summary.results) + len(summary.errors)
    print(
        f"Completed: {len(summary.results)}/{total} succeeded, "
        f"{len(summary.errors)} failed. Output directory: {args.out}"
    )

    return 1 if not summary.results and summary.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
