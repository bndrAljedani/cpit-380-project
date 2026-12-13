"""Pillow adapter for decoding images to RGB bytes and rebuilding grayscale images."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)
MAX_IMAGE_WIDTH = 1400


def is_supported_image(path: Path) -> bool:
    """Return True if path has a supported image file extension."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def load_image_rgb(
    path: Path | str, max_width: int = MAX_IMAGE_WIDTH
) -> tuple[int, int, bytes]:
    """Decode an image file to (width, height, rgb_bytes), downscaling wide images."""
    with Image.open(path) as opened:
        img = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = img.size
        if max_width > 0 and width > max_width:
            new_height = max(1, round(height * (max_width / width)))
            img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
            width, height = img.size
        return width, height, img.tobytes()


def grayscale_to_pil(
    width: int, height: int, gray_bytes: bytes | bytearray
) -> Image.Image:
    """Wrap 8-bit grayscale or binary bytes in a Pillow Image for OCR."""
    return Image.frombytes("L", (width, height), bytes(gray_bytes))
