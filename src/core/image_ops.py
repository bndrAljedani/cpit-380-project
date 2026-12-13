"""Pure-Python pixel-level image preprocessing algorithms."""

from __future__ import annotations


def _validate_dimensions(width: int, height: int, byte_len: int, channels: int) -> None:
    if width < 0 or height < 0:
        raise ValueError(f"Image dimensions must be non-negative, got {width}x{height}")
    expected = width * height * channels
    if byte_len != expected:
        raise ValueError(
            f"Expected {expected} bytes for {width}x{height}x{channels}, got {byte_len}"
        )


def to_grayscale(
    width: int, height: int, rgb_bytes: bytes | bytearray
) -> bytearray:
    """Convert packed RGB bytes into 8-bit luminance grayscale bytes."""
    _validate_dimensions(width, height, len(rgb_bytes), 3)
    pixel_count = width * height
    out = bytearray(pixel_count)
    idx = 0
    for p in range(pixel_count):
        r = rgb_bytes[idx]
        g = rgb_bytes[idx + 1]
        b = rgb_bytes[idx + 2]
        lum = int(0.299 * r + 0.587 * g + 0.114 * b + 0.5)
        out[p] = 255 if lum > 255 else lum
        idx += 3
    return out


def stretch_contrast(gray_bytes: bytes | bytearray) -> bytearray:
    """Apply min-max histogram contrast stretching across [0, 255]."""
    if not gray_bytes:
        return bytearray()

    min_val = min(gray_bytes)
    max_val = max(gray_bytes)
    span = max_val - min_val
    if span == 0:
        return bytearray(gray_bytes)

    lut = bytearray(
        max(0, min(255, int(((val - min_val) * 255) / span + 0.5)))
        for val in range(256)
    )
    return bytearray(lut[px] for px in gray_bytes)


def median_denoise_3x3(
    width: int, height: int, gray_bytes: bytes | bytearray
) -> bytearray:
    """Apply a 3x3 neighborhood median filter to remove speckle noise."""
    _validate_dimensions(width, height, len(gray_bytes), 1)
    if width < 3 or height < 3:
        return bytearray(gray_bytes)

    out = bytearray(gray_bytes)
    src = memoryview(gray_bytes)

    for y in range(1, height - 1):
        row_above = (y - 1) * width
        row_curr = y * width
        row_below = (y + 1) * width
        for x in range(1, width - 1):
            window = (
                src[row_above + x - 1],
                src[row_above + x],
                src[row_above + x + 1],
                src[row_curr + x - 1],
                src[row_curr + x],
                src[row_curr + x + 1],
                src[row_below + x - 1],
                src[row_below + x],
                src[row_below + x + 1],
            )
            out[row_curr + x] = sorted(window)[4]
    return out


def impulse_denoise_3x3(
    width: int, height: int, gray_bytes: bytes | bytearray, threshold: int = 40
) -> bytearray:
    """Replace isolated salt-and-pepper spike pixels while preserving thin strokes."""
    _validate_dimensions(width, height, len(gray_bytes), 1)
    if width < 3 or height < 3:
        return bytearray(gray_bytes)

    out = bytearray(gray_bytes)
    src = memoryview(gray_bytes)

    for y in range(1, height - 1):
        row_above = (y - 1) * width
        row_curr = y * width
        row_below = (y + 1) * width
        for x in range(1, width - 1):
            center = src[row_curr + x]
            neighbors = (
                src[row_above + x - 1],
                src[row_above + x],
                src[row_above + x + 1],
                src[row_curr + x - 1],
                src[row_curr + x + 1],
                src[row_below + x - 1],
                src[row_below + x],
                src[row_below + x + 1],
            )
            lo = min(neighbors)
            hi = max(neighbors)
            if center < lo - threshold or center > hi + threshold:
                out[row_curr + x] = sorted((*neighbors, center))[4]
    return out


def ensure_dark_text_on_light(binary_bytes: bytes | bytearray) -> bytearray:
    """Invert binary image if dark pixels dominate so OCR sees dark text on light."""
    if not binary_bytes:
        return bytearray()
    if binary_bytes.count(0) > len(binary_bytes) // 2:
        return bytearray(255 - px for px in binary_bytes)
    return bytearray(binary_bytes)


def otsu_threshold(gray_bytes: bytes | bytearray) -> bytearray:
    """Binarize grayscale bytes using Otsu's maximum between-class variance."""
    total = len(gray_bytes)
    if total == 0:
        return bytearray()

    hist = [0] * 256
    for px in gray_bytes:
        hist[px] += 1

    total_sum = sum(intensity * count for intensity, count in enumerate(hist))
    weight_bg = 0
    sum_bg = 0
    max_variance = -1.0
    best_threshold = 0

    for t in range(256):
        count = hist[t]
        if count == 0:
            continue
        weight_bg += count
        sum_bg += t * count

        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        mean_bg = sum_bg / weight_bg
        mean_fg = (total_sum - sum_bg) / weight_fg
        diff = mean_bg - mean_fg
        between_variance = weight_bg * weight_fg * diff * diff

        if between_variance > max_variance:
            max_variance = between_variance
            best_threshold = t

    if max_variance <= 0.0:
        fill = 255 if gray_bytes[0] >= 128 else 0
        return bytearray([fill]) * total

    lut = bytes(0 if i <= best_threshold else 255 for i in range(256))
    return bytearray(lut[px] for px in gray_bytes)


def preprocess_image(
    width: int, height: int, rgb_bytes: bytes | bytearray
) -> bytearray:
    """Run grayscale -> contrast stretch -> impulse denoise -> Otsu -> polarity fix."""
    gray = to_grayscale(width, height, rgb_bytes)
    stretched = stretch_contrast(gray)
    denoised = impulse_denoise_3x3(width, height, stretched)
    binary = otsu_threshold(denoised)
    return ensure_dark_text_on_light(binary)
