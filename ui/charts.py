"""Matplotlib charts for the GUI: the speech waveform and the Otsu histogram.

Both charts are drawn on a transparent background so they sit nicely on the dark cards,
and are returned as PNG bytes (the page embeds them as <img> tags).
"""

from __future__ import annotations

import io
from pathlib import Path

from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure  # Figure (not pyplot) is safe to use from Streamlit threads

from src.core.audio_ops import parse_wav

# Theme colours (same values as assets/styles.css).
ACCENT = "#F5A524"
TEXT = "#EDE6DA"
MUTED = "#A1988A"
FAINT = "#4A443B"

# Use the app font in the charts too, when the font files are available.
FONTS_DIR = Path(__file__).resolve().parents[1] / "static" / "fonts"
for font_file in FONTS_DIR.glob("IBMPlexSansArabic-*.ttf"):
    font_manager.fontManager.addfont(str(font_file))
if any(FONTS_DIR.glob("IBMPlexSansArabic-*.ttf")):
    rcParams["font.family"] = "IBM Plex Sans Arabic"


def _to_png(fig: Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", transparent=True)
    return buffer.getvalue()


def waveform_envelope(wav_bytes: bytes, bars: int = 140) -> list[float]:
    """Split the audio into `bars` equal slices and return each slice's loudness (0..1).

    The loudness of a slice is its peak amplitude. We use our own WAV parser from
    src/core/audio_ops.py to read the samples.
    """
    _, channels, samples = parse_wav(wav_bytes)
    mono = samples[::channels]  # first channel is enough for a picture
    if not mono:
        return [0.0] * bars

    slice_len = max(1, len(mono) // bars)
    peaks = [
        max((abs(s) for s in mono[i * slice_len : (i + 1) * slice_len]), default=0)
        for i in range(bars)
    ]
    loudest = max(peaks) or 1
    # The ** 0.8 makes quiet parts a bit taller so the shape is easier to see.
    return [(peak / loudest) ** 0.8 for peak in peaks]


def waveform_png(envelope: list[float], color: str) -> bytes:
    """Draw the envelope as mirrored rounded bars (like a podcast app) in one colour."""
    fig = Figure(figsize=(10, 1.3), dpi=160)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    x = range(len(envelope))
    heights = [max(0.05, h) for h in envelope]  # silence still shows as a small dot
    ax.vlines(x, [-h for h in heights], heights, colors=color, linewidth=2.6, capstyle="round")
    ax.set_xlim(-1, len(envelope))
    ax.set_ylim(-1.12, 1.12)
    return _to_png(fig)


def histogram_png(histogram: list[int], threshold: int | None) -> bytes:
    """Draw the 256-bin grey-level histogram with the Otsu threshold as an amber line.

    Bars at or below the threshold (they become black) are dark; bars above it (they
    become white) are light. The y axis is logarithmic so the small text peak is
    visible next to the huge background peak.
    """
    fig = Figure(figsize=(6.2, 2.5), dpi=160)
    ax = fig.add_axes((0.04, 0.17, 0.94, 0.72))
    t = threshold if threshold is not None else 256
    colors = [FAINT if level <= t else MUTED for level in range(256)]
    ax.bar(range(256), [count + 1 for count in histogram], width=1.0, color=colors)
    ax.set_yscale("log")
    ax.set_xlim(-2, 258)
    ax.set_yticks([])

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8, length=0, pad=6)
    ax.set_xticks([0, 64, 128, 192, 255])

    if threshold is not None:
        ax.axvline(threshold, color=ACCENT, linewidth=2)
        ax.text(threshold + 4, 0.96, f"t = {threshold}", transform=ax.get_xaxis_transform(),
                color=ACCENT, fontsize=10, fontweight="bold", va="top")
        ax.text(0.0, 1.06, "≤ t  →  black", transform=ax.transAxes,
                color=MUTED, fontsize=8, va="bottom")
        ax.text(1.0, 1.06, "> t  →  white", transform=ax.transAxes,
                color=MUTED, fontsize=8, va="bottom", ha="right")
    return _to_png(fig)
