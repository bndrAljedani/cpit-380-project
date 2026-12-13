"""Generate the three sample input images in images/ using Pillow.

Run from the project root:

    python scripts/make_samples.py

It creates:
    images/sample_english.png  - dark text on a light, slightly noisy, low-contrast page
                                 (shows off contrast stretching and impulse denoising)
    images/sample_arabic.png   - Arabic text, dark on light
    images/sample_dark.png     - white text on a dark background
                                 (shows off the automatic polarity inversion)
"""

from __future__ import annotations

from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = PROJECT_ROOT / "images"

# Fonts to try, in order. We cover macOS, Windows and Linux so the script works on any
# team member's machine. Each Arabic font must contain the Arabic "presentation forms".
LATIN_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",  # macOS
    r"C:\Windows\Fonts\arial.ttf",  # Windows
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
]
ARABIC_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # macOS
    r"C:\Windows\Fonts\arial.ttf",  # Windows
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
]


def load_font(candidates: list[str], size: int) -> ImageFont.ImageFont:
    """Return the first font that exists, using Pillow's simple (BASIC) text layout."""
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size, layout_engine=ImageFont.Layout.BASIC)
        except OSError:
            continue
    print("Warning: no TrueType font found; using Pillow's default font.")
    return ImageFont.load_default(size=size)


# ---------------------------------------------------------------------------------------
# Minimal Arabic shaping
#
# Arabic letters change shape depending on whether they connect to the letter before
# and/or after them, and Arabic is written right-to-left. Pillow can only do this when the
# optional "libraqm" library is installed, which is usually not the case. So we do it
# ourselves for our sample sentence:
#   1. pick the correct shape (isolated / final / initial / medial) for every letter,
#      using the Unicode "Arabic Presentation Forms-B" block, then
#   2. reverse the string so it is drawn right-to-left.
# ---------------------------------------------------------------------------------------

# letter -> (code point of its ISOLATED form, can it connect to the NEXT letter?)
# In Unicode the other forms follow the isolated one: final = +1, initial = +2, medial = +3.
# Letters that cannot connect to the next letter (like ا د ر و) only have isolated/final.
ARABIC_FORMS = {
    "ء": (0xFE80, False), "آ": (0xFE81, False), "أ": (0xFE83, False),
    "ؤ": (0xFE85, False), "إ": (0xFE87, False), "ئ": (0xFE89, True),
    "ا": (0xFE8D, False), "ب": (0xFE8F, True), "ة": (0xFE93, False),
    "ت": (0xFE95, True), "ث": (0xFE99, True), "ج": (0xFE9D, True),
    "ح": (0xFEA1, True), "خ": (0xFEA5, True), "د": (0xFEA9, False),
    "ذ": (0xFEAB, False), "ر": (0xFEAD, False), "ز": (0xFEAF, False),
    "س": (0xFEB1, True), "ش": (0xFEB5, True), "ص": (0xFEB9, True),
    "ض": (0xFEBD, True), "ط": (0xFEC1, True), "ظ": (0xFEC5, True),
    "ع": (0xFEC9, True), "غ": (0xFECD, True), "ف": (0xFED1, True),
    "ق": (0xFED5, True), "ك": (0xFED9, True), "ل": (0xFEDD, True),
    "م": (0xFEE1, True), "ن": (0xFEE5, True), "ه": (0xFEE9, True),
    "و": (0xFEED, False), "ى": (0xFEEF, False), "ي": (0xFEF1, True),
}

# "Lam + Alef" is always written as one combined letter (ligature): alef -> isolated form.
LAM_ALEF = {"ا": 0xFEFB, "أ": 0xFEF7, "إ": 0xFEF9, "آ": 0xFEF5}


def shape_arabic(text: str) -> str:
    """Convert Arabic text into connected letter shapes in visual (right-to-left) order."""
    shaped: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch not in ARABIC_FORMS:  # spaces, punctuation, ...
            shaped.append(ch)
            i += 1
            continue

        prev = text[i - 1] if i > 0 else ""
        joins_prev = prev in ARABIC_FORMS and ARABIC_FORMS[prev][1]

        # Special case: lam followed by alef becomes a single ligature character.
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if ch == "ل" and nxt in LAM_ALEF:
            shaped.append(chr(LAM_ALEF[nxt] + (1 if joins_prev else 0)))
            i += 2
            continue

        isolated, joins_next_ok = ARABIC_FORMS[ch]
        joins_next = joins_next_ok and nxt in ARABIC_FORMS
        if joins_prev and joins_next:
            offset = 3  # medial
        elif joins_next:
            offset = 2  # initial
        elif joins_prev:
            offset = 1  # final
        else:
            offset = 0  # isolated
        shaped.append(chr(isolated + offset))
        i += 1

    return "".join(reversed(shaped))  # right-to-left drawing order


# ---------------------------------------------------------------------------------------
# Image builders
# ---------------------------------------------------------------------------------------

def draw_lines(
    lines: list[str],
    font: ImageFont.ImageFont,
    background: tuple[int, int, int],
    text_color: tuple[int, int, int],
    align_right: bool = False,
    width: int = 1000,
    margin: int = 50,
    line_gap: int = 30,
) -> Image.Image:
    """Draw lines of text on a plain background and return the image."""
    line_height = font.getbbox("Hg")[3] + line_gap
    height = 2 * margin + line_height * len(lines)
    img = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(img)
    for row, line in enumerate(lines):
        y = margin + row * line_height
        x = margin
        if align_right:
            x = width - margin - int(draw.textlength(line, font=font))
        draw.text((x, y), line, font=font, fill=text_color)
    return img


def add_speckle_noise(img: Image.Image, amount: float = 0.004, seed: int = 380) -> None:
    """Sprinkle random black/white 'salt and pepper' pixels on the image (in place)."""
    rng = random.Random(seed)  # fixed seed -> the same image every time
    pixels = img.load()
    width, height = img.size
    for _ in range(int(width * height * amount)):
        x, y = rng.randrange(width), rng.randrange(height)
        pixels[x, y] = (0, 0, 0) if rng.random() < 0.5 else (255, 255, 255)


def make_english() -> Image.Image:
    font = load_font(LATIN_FONTS, 44)
    lines = [
        "Multimedia Technologies Project",
        "This image is converted to speech",
        "using OCR and text to speech.",
    ]
    # Low contrast: grey text (80) on a light grey page (200).
    img = draw_lines(lines, font, background=(200, 200, 195), text_color=(80, 80, 80))
    add_speckle_noise(img)
    return img


def make_arabic() -> Image.Image:
    font = load_font(ARABIC_FONTS, 48)
    lines = [
        "مرحبا بكم في مشروع الوسائط المتعددة",
        "تحويل الصورة إلى كلام مسموع",
    ]
    shaped = [shape_arabic(line) for line in lines]
    return draw_lines(
        shaped, font, background=(255, 255, 255), text_color=(0, 0, 0), align_right=True
    )


def make_dark() -> Image.Image:
    font = load_font(LATIN_FONTS, 44)
    lines = [
        "Dark mode text example",
        "White letters on a dark background.",
    ]
    return draw_lines(lines, font, background=(25, 30, 45), text_color=(245, 245, 245))


def main() -> None:
    IMAGES_DIR.mkdir(exist_ok=True)
    samples = {
        "sample_english.png": make_english(),
        "sample_arabic.png": make_arabic(),
        "sample_dark.png": make_dark(),
    }
    for name, img in samples.items():
        path = IMAGES_DIR / name
        img.save(path)
        print(f"Saved {path.relative_to(PROJECT_ROOT)} ({img.width}x{img.height})")


if __name__ == "__main__":
    main()
