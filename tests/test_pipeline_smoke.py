"""End-to-end smoke test rendering an image and running the full CLI pipeline."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw, ImageFont

from main import main
from src.core.audio_ops import parse_wav


def _load_readable_font(size: int = 36) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",  # macOS
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
        "arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    # Pillow's built-in font; pass the size, otherwise it is tiny (10 px) and OCR misreads it.
    return ImageFont.load_default(size=size)


class TestPipelineSmoke(unittest.TestCase):
    def test_cli_end_to_end_single_image_and_batch_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            input_dir = tmp_root / "inputs"
            out_dir = tmp_root / "out"
            input_dir.mkdir()

            # 1. Synthetic readable English text image
            img_path = input_dir / "sample_page.png"
            img = Image.new("RGB", (900, 220), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            font = _load_readable_font(42)
            draw.text((40, 75), "Hello Multimedia Project", fill=(0, 0, 0), font=font)
            img.save(img_path)

            # 2. Blank image (should produce empty .txt and skip TTS cleanly)
            blank_path = input_dir / "blank_page.png"
            Image.new("RGB", (200, 100), color=(255, 255, 255)).save(blank_path)

            # 3. Non-image file (should be ignored in folder mode)
            (input_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

            exit_code = main([str(input_dir), "--out", str(out_dir), "--lang", "eng"])
            self.assertEqual(exit_code, 0)

            txt_out = out_dir / "sample_page.txt"
            wav_out = out_dir / "sample_page.wav"
            self.assertTrue(txt_out.is_file())
            self.assertTrue(wav_out.is_file())

            extracted = txt_out.read_text(encoding="utf-8")
            self.assertIn("Hello", extracted)
            self.assertIn("Multimedia", extracted)

            rate, channels, samples = parse_wav(wav_out.read_bytes())
            self.assertGreater(rate, 0)
            self.assertGreaterEqual(channels, 1)
            self.assertGreater(len(samples), 1000)

            # Blank image created .txt, skipped .wav
            blank_txt = out_dir / "blank_page.txt"
            blank_wav = out_dir / "blank_page.wav"
            self.assertTrue(blank_txt.is_file())
            self.assertEqual(blank_txt.read_text(encoding="utf-8"), "")
            self.assertFalse(blank_wav.exists())

            # Non-image file ignored
            self.assertFalse((out_dir / "notes.txt").exists())

    def test_cli_invalid_path_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "does_not_exist.png"
            self.assertEqual(main([str(missing)]), 1)


if __name__ == "__main__":
    unittest.main()
