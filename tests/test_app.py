"""Tests for the Streamlit GUI (app.py). They do not need Tesseract or a TTS voice."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from src.core.image_ops import otsu_threshold, preprocess_image

ASSETS = Path(__file__).resolve().parents[1] / "assets"


class TestApp(unittest.TestCase):
    def test_app_can_be_imported(self) -> None:
        import app  # importing must not start the UI or raise errors

        self.assertTrue(callable(app.main))

    def test_gui_stages_match_pipeline_preprocessing(self) -> None:
        import app

        # 4x4 dark background with a bright 2x2 square in the centre (RGB bytes)
        pixels: list[int] = []
        for y in range(4):
            for x in range(4):
                val = 230 if 1 <= x <= 2 and 1 <= y <= 2 else 20
                pixels.extend((val, val, val))
        rgb = bytes(pixels)

        stages = app.preprocess_with_stages(4, 4, rgb)
        self.assertEqual(
            list(stages),
            ["Grayscale", "Contrast-stretched", "Denoised", "Otsu", "Final binary"],
        )
        # The final stage shown in the GUI must be exactly what the CLI pipeline uses.
        self.assertEqual(stages["Final binary"], preprocess_image(4, 4, rgb))

    def test_find_otsu_threshold(self) -> None:
        import app

        # Same example as test_image_ops: Otsu splits [20, 25, 30 | 220, 225, 230] at 30.
        gray = bytes([20, 25, 30, 220, 225, 230])
        self.assertEqual(app.find_otsu_threshold(gray, otsu_threshold(gray)), 30)
        # A flat image has no threshold.
        flat = bytes([77, 77, 77])
        self.assertIsNone(app.find_otsu_threshold(flat, otsu_threshold(flat)))

    def test_css_has_no_html_tags(self) -> None:
        # Streamlit's HTML sanitizer drops a whole <style> block if it contains "<",
        # even inside a comment, so the page would silently lose all its styling.
        for css_file in ASSETS.glob("*.css"):
            self.assertNotIn("<", css_file.read_text(encoding="utf-8"), css_file.name)

    def test_result_page_renders_without_errors(self) -> None:
        # Render the result and "How it works" sections with a small fake result.
        script = """
import app
from PIL import Image
from src.core.audio_ops import write_wav

stage = Image.new("L", (8, 8), 255)
result = {
    "width": 8, "height": 8,
    "original": Image.new("RGB", (8, 8), "white"),
    "stages": {name: stage for name in
               ["Grayscale", "Contrast-stretched", "Denoised", "Otsu", "Final binary"]},
    "histogram": [0] * 100 + [64] + [0] * 155, "otsu_threshold": None,
    "text": "مرحبا بكم", "script": "ara",
    "wav": write_wav(16000, 1, [0, 1000, -1000, 0] * 400),
    "voice": "test voice", "notes": [],
    "timings": {"Load": 0.1, "Preprocess": 0.2, "OCR": 0.3, "Clean text": 0.0,
                "Speech": 0.4, "Audio polish": 0.1},
}
result["visuals"] = app.build_visuals(result)
app.render_result(result, "sample")
app.render_how_it_works(result)
"""
        at = AppTest.from_string(script, default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        page = " ".join(str(element.proto) for element in at.get("html"))
        self.assertIn("data-player", page)  # custom audio player
        self.assertIn('dir=\\"rtl\\"', page)  # Arabic text is right-to-left
        self.assertIn("timing-bar", page)  # stacked timing bar
        self.assertEqual(len(at.get("download_button")), 2)  # .txt and .wav


if __name__ == "__main__":
    unittest.main()
