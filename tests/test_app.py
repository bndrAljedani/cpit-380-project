"""Tests for the Streamlit GUI (app.py). They do not need Tesseract or a TTS voice."""

import unittest

from streamlit.testing.v1 import AppTest

from src.core.image_ops import preprocess_image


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
            list(stages), ["Grayscale", "Contrast-stretched", "Denoised", "Final binary"]
        )
        # The final stage shown in the GUI must be exactly what the CLI pipeline uses.
        self.assertEqual(stages["Final binary"], preprocess_image(4, 4, rgb))

    def test_result_page_renders_without_errors(self) -> None:
        # Render the results section with a small fake result (headless Streamlit).
        script = """
import app
from PIL import Image
from src.core.audio_ops import write_wav

stage = Image.new("L", (8, 8), 255)
result = {
    "width": 8, "height": 8,
    "original": Image.new("RGB", (8, 8), "white"),
    "stages": {name: stage for name in
               ["Grayscale", "Contrast-stretched", "Denoised", "Final binary"]},
    "text": "مرحبا بكم", "script": "ara",
    "wav": write_wav(16000, 1, [0, 1000, -1000, 0]),
    "voice": "test voice", "notes": [],
    "timings": {"Load": 0.1, "Preprocess": 0.2, "OCR": 0.3, "Text cleanup": 0.0,
                "TTS": 0.4, "Audio post-processing": 0.1},
}
app.show_result(result, "sample", accessibility=True)
"""
        at = AppTest.from_string(script, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.metric), 6)  # one metric per timed stage
        self.assertTrue(any('dir="rtl"' in md.value for md in at.markdown))


if __name__ == "__main__":
    unittest.main()
