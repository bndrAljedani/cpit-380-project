"""Unit tests for pure-Python OCR text cleanup and script detection."""

import unittest

from src.core.text_ops import (
    clean_ocr_text,
    detect_script,
    normalize_whitespace,
    prepare_text_for_speech,
    strip_ocr_artifacts,
)


class TestTextOps(unittest.TestCase):
    def test_strip_ocr_artifacts(self) -> None:
        raw = "\ufeffHello\x00\x0c\r\nWorld\x07\t!"
        self.assertEqual(strip_ocr_artifacts(raw), "Hello\nWorld\t!")
        self.assertEqual(strip_ocr_artifacts(""), "")

    def test_normalize_whitespace_paragraphs_and_hyphenation(self) -> None:
        raw = "  First   line\nwrapped inter-\nnational text.\n\n  Second\t\tparagraph \nhere.  "
        expected = "First line wrapped international text.\n\nSecond paragraph here."
        self.assertEqual(normalize_whitespace(raw), expected)

    def test_clean_ocr_text_end_to_end(self) -> None:
        raw = "\x0c  OCR   output\r\nline   two.\r\n\r\nNew   para. \x00"
        self.assertEqual(clean_ocr_text(raw), "OCR output line two.\n\nNew para.")

    def test_detect_script(self) -> None:
        self.assertEqual(detect_script("Hello printed text 123"), "eng")
        self.assertEqual(detect_script("مرحبا بكم في المشروع"), "ara")
        self.assertEqual(detect_script("مرحبا بكم Hello"), "ara")
        self.assertEqual(detect_script("12345 !!! ---"), "unknown")

    def test_prepare_text_for_speech(self) -> None:
        raw = "© NINJA | FOOD — item.. \n\nConfirmed ا اذ payment\n\nمرحبا بكم"
        prepared = prepare_text_for_speech(raw, script="eng")
        self.assertEqual(
            prepared,
            "NINJA FOOD, item.\n\nConfirmed payment.\n\nمرحبا بكم.",
        )
        self.assertEqual(prepare_text_for_speech("مرحبا ا بكم", script="ara"), "مرحبا ا بكم.")
        self.assertEqual(prepare_text_for_speech("   "), "")


if __name__ == "__main__":
    unittest.main()
