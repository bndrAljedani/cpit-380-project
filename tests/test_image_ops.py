"""Unit tests for pure-Python image preprocessing operations."""

import unittest

from src.core.image_ops import (
    ensure_dark_text_on_light,
    impulse_denoise_3x3,
    median_denoise_3x3,
    otsu_threshold,
    preprocess_image,
    stretch_contrast,
    to_grayscale,
)


class TestImageOps(unittest.TestCase):
    def test_to_grayscale_luminance_and_validation(self) -> None:
        rgb = bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255])
        gray = to_grayscale(2, 2, rgb)
        self.assertEqual(list(gray), [76, 150, 29, 255])

        self.assertEqual(to_grayscale(0, 0, b""), bytearray())
        with self.assertRaises(ValueError):
            to_grayscale(2, 2, b"\x00\x00")

    def test_stretch_contrast_normal_and_flat_and_empty(self) -> None:
        stretched = stretch_contrast(bytes([100, 125, 150]))
        self.assertEqual(list(stretched), [0, 128, 255])

        flat = stretch_contrast(bytes([77, 77, 77]))
        self.assertEqual(list(flat), [77, 77, 77])

        self.assertEqual(stretch_contrast(b""), bytearray())

    def test_median_denoise_3x3_removes_center_spike(self) -> None:
        # 3x3 image with a bright spike (250) in the center surrounded by 10s
        img = bytearray([
            10, 10, 10,
            10, 250, 10,
            10, 10, 10,
        ])
        denoised = median_denoise_3x3(3, 3, img)
        self.assertEqual(denoised[4], 10)
        self.assertEqual(list(denoised), [10] * 9)

        # Images smaller than 3x3 are returned unchanged
        tiny = bytearray([5, 200])
        self.assertEqual(median_denoise_3x3(2, 1, tiny), tiny)

    def test_otsu_threshold_bimodal_and_flat_and_empty(self) -> None:
        bimodal = bytes([20, 25, 30, 220, 225, 230])
        binary = otsu_threshold(bimodal)
        self.assertEqual(list(binary), [0, 0, 0, 255, 255, 255])

        flat_dark = otsu_threshold(bytes([40, 40, 40]))
        self.assertEqual(list(flat_dark), [0, 0, 0])

        flat_bright = otsu_threshold(bytes([200, 200, 200]))
        self.assertEqual(list(flat_bright), [255, 255, 255])

        self.assertEqual(otsu_threshold(b""), bytearray())

    def test_preprocess_image_outputs_binary(self) -> None:
        # 4x4 dark background with bright 2x2 square in center
        pixels: list[int] = []
        for y in range(4):
            for x in range(4):
                val = 230 if 1 <= x <= 2 and 1 <= y <= 2 else 20
                pixels.extend((val, val, val))

        out = preprocess_image(4, 4, bytes(pixels))
        self.assertEqual(len(out), 16)
        self.assertTrue(set(out).issubset({0, 255}))

    def test_impulse_denoise_3x3_removes_spike_and_preserves_line(self) -> None:
        spike_img = bytearray([
            10, 10, 10,
            10, 250, 10,
            10, 10, 10,
        ])
        self.assertEqual(list(impulse_denoise_3x3(3, 3, spike_img)), [10] * 9)

        # Thin 1px horizontal line across center row must be preserved
        line_img = bytearray([
            10, 10, 10, 10,
            200, 200, 200, 200,
            10, 10, 10, 10,
        ])
        self.assertEqual(impulse_denoise_3x3(4, 3, line_img), line_img)

    def test_ensure_dark_text_on_light(self) -> None:
        dark_bg = bytearray([0, 0, 0, 255])
        self.assertEqual(list(ensure_dark_text_on_light(dark_bg)), [255, 255, 255, 0])

        light_bg = bytearray([255, 255, 255, 0])
        self.assertEqual(list(ensure_dark_text_on_light(light_bg)), [255, 255, 255, 0])
        self.assertEqual(ensure_dark_text_on_light(b""), bytearray())


if __name__ == "__main__":
    unittest.main()
