"""Unit tests for pure-Python WAV parser/writer and audio DSP."""

import struct
import unittest

from src.core.audio_ops import (
    apply_fades,
    high_pass_filter,
    normalize_loudness,
    parse_wav,
    peak_normalize,
    postprocess_wav_bytes,
    remove_dc_offset,
    trim_silence,
    write_wav,
)


class TestAudioOps(unittest.TestCase):
    def test_write_and_parse_wav_roundtrip(self) -> None:
        samples = [0, 1000, -1000, 16000, -16000, 32767]
        wav = write_wav(22050, 1, samples)
        self.assertEqual(len(wav), 44 + len(samples) * 2)

        rate, channels, parsed = parse_wav(wav)
        self.assertEqual((rate, channels, parsed), (22050, 1, samples))

    def test_parse_wav_handles_18_byte_fmt_and_extra_chunks(self) -> None:
        # Mimic SAPI5 18-byte fmt chunk + odd-sized LIST chunk requiring padding
        fmt_chunk = struct.pack("<4sIHHIIHHH", b"fmt ", 18, 1, 1, 16000, 32000, 2, 16, 0)
        list_chunk = struct.pack("<4sI", b"LIST", 3) + b"abc\x00"
        pcm = struct.pack("<3h", 500, -500, 1000)
        data_chunk = struct.pack("<4sI", b"data", len(pcm)) + pcm
        body = b"WAVE" + fmt_chunk + list_chunk + data_chunk
        raw_wav = struct.pack("<4sI", b"RIFF", len(body)) + body

        rate, channels, parsed = parse_wav(raw_wav)
        self.assertEqual((rate, channels, parsed), (16000, 1, [500, -500, 1000]))

    def test_parse_wav_rejects_invalid_headers(self) -> None:
        with self.assertRaises(ValueError):
            parse_wav(b"NOT_A_WAV")

        bad_fmt = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36, b"WAVE", b"fmt ", 16, 3, 1, 22050, 44100, 2, 16, b"data", 0,
        )
        with self.assertRaises(ValueError):
            parse_wav(bad_fmt)

    def test_remove_dc_offset(self) -> None:
        samples = [1200, 800, 1200, 800]
        centered = remove_dc_offset(samples, num_channels=1)
        self.assertEqual(centered, [200, -200, 200, -200])
        self.assertEqual(remove_dc_offset([], 1), [])

    def test_trim_silence_and_all_silent_guard(self) -> None:
        samples = [0, 50, 100, 2000, -3000, 1500, 10, 0]
        self.assertEqual(trim_silence(samples, 1, threshold=300, pad_frames=0), [2000, -3000, 1500])
        self.assertEqual(trim_silence(samples, 1, threshold=300, pad_frames=1), [100, 2000, -3000, 1500, 10])
        self.assertEqual(trim_silence([0, 10, -20], 1, threshold=300), [])

    def test_peak_normalize_and_zero_guard(self) -> None:
        norm = peak_normalize([0, 5000, -10000], target_ratio=0.9)
        self.assertEqual(max(abs(s) for s in norm), int(round(32767 * 0.9)))
        self.assertEqual(peak_normalize([0, 0, 0]), [0, 0, 0])

    def test_apply_fades_short_and_normal_clips(self) -> None:
        samples = [10000] * 100
        faded = apply_fades(samples, sample_rate=1000, num_channels=1, fade_ms=10.0)
        self.assertEqual(faded[0], 0)
        self.assertEqual(faded[-1], 0)
        self.assertEqual(faded[50], 10000)

        # Very short clip must not fail when 2 * fade_frames > total_frames
        short_faded = apply_fades([1000, 1000, 1000], sample_rate=1000, num_channels=1, fade_ms=50.0)
        self.assertEqual(short_faded[0], 0)
        self.assertEqual(short_faded[-1], 0)

    def test_postprocess_wav_bytes_end_to_end(self) -> None:
        # Silence + DC-offset tone + silence
        raw_samples = [500] * 500 + [1500, -500] * 400 + [500] * 500
        raw_wav = write_wav(16000, 1, raw_samples)
        processed_wav = postprocess_wav_bytes(raw_wav)

        rate, channels, out_samples = parse_wav(processed_wav)
        self.assertEqual((rate, channels), (16000, 1))
        self.assertGreater(len(out_samples), 0)
        self.assertLess(len(out_samples), len(raw_samples))
        self.assertEqual(out_samples[0], 0)
        self.assertEqual(out_samples[-1], 0)
        self.assertGreater(max(abs(s) for s in out_samples), 25000)

    def test_high_pass_filter_attenuates_dc_and_preserves_tone(self) -> None:
        # Constant DC component decays rapidly; alternating Nyquist tone stays strong
        dc_signal = [2000] * 400
        filtered_dc = high_pass_filter(dc_signal, sample_rate=16000, num_channels=1, cutoff_hz=80.0)
        self.assertLess(abs(filtered_dc[-1]), 100)

        tone = [1000, -1000] * 100
        filtered_tone = high_pass_filter(tone, sample_rate=16000, num_channels=1, cutoff_hz=80.0)
        self.assertGreater(max(abs(s) for s in filtered_tone[-20:]), 900)
        self.assertEqual(high_pass_filter([], sample_rate=16000), [])

    def test_normalize_loudness_boosts_high_crest_speech_without_clipping(self) -> None:
        # High-crest signal: active quiet speech (600) with a transient peak (10000)
        quiet_speech = ([600, -600] * 200) + [10000, -10000] + ([600, -600] * 200)
        norm = normalize_loudness(quiet_speech, target_rms_ratio=0.16, max_peak_ratio=0.92)
        self.assertGreater(abs(norm[10]), abs(quiet_speech[10]) * 3)
        self.assertLessEqual(max(abs(s) for s in norm), int(round(32767 * 0.92)) + 1)
        self.assertEqual(normalize_loudness([0, 0, 0]), [0, 0, 0])
        self.assertEqual(normalize_loudness([]), [])


if __name__ == "__main__":
    unittest.main()
