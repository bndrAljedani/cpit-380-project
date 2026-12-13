"""Pure-Python 16-bit PCM WAV parser/writer and audio DSP operations."""

from __future__ import annotations

import math
import struct

_INT16_MIN = -32768
_INT16_MAX = 32767


def _clamp_int16(value: float) -> int:
    rounded = int(round(value))
    if rounded < _INT16_MIN:
        return _INT16_MIN
    if rounded > _INT16_MAX:
        return _INT16_MAX
    return rounded


def parse_wav(raw_bytes: bytes) -> tuple[int, int, list[int]]:
    """Parse a 16-bit PCM RIFF/WAVE payload into (sample_rate, channels, samples)."""
    if len(raw_bytes) < 12 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        raise ValueError("Invalid WAV data: missing RIFF/WAVE header")

    sample_rate: int | None = None
    num_channels: int | None = None
    bits_per_sample: int | None = None
    audio_format: int | None = None
    samples: list[int] | None = None

    offset = 12
    total_len = len(raw_bytes)

    while offset + 8 <= total_len:
        chunk_id = raw_bytes[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", raw_bytes, offset + 4)[0]
        data_start = offset + 8
        data_end = min(data_start + chunk_size, total_len)

        if chunk_id == b"fmt ":
            if data_end - data_start < 16:
                raise ValueError("Invalid WAV fmt chunk: smaller than 16 bytes")
            audio_format, num_channels, sample_rate, _, _, bits_per_sample = (
                struct.unpack_from("<HHIIHH", raw_bytes, data_start)
            )
            if audio_format != 1:
                raise ValueError(f"Unsupported WAV audio format {audio_format}; expected PCM (1)")
            if bits_per_sample != 16:
                raise ValueError(f"Unsupported bit depth {bits_per_sample}; expected 16-bit PCM")
            if num_channels < 1 or sample_rate <= 0:
                raise ValueError(
                    f"Invalid WAV stream parameters: {num_channels}ch @ {sample_rate}Hz"
                )

        elif chunk_id == b"data":
            if num_channels is None:
                raise ValueError("Invalid WAV data: 'data' chunk appeared before 'fmt '")
            frame_bytes = 2 * num_channels
            usable_bytes = ((data_end - data_start) // frame_bytes) * frame_bytes
            sample_count = usable_bytes // 2
            samples = list(
                struct.unpack_from(f"<{sample_count}h", raw_bytes, data_start)
            )

        offset = data_start + chunk_size + (chunk_size & 1)

    if sample_rate is None or num_channels is None or samples is None:
        raise ValueError("Invalid WAV data: missing required 'fmt ' or 'data' chunk")

    return sample_rate, num_channels, samples


def write_wav(sample_rate: int, num_channels: int, samples: list[int]) -> bytes:
    """Serialize 16-bit PCM samples into a canonical 44-byte header WAV payload."""
    if sample_rate <= 0 or num_channels < 1:
        raise ValueError(
            f"Invalid WAV parameters: sample_rate={sample_rate}, channels={num_channels}"
        )
    if len(samples) % num_channels != 0:
        raise ValueError("Sample count must be divisible by num_channels")

    clamped = [_clamp_int16(s) for s in samples]
    pcm_bytes = struct.pack(f"<{len(clamped)}h", *clamped) if clamped else b""

    byte_rate = sample_rate * num_channels * 2
    block_align = num_channels * 2
    data_size = len(pcm_bytes)
    riff_size = 36 + data_size

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        16,
        b"data",
        data_size,
    )
    return header + pcm_bytes


def remove_dc_offset(samples: list[int], num_channels: int = 1) -> list[int]:
    """Subtract the per-channel mean sample value to center the waveform at zero."""
    if not samples or num_channels < 1:
        return list(samples)

    frame_count = len(samples) // num_channels
    if frame_count == 0:
        return list(samples)

    means = [
        int(round(sum(samples[ch::num_channels]) / frame_count))
        for ch in range(num_channels)
    ]
    if all(m == 0 for m in means):
        return list(samples)

    return [
        _clamp_int16(sample - means[idx % num_channels])
        for idx, sample in enumerate(samples)
    ]


def trim_silence(
    samples: list[int],
    num_channels: int = 1,
    threshold: int = 300,
    pad_frames: int = 0,
) -> list[int]:
    """Trim leading and trailing frames whose peak amplitude <= threshold."""
    if not samples or num_channels < 1:
        return []

    total_frames = len(samples) // num_channels
    if total_frames == 0:
        return []

    first_active: int | None = None
    last_active: int | None = None

    for frame in range(total_frames):
        base = frame * num_channels
        frame_peak = max(abs(samples[base + ch]) for ch in range(num_channels))
        if frame_peak > threshold:
            if first_active is None:
                first_active = frame
            last_active = frame

    if first_active is None or last_active is None:
        return []

    pad = max(0, pad_frames)
    start_frame = max(0, first_active - pad)
    end_frame = min(total_frames, last_active + 1 + pad)
    return list(samples[start_frame * num_channels : end_frame * num_channels])


def peak_normalize(samples: list[int], target_ratio: float = 0.9) -> list[int]:
    """Scale samples proportionally so the peak reaches target_ratio of full scale."""
    if not samples:
        return []

    peak = max(abs(s) for s in samples)
    if peak == 0:
        return list(samples)

    clamped_ratio = max(0.0, min(1.0, target_ratio))
    target_peak = _INT16_MAX * clamped_ratio
    scale = target_peak / peak
    return [_clamp_int16(s * scale) for s in samples]


def high_pass_filter(
    samples: list[int],
    sample_rate: int,
    num_channels: int = 1,
    cutoff_hz: float = 80.0,
) -> list[int]:
    """Apply a 1st-order per-channel IIR high-pass filter to remove sub-vocal rumble."""
    if not samples or sample_rate <= 0 or num_channels < 1 or cutoff_hz <= 0.0:
        return list(samples)

    frame_count = len(samples) // num_channels
    if frame_count == 0:
        return list(samples)

    alpha = 1.0 / (1.0 + (2.0 * math.pi * cutoff_hz) / sample_rate)
    out = list(samples)
    for ch in range(num_channels):
        prev_x = 0.0
        prev_y = 0.0
        for frame in range(frame_count):
            idx = frame * num_channels + ch
            x = float(samples[idx])
            y = alpha * (prev_y + x - prev_x)
            prev_x = x
            prev_y = y
            out[idx] = _clamp_int16(y)
    return out


def normalize_loudness(
    samples: list[int],
    target_rms_ratio: float = 0.16,
    max_peak_ratio: float = 0.92,
    knee_ratio: float = 0.82,
) -> list[int]:
    """Boost active speech to target RMS loudness with smooth soft-knee peak limiting."""
    if not samples:
        return []

    peak = max(abs(s) for s in samples)
    if peak == 0:
        return list(samples)

    active_threshold = peak * 0.05
    active_sq_sum = 0.0
    active_count = 0
    for s in samples:
        if abs(s) >= active_threshold:
            active_sq_sum += s * s
            active_count += 1

    if active_count == 0:
        active_sq_sum = sum(float(s) * s for s in samples)
        active_count = len(samples)

    active_rms = math.sqrt(active_sq_sum / active_count)
    peak_norm = peak / _INT16_MAX
    rms_norm = active_rms / _INT16_MAX
    if rms_norm <= 0.0:
        return list(samples)

    peak_gain = 0.88 / peak_norm
    rms_gain = max(0.01, target_rms_ratio) / rms_norm
    gain = max(peak_gain, min(rms_gain, 2.5 * peak_gain))

    max_peak = max(0.05, min(1.0, max_peak_ratio))
    knee = max(0.0, min(max_peak - 1e-4, knee_ratio))
    headroom = max_peak - knee

    out: list[int] = []
    for s in samples:
        x = (s * gain) / _INT16_MAX
        abs_x = abs(x)
        if abs_x > knee:
            x = math.copysign(knee + headroom * math.tanh((abs_x - knee) / headroom), x)
        out.append(_clamp_int16(x * _INT16_MAX))
    return out


def apply_fades(
    samples: list[int],
    sample_rate: int,
    num_channels: int = 1,
    fade_ms: float = 12.0,
) -> list[int]:
    """Apply linear fade-in and fade-out ramps to prevent start/end clicks."""
    if not samples or sample_rate <= 0 or num_channels < 1 or fade_ms <= 0:
        return list(samples)

    total_frames = len(samples) // num_channels
    fade_frames = int(sample_rate * fade_ms / 1000.0)
    fade_frames = min(fade_frames, total_frames // 2)
    if fade_frames <= 0:
        return list(samples)

    out = list(samples)
    for frame in range(fade_frames):
        in_gain = frame / fade_frames
        out_gain = frame / fade_frames
        in_base = frame * num_channels
        out_base = (total_frames - 1 - frame) * num_channels
        for ch in range(num_channels):
            out[in_base + ch] = _clamp_int16(out[in_base + ch] * in_gain)
            out[out_base + ch] = _clamp_int16(out[out_base + ch] * out_gain)
    return out


def postprocess_audio(
    samples: list[int], sample_rate: int, num_channels: int = 1
) -> list[int]:
    """Run DC removal, high-pass filtering, adaptive trim, loudness norm, and fades."""
    if not samples:
        return []

    centered = remove_dc_offset(samples, num_channels=num_channels)
    filtered = high_pass_filter(
        centered, sample_rate=sample_rate, num_channels=num_channels, cutoff_hz=80.0
    )
    peak = max((abs(s) for s in filtered), default=0)
    if peak == 0:
        return []

    threshold = max(80, min(300, int(peak * 0.01)))
    pad_frames = int(sample_rate * 0.025)
    trimmed = trim_silence(
        filtered, num_channels=num_channels, threshold=threshold, pad_frames=pad_frames
    )
    if not trimmed:
        return []

    normalized = normalize_loudness(
        trimmed, target_rms_ratio=0.16, max_peak_ratio=0.92
    )
    return apply_fades(
        normalized, sample_rate=sample_rate, num_channels=num_channels, fade_ms=15.0
    )


def postprocess_wav_bytes(raw_wav: bytes) -> bytes:
    """Parse a 16-bit PCM WAV payload, apply DSP post-processing, and re-encode."""
    sample_rate, num_channels, samples = parse_wav(raw_wav)
    processed = postprocess_audio(samples, sample_rate=sample_rate, num_channels=num_channels)
    return write_wav(sample_rate=sample_rate, num_channels=num_channels, samples=processed)
