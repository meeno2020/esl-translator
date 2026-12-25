"""Audio downmixing and click-free stateful streaming resampling (to 16kHz mono float32)."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi


class StreamingResampler:
    """Zero-click stateful streaming resampler from arbitrary sample rate/channels to mono 16kHz."""

    def __init__(self, orig_sr: int, channels: int, target_sr: int = 16000) -> None:
        self.orig_sr = orig_sr
        self.channels = max(1, channels)
        self.target_sr = target_sr

        self._sos = None
        self._zi = None
        self._exact_decim: int | None = None
        self._phase: int = 0
        self._frac_pos: float = 0.0
        self._prev_sample: float | None = None

        if orig_sr > target_sr:
            # 4th-order Butterworth anti-aliasing low-pass filter at 0.45 * target_sr
            cutoff_norm = min(0.95, (0.45 * target_sr) / (0.5 * orig_sr))
            self._sos = butter(4, cutoff_norm, btype="low", output="sos")
            self._zi = sosfilt_zi(self._sos) * 0.0

        if orig_sr != target_sr and orig_sr % target_sr == 0:
            self._exact_decim = orig_sr // target_sr

    def process(self, pcm: np.ndarray) -> np.ndarray:
        """Process one contiguous chunk of interleaved PCM and return mono float32 at target_sr."""
        if pcm.size == 0:
            return np.empty(0, dtype=np.float32)

        if pcm.dtype == np.int16:
            audio = pcm.astype(np.float32) / 32768.0
        elif pcm.dtype != np.float32:
            audio = pcm.astype(np.float32)
        else:
            audio = pcm

        if self.channels > 1:
            usable = (audio.size // self.channels) * self.channels
            if usable == 0:
                return np.empty(0, dtype=np.float32)
            audio = audio[:usable].reshape(-1, self.channels).mean(axis=1)

        if self.orig_sr == self.target_sr:
            return np.ascontiguousarray(audio, dtype=np.float32)

        if self._sos is not None and self._zi is not None:
            filtered, self._zi = sosfilt(self._sos, audio, zi=self._zi)
        else:
            filtered = audio

        # Fast exact integer decimation (e.g., 48000 -> 16000 is exact 3:1)
        if self._exact_decim is not None:
            step = self._exact_decim
            out = filtered[self._phase :: step]
            n = filtered.size
            self._phase = (self._phase - n) % step
            return np.ascontiguousarray(out, dtype=np.float32)

        # General continuous-phase linear interpolation (e.g., 44100 -> 16000)
        ratio = self.orig_sr / self.target_sr
        if self._prev_sample is not None:
            ext = np.concatenate(([self._prev_sample], filtered))
            pos = self._frac_pos + 1.0
        else:
            ext = filtered
            pos = self._frac_pos

        self._prev_sample = float(filtered[-1])
        max_pos = ext.size - 1
        if pos >= max_pos:
            self._frac_pos = pos - max_pos
            return np.empty(0, dtype=np.float32)

        count = int((max_pos - pos) // ratio) + 1
        positions = pos + np.arange(count, dtype=np.float64) * ratio
        idx = np.floor(positions).astype(np.int64)
        frac = positions - idx
        out = ext[idx] * (1.0 - frac) + ext[idx + 1] * frac
        self._frac_pos = float(positions[-1] + ratio - max_pos)
        return np.ascontiguousarray(out, dtype=np.float32)


def resample_to_mono_16k(
    pcm: np.ndarray,
    orig_sr: int,
    channels: int,
    target_sr: int = 16000,
) -> np.ndarray:
    """Stateless one-shot conversion into mono float32 at target_sr (for offline chunks/tests)."""
    if pcm.size == 0:
        return np.empty(0, dtype=np.float32)

    if pcm.dtype == np.int16:
        audio = pcm.astype(np.float32) / 32768.0
    elif pcm.dtype != np.float32:
        audio = pcm.astype(np.float32)
    else:
        audio = pcm

    if channels > 1:
        usable = (audio.size // channels) * channels
        audio = audio[:usable].reshape(-1, channels).mean(axis=1)

    if orig_sr == target_sr or audio.size == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)

    factor = gcd(orig_sr, target_sr)
    up = target_sr // factor
    down = orig_sr // factor
    resampled = resample_poly(audio, up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)
