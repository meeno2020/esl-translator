"""Silero VAD wrapper backed by sherpa-onnx with live partial/interim speech snapshots."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger


@dataclass(frozen=True)
class SpeechSegment:
    """A detected speech utterance (partial or final) at 16kHz mono float32."""

    samples: np.ndarray
    sample_rate: int = 16000
    is_partial: bool = False

    @property
    def duration_seconds(self) -> float:
        return float(self.samples.size) / float(self.sample_rate)


class SileroVAD:
    """Streaming voice activity detector with periodic partial snapshots for low-latency subtitles."""

    WINDOW_SIZE = 512  # Silero VAD requires 512 samples (32ms) at 16kHz

    def __init__(
        self,
        model_path: Path | str,
        sample_rate: int = 16000,
        threshold: float = 0.40,
        min_silence_duration: float = 0.40,
        min_speech_duration: float = 0.20,
        max_speech_duration: float = 7.0,
        partial_interval: float = 0.65,
        buffer_size_in_seconds: float = 30.0,
    ) -> None:
        import sherpa_onnx

        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Silero VAD model not found: {model_file}")

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(model_file)
        config.silero_vad.threshold = threshold
        config.silero_vad.min_silence_duration = min_silence_duration
        config.silero_vad.min_speech_duration = min_speech_duration
        config.silero_vad.max_speech_duration = max_speech_duration
        config.silero_vad.window_size = self.WINDOW_SIZE
        config.sample_rate = sample_rate
        config.num_threads = 1
        config.provider = "cpu"

        self._sample_rate = sample_rate
        self._max_speech_samples = int(max(1.5, max_speech_duration) * sample_rate)
        self._partial_interval_samples = int(max(0.0, partial_interval) * sample_rate)
        self._min_partial_samples = int(0.35 * sample_rate)
        self._vad = sherpa_onnx.VoiceActivityDetector(
            config, buffer_size_in_seconds=buffer_size_in_seconds
        )
        self._residual = np.empty(0, dtype=np.float32)

        # Rolling pre-roll (256ms = 8 frames) + active speech accumulator for live partial ASR
        self._preroll: deque[np.ndarray] = deque(maxlen=8)
        self._active_frames: list[np.ndarray] = []
        self._active_samples: int = 0
        self._samples_since_partial: int = 0
        self._in_speech: bool = False

        logger.info(
            "SileroVAD initialized (threshold={}, min_silence={}s, max_speech={}s, partial={}s)",
            threshold,
            min_silence_duration,
            max_speech_duration,
            partial_interval,
        )

    def accept_waveform(self, samples: np.ndarray) -> list[SpeechSegment]:
        """Feed 16kHz mono float32 audio and return final segments and/or live partial snapshots."""
        if samples.size == 0:
            return []

        buf = (
            np.concatenate([self._residual, samples.astype(np.float32, copy=False)])
            if self._residual.size > 0
            else samples.astype(np.float32, copy=False)
        )

        emitted: list[SpeechSegment] = []
        offset = 0
        total = buf.size
        while offset + self.WINDOW_SIZE <= total:
            frame = buf[offset : offset + self.WINDOW_SIZE]
            self._vad.accept_waveform(frame)
            offset += self.WINDOW_SIZE

            # Check if VAD finalized any complete utterance(s)
            finals = self._drain_segments()
            if finals:
                emitted.extend(finals)
                self._reset_active_buffer()
                self._in_speech = self._vad.is_speech_detected()
                continue

            speaking = self._vad.is_speech_detected()
            if speaking:
                if not self._in_speech:
                    self._in_speech = True
                    self._active_frames = list(self._preroll)
                    self._active_samples = sum(f.size for f in self._active_frames)
                    self._samples_since_partial = 0
                frame_copy = frame.copy()
                self._active_frames.append(frame_copy)
                self._active_samples += frame_copy.size
                self._samples_since_partial += frame_copy.size

                # Smart low-energy split at max_speech_duration: find quietest dip in last ~0.75s
                # and preserve the tail frames for the next utterance so words are never chopped!
                if self._active_samples >= self._max_speech_samples:
                    split_idx = self._find_low_energy_split(self._active_frames)
                    head_frames = self._active_frames[:split_idx]
                    tail_frames = self._active_frames[split_idx:]
                    if head_frames:
                        emitted.append(
                            SpeechSegment(
                                samples=np.concatenate(head_frames),
                                sample_rate=self._sample_rate,
                                is_partial=False,
                            )
                        )
                    self._vad.reset()
                    self._active_frames = tail_frames
                    self._active_samples = sum(f.size for f in tail_frames)
                    self._samples_since_partial = 0
                    self._in_speech = bool(tail_frames)
                    continue

                if (
                    self._partial_interval_samples > 0
                    and self._active_samples >= self._min_partial_samples
                    and self._samples_since_partial >= self._partial_interval_samples
                ):
                    snapshot = np.concatenate(self._active_frames)
                    emitted.append(
                        SpeechSegment(
                            samples=snapshot,
                            sample_rate=self._sample_rate,
                            is_partial=True,
                        )
                    )
                    self._samples_since_partial = 0
            else:
                self._in_speech = False
                self._preroll.append(frame.copy())
                if self._active_frames:
                    self._reset_active_buffer()

        self._residual = buf[offset:].copy() if offset < total else np.empty(0, dtype=np.float32)
        return emitted

    def flush(self) -> list[SpeechSegment]:
        """Flush buffered speech at end of session."""
        if self._residual.size > 0:
            padded = np.zeros(self.WINDOW_SIZE, dtype=np.float32)
            padded[: self._residual.size] = self._residual
            self._vad.accept_waveform(padded)
            self._residual = np.empty(0, dtype=np.float32)
        self._vad.flush()
        self._reset_active_buffer()
        return self._drain_segments()

    def reset(self) -> None:
        self._vad.reset()
        self._residual = np.empty(0, dtype=np.float32)
        self._preroll.clear()
        self._reset_active_buffer()
        self._in_speech = False

    @staticmethod
    def _find_low_energy_split(frames: list[np.ndarray]) -> int:
        """Find the lowest-RMS-energy frame in the trailing ~0.75s (24 frames) for clean splitting."""
        n = len(frames)
        if n <= 16:
            return n
        search_start = max(n // 2, n - 24)
        best_idx = n
        best_energy = float("inf")
        for i in range(search_start, n):
            energy = float(np.mean(frames[i] * frames[i]))
            if energy < best_energy:
                best_energy = energy
                best_idx = i + 1
        return best_idx

    def _reset_active_buffer(self) -> None:
        self._active_frames = []
        self._active_samples = 0
        self._samples_since_partial = 0

    def _drain_segments(self) -> list[SpeechSegment]:
        segments: list[SpeechSegment] = []
        while not self._vad.empty():
            seg = self._vad.front
            samples = np.asarray(seg.samples, dtype=np.float32)
            self._vad.pop()
            if samples.size > 0:
                segments.append(
                    SpeechSegment(samples=samples, sample_rate=self._sample_rate, is_partial=False)
                )
        return segments
