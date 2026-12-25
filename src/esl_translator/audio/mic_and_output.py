"""Microphone recording and virtual-cable audio playback via sounddevice."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import sounddevice as sd
from loguru import logger

from esl_translator.audio.base import AudioDeviceInfo
from esl_translator.audio.resampler import resample_to_mono_16k


def list_input_microphones() -> list[AudioDeviceInfo]:
    """List available input microphones (preferring WASAPI/MME without loopback duplicates)."""
    devices: list[AudioDeviceInfo] = []
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    seen_names: set[str] = set()
    for idx, info in enumerate(sd.query_devices()):
        if int(info["max_input_channels"]) <= 0:
            continue
        name = str(info["name"])
        if "[loopback]" in name.lower() or name in seen_names:
            continue
        seen_names.add(name)
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                sample_rate=int(info["default_samplerate"]),
                channels=int(info["max_input_channels"]),
                is_loopback=False,
                is_default=(idx == default_in),
            )
        )
    return devices


def list_output_devices() -> list[AudioDeviceInfo]:
    """List available audio output devices (including VB-Cable / BlackHole virtual cables)."""
    devices: list[AudioDeviceInfo] = []
    default_out = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    seen_names: set[str] = set()
    for idx, info in enumerate(sd.query_devices()):
        if int(info["max_output_channels"]) <= 0:
            continue
        name = str(info["name"])
        if name in seen_names:
            continue
        seen_names.add(name)
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                sample_rate=int(info["default_samplerate"]),
                channels=int(info["max_output_channels"]),
                is_loopback=False,
                is_default=(idx == default_out),
            )
        )
    return devices


def resolve_output_device(preferred_name: str = "") -> AudioDeviceInfo | None:
    """Resolve output device by preferred substring, or auto-detect VB-Cable / BlackHole."""
    outputs = list_output_devices()
    if preferred_name:
        needle = preferred_name.lower()
        for dev in outputs:
            if needle in dev.name.lower():
                return dev

    # Auto-detect common virtual audio cables (VB-Cable on Windows, BlackHole on macOS)
    for keyword in ("cable input", "vb-audio", "blackhole"):
        for dev in outputs:
            if keyword in dev.name.lower():
                return dev

    # Fallback to system default output
    for dev in outputs:
        if dev.is_default:
            return dev
    return outputs[0] if outputs else None


def play_audio_to_device(
    samples: np.ndarray,
    sample_rate: int,
    device_name: str = "",
) -> str:
    """Play float32 mono audio to the resolved output device (resampling to device native rate)."""
    if samples.size == 0:
        return ""

    dev = resolve_output_device(device_name)
    if dev is None:
        raise RuntimeError("未找到可用的音频输出设备")

    audio = np.ascontiguousarray(samples, dtype=np.float32)
    target_sr = dev.sample_rate
    if sample_rate != target_sr:
        audio = resample_to_mono_16k(audio, orig_sr=sample_rate, channels=1, target_sr=target_sr)

    # Match output channel count (e.g., mono -> stereo for VB-Cable 2ch)
    out_channels = min(2, max(1, dev.channels))
    if out_channels == 2:
        play_buf = np.column_stack([audio, audio])
    else:
        play_buf = audio

    logger.info("Playing {:.2f}s TTS audio to '{}' ({} Hz)", audio.size / target_sr, dev.name, target_sr)
    sd.play(play_buf, samplerate=target_sr, device=dev.index, blocking=True)
    return dev.name


class MicrophoneRecorder:
    """Push-to-Talk microphone recorder capturing 16kHz mono float32 audio."""

    def __init__(self, device_name: str = "", target_sample_rate: int = 16000) -> None:
        self._device_name = device_name
        self._target_sr = target_sample_rate
        self._lock = threading.Lock()
        self._recording = False
        self._stream: Any = None
        self._chunks: list[np.ndarray] = []
        self._src_sr: int = 16000

    @property
    def is_recording(self) -> bool:
        return self._recording

    def _resolve_mic_index(self) -> tuple[int | None, int]:
        if self._device_name:
            needle = self._device_name.lower()
            for dev in list_input_microphones():
                if needle in dev.name.lower():
                    return dev.index, dev.sample_rate
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        if default_in is not None and int(default_in) >= 0:
            info = sd.query_devices(int(default_in))
            return int(default_in), int(info["default_samplerate"])
        return None, 16000

    def start(self) -> None:
        with self._lock:
            if self._recording:
                return
            dev_idx, sr = self._resolve_mic_index()
            self._src_sr = sr
            self._chunks = []

            def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                if self._recording and indata.size > 0:
                    self._chunks.append(indata[:, 0].copy())

            self._stream = sd.InputStream(
                device=dev_idx,
                channels=1,
                samplerate=sr,
                dtype="float32",
                callback=_cb,
            )
            self._recording = True
            self._stream.start()
            logger.info("PTT microphone recording started (device={}, {} Hz)", dev_idx, sr)

    def stop(self) -> np.ndarray:
        """Stop recording and return the full 16kHz mono float32 audio buffer."""
        with self._lock:
            if not self._recording:
                return np.empty(0, dtype=np.float32)
            self._recording = False
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception as exc:
                    logger.debug("Error closing mic stream: {}", exc)
                self._stream = None

            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            raw = np.concatenate(self._chunks)
            self._chunks = []

        if self._src_sr != self._target_sr:
            return resample_to_mono_16k(raw, orig_sr=self._src_sr, channels=1, target_sr=self._target_sr)
        return np.ascontiguousarray(raw, dtype=np.float32)
