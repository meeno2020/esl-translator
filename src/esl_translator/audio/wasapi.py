"""Windows WASAPI Loopback system audio capture via PyAudioWPatch."""

from __future__ import annotations

import queue
import sys
import threading
from typing import Any, Callable

import numpy as np
from loguru import logger

from esl_translator.audio.base import AudioChunkCallback, AudioDeviceInfo
from esl_translator.audio.resampler import StreamingResampler


class WasapiLoopbackCapture:
    """Captures Windows system playback audio without needing virtual drivers.

    Heavy DSP resampling is decoupled from the real-time PortAudio callback onto a
    dedicated worker thread to prevent audio buffer overflows and boundary clicks.
    """

    def __init__(
        self,
        device_name: str = "",
        target_sample_rate: int = 16000,
        chunk_ms: int = 64,
        on_status: Callable[[str], None] | None = None,
        watchdog_interval: float = 2.5,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WasapiLoopbackCapture is only supported on Windows.")
        self._device_name = device_name
        self._target_sr = target_sample_rate
        self._chunk_ms = chunk_ms
        self._on_status = on_status
        self._watchdog_interval = watchdog_interval
        self._running = False
        self._lock = threading.Lock()
        self._pa: Any = None
        self._stream: Any = None
        self._on_chunk: AudioChunkCallback | None = None
        self._src_sr: int = 48000
        self._src_channels: int = 2
        self._active_device_name: str = ""
        self._resampler: StreamingResampler | None = None
        self._raw_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=128)
        self._dsp_thread: threading.Thread | None = None
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def _import_pyaudio(self) -> Any:
        import pyaudiowpatch as pyaudio  # type: ignore[import-untyped]

        return pyaudio

    def list_devices(self) -> list[AudioDeviceInfo]:
        pyaudio = self._import_pyaudio()
        devices: list[AudioDeviceInfo] = []
        with pyaudio.PyAudio() as pa:
            default_name = ""
            try:
                wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
                default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
                default_name = str(default_speakers["name"])
            except Exception as exc:
                logger.warning("Failed to query default WASAPI output device: {}", exc)

            for loopback in pa.get_loopback_device_info_generator():
                name = str(loopback["name"])
                devices.append(
                    AudioDeviceInfo(
                        index=int(loopback["index"]),
                        name=name,
                        sample_rate=int(loopback["defaultSampleRate"]),
                        channels=int(loopback["maxInputChannels"]),
                        is_loopback=True,
                        is_default=bool(default_name and default_name in name),
                    )
                )
        return devices

    def _resolve_device(self, pa: Any, pyaudio: Any) -> dict[str, Any]:
        if self._device_name:
            needle = self._device_name.lower()
            for loopback in pa.get_loopback_device_info_generator():
                if needle in str(loopback["name"]).lower():
                    return loopback
            logger.warning(
                "Configured loopback device '{}' not found; falling back to default speakers.",
                self._device_name,
            )

        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        if not default_speakers.get("isLoopbackDevice", False):
            for loopback in pa.get_loopback_device_info_generator():
                if default_speakers["name"] in loopback["name"]:
                    return loopback
            raise RuntimeError(
                f"Could not find WASAPI loopback device for default speakers: {default_speakers['name']}"
            )
        return default_speakers

    def _open_stream_locked(self) -> str:
        pyaudio = self._import_pyaudio()
        self._pa = pyaudio.PyAudio()
        device = self._resolve_device(self._pa, pyaudio)
        self._src_sr = int(device["defaultSampleRate"])
        self._src_channels = max(1, int(device["maxInputChannels"]))
        self._active_device_name = str(device["name"])
        frames_per_buffer = max(256, int(self._src_sr * self._chunk_ms / 1000))

        self._resampler = StreamingResampler(
            orig_sr=self._src_sr,
            channels=self._src_channels,
            target_sr=self._target_sr,
        )

        logger.info(
            "Opening WASAPI loopback: '{}' ({} Hz, {} ch, chunk={} frames)",
            self._active_device_name,
            self._src_sr,
            self._src_channels,
            frames_per_buffer,
        )

        def _callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
            if self._running and in_data:
                try:
                    self._raw_queue.put_nowait(in_data)
                except queue.Full:
                    pass
            return (None, pyaudio.paContinue)

        self._stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=self._src_channels,
            rate=self._src_sr,
            frames_per_buffer=frames_per_buffer,
            input=True,
            input_device_index=int(device["index"]),
            stream_callback=_callback,
        )
        self._stream.start_stream()
        return self._active_device_name

    def _close_stream_only_locked(self) -> None:
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception as exc:
                logger.debug("Error closing WASAPI stream: {}", exc)
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception as exc:
                logger.debug("Error terminating PyAudio: {}", exc)
            self._pa = None

    def start(self, on_chunk: AudioChunkCallback) -> None:
        with self._lock:
            if self._running:
                return
            try:
                self._on_chunk = on_chunk
                while not self._raw_queue.empty():
                    try:
                        self._raw_queue.get_nowait()
                    except queue.Empty:
                        break

                self._running = True
                self._open_stream_locked()

                self._dsp_thread = threading.Thread(
                    target=self._dsp_worker,
                    name="esl-audio-dsp",
                    daemon=True,
                )
                self._dsp_thread.start()

                self._watchdog_stop.clear()
                self._watchdog_thread = threading.Thread(
                    target=self._watchdog_worker,
                    name="esl-audio-watchdog",
                    daemon=True,
                )
                self._watchdog_thread.start()
            except Exception:
                self._running = False
                self._cleanup_locked()
                raise

    def _dsp_worker(self) -> None:
        while self._running:
            try:
                raw = self._raw_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if raw is None:
                break
            cb = self._on_chunk
            resampler = self._resampler
            if cb is None or resampler is None:
                continue
            pcm = np.frombuffer(raw, dtype=np.float32)
            mono_16k = resampler.process(pcm)
            if mono_16k.size > 0:
                try:
                    cb(mono_16k)
                except Exception as exc:
                    logger.exception("Audio chunk callback error: {}", exc)

    def _query_default_loopback_name(self) -> str:
        pyaudio = self._import_pyaudio()
        with pyaudio.PyAudio() as pa:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            spk_name = str(default_speakers["name"])
            for loopback in pa.get_loopback_device_info_generator():
                if spk_name in str(loopback["name"]):
                    return str(loopback["name"])
        return ""

    def _watchdog_worker(self) -> None:
        """Detect default playback device switches or broken streams and auto-reconnect."""
        while not self._watchdog_stop.wait(self._watchdog_interval):
            if not self._running:
                break
            need_reconnect = False
            reason = ""
            try:
                stream_active = self._stream is not None and self._stream.is_active()
            except Exception:
                stream_active = False

            if not stream_active:
                need_reconnect = True
                reason = "音频流中断，正在自动重连"
            elif not self._device_name:
                try:
                    current_default = self._query_default_loopback_name()
                    if current_default and current_default != self._active_device_name:
                        need_reconnect = True
                        reason = f"检测到播放设备切换 -> {current_default}"
                except Exception as exc:
                    logger.debug("Watchdog default device check skipped: {}", exc)

            if need_reconnect:
                logger.info("WASAPI auto-reconnect triggered: {}", reason)
                with self._lock:
                    if not self._running:
                        break
                    self._close_stream_only_locked()
                    try:
                        new_name = self._open_stream_locked()
                        if self._on_status is not None:
                            self._on_status(f"音频已自动重连 -> {new_name}")
                    except Exception as exc:
                        logger.warning("WASAPI auto-reconnect failed: {}", exc)

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._watchdog_stop.set()
            try:
                self._raw_queue.put_nowait(None)
            except queue.Full:
                pass
            self._cleanup_locked()

    def _cleanup_locked(self) -> None:
        self._close_stream_only_locked()
        if self._dsp_thread is not None:
            self._dsp_thread.join(timeout=1.5)
            self._dsp_thread = None
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=1.5)
            self._watchdog_thread = None
        self._on_chunk = None
