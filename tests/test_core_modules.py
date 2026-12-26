"""Unit and smoke tests for Phase 0 core modules."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from esl_translator.asr.base import ASRResult
from esl_translator.audio.resampler import StreamingResampler, resample_to_mono_16k
from esl_translator.config.settings import load_settings
from esl_translator.core.pipeline import PipelineManager, SubtitleEvent, is_same_language
from esl_translator.vad.silero import SpeechSegment


def test_load_default_settings() -> None:
    settings = load_settings(
        config_path=Path("nonexistent_config.yaml"),
        default_path=Path("config.default.yaml"),
    )
    assert settings.audio.target_sample_rate == 16000
    assert settings.asr.api_base_url.endswith("/v1")
    assert "ollama" in settings.translation.providers
    assert "deepseek" in settings.translation.providers


def test_resample_stereo_48k_to_mono_16k() -> None:
    orig_sr = 48000
    duration = 0.5
    t = np.linspace(0, duration, int(orig_sr * duration), endpoint=False, dtype=np.float32)
    sine = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    stereo = np.column_stack([sine, sine]).reshape(-1)

    mono_16k = resample_to_mono_16k(stereo, orig_sr=48000, channels=2, target_sr=16000)
    assert mono_16k.dtype == np.float32
    assert abs(mono_16k.size - 8000) <= 4


class _FakeAudio:
    def __init__(self) -> None:
        self._running = False
        self._cb = None

    @property
    def is_running(self) -> bool:
        return self._running

    def list_devices(self):
        return []

    def start(self, on_chunk) -> None:
        self._running = True
        self._cb = on_chunk

    def push(self, chunk: np.ndarray) -> None:
        if self._cb is not None:
            self._cb(chunk)

    def stop(self) -> None:
        self._running = False


class _FakeVAD:
    def __init__(self) -> None:
        self._emitted = False

    def reset(self) -> None:
        self._emitted = False

    def accept_waveform(self, samples: np.ndarray) -> list[SpeechSegment]:
        if not self._emitted:
            self._emitted = True
            return [SpeechSegment(samples=samples, sample_rate=16000)]
        return []

    def flush(self) -> list[SpeechSegment]:
        return []


class _FakeASR:
    def __init__(self) -> None:
        self.loaded = False

    @property
    def name(self) -> str:
        return "fake-asr"

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def transcribe(
        self, samples: np.ndarray, sample_rate: int = 16000, *, is_partial: bool = False
    ) -> ASRResult:
        return ASRResult(text="Hello everyone, welcome to the meeting.", language="en", latency_ms=12.5)


class _FakeTranslator:
    def translate_stream(
        self,
        text: str,
        source_lang: str = "auto",
        target_lang: str = "中文",
        context: list[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        for token in ["大家好，", "欢迎参加", "会议。"]:
            yield token

    def health_check(self) -> tuple[bool, str]:
        return True, "OK"


def test_pipeline_end_to_end_streaming() -> None:
    events: list[SubtitleEvent] = []
    audio = _FakeAudio()
    pipeline = PipelineManager(
        audio_capture=audio,
        vad=_FakeVAD(),  # type: ignore[arg-type]
        asr=_FakeASR(),
        translator=_FakeTranslator(),
        on_event=events.append,
    )
    pipeline.start()
    try:
        audio.push(np.ones(1600, dtype=np.float32) * 0.1)
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if any(e.is_final for e in events):
                break
            time.sleep(0.05)
    finally:
        pipeline.stop()

    assert len(events) >= 2
    final = [e for e in events if e.is_final][-1]
    assert final.source_text == "Hello everyone, welcome to the meeting."
    assert final.translated_text == "大家好，欢迎参加会议。"
    assert final.error == ""


def test_overlay_widget_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.config.settings import OverlaySection
    from esl_translator.ui.overlay import SubtitleOverlayWindow

    app = QApplication.instance() or QApplication([])
    win = SubtitleOverlayWindow(OverlaySection(), provider_label="ollama: qwen2.5:7b")
    win._handle_subtitle(
        SubtitleEvent(
            utterance_id=1,
            source_text="Good morning!",
            translated_text="早上好！",
            is_final=True,
            asr_ms=50.0,
            ttft_ms=120.0,
            total_ms=200.0,
        )
    )
    assert "Good morning!" in win._source_label.text()
    assert "早上好！" in win._target_label.text()
    win.close()
    app.processEvents()


def test_is_same_language_detection() -> None:
    assert is_same_language("大家好，今天我们来聊聊人工智能。", "<|zh|>", "中文") is True
    assert is_same_language("今天天气不错", "", "中文") is True
    assert is_same_language("Hello everyone, welcome back.", "<|en|>", "中文") is False
    assert is_same_language("Hello everyone, welcome back.", "<|en|>", "English") is True


def test_asr_not_blocked_by_slow_failing_translator() -> None:
    """Verify ASR emits utterances immediately even if translation is slow/failing."""
    events: list[SubtitleEvent] = []

    class _MultiVAD:
        def reset(self) -> None:
            pass

        def accept_waveform(self, samples: np.ndarray) -> list[SpeechSegment]:
            return [SpeechSegment(samples=samples, sample_rate=16000)]

        def flush(self) -> list[SpeechSegment]:
            return []

    class _SlowFailingTranslator:
        def translate_stream(self, text, source_lang="auto", target_lang="中文", context=None):
            time.sleep(0.6)
            raise RuntimeError("无法连接翻译服务")
            yield ""  # pragma: no cover

        def health_check(self):
            return False, "down"

    audio = _FakeAudio()
    pipeline = PipelineManager(
        audio_capture=audio,
        vad=_MultiVAD(),  # type: ignore[arg-type]
        asr=_FakeASR(),
        translator=_SlowFailingTranslator(),
        skip_same_language=False,
        on_event=events.append,
    )
    pipeline.start()
    try:
        t0 = time.perf_counter()
        audio.push(np.ones(1600, dtype=np.float32) * 0.1)
        audio.push(np.ones(1600, dtype=np.float32) * 0.1)
        audio.push(np.ones(1600, dtype=np.float32) * 0.1)

        deadline = time.time() + 1.5
        while time.time() < deadline:
            asr_uids = {e.utterance_id for e in events}
            if len(asr_uids) >= 3:
                break
            time.sleep(0.02)
        asr_elapsed = time.perf_counter() - t0
    finally:
        pipeline.stop()

    assert len({e.utterance_id for e in events}) == 3
    # All 3 ASR utterances should arrive well before 3 * 0.6s = 1.8s
    assert asr_elapsed < 0.45


def test_streaming_resampler_chunk_continuity() -> None:
    """Ensure stateful 48kHz->16kHz streaming resampling has no boundary spikes across chunks."""
    orig_sr = 48000
    duration = 0.64  # 10 chunks of 64ms
    t = np.linspace(0, duration, int(orig_sr * duration), endpoint=False, dtype=np.float32)
    sine = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    stereo = np.column_stack([sine, sine]).reshape(-1)

    resampler = StreamingResampler(orig_sr=48000, channels=2, target_sr=16000)
    chunk_samples = 3072 * 2  # 64ms stereo
    pieces = [
        resampler.process(stereo[i : i + chunk_samples])
        for i in range(0, stereo.size, chunk_samples)
    ]
    out = np.concatenate(pieces)
    assert out.dtype == np.float32
    assert out.size == 10240  # exact 3:1 decimation of 30720 frames
    # Check smooth continuity across chunk boundaries (max adjacent diff for 440Hz @ 16kHz is ~0.173)
    steady = out[200:]  # skip initial filter transient
    assert float(np.max(np.abs(np.diff(steady)))) < 0.22


def test_partial_and_final_reuse_same_utterance_id() -> None:
    events: list[SubtitleEvent] = []

    class _PartialThenFinalVAD:
        def __init__(self) -> None:
            self._step = 0

        def reset(self) -> None:
            self._step = 0

        def accept_waveform(self, samples: np.ndarray) -> list[SpeechSegment]:
            self._step += 1
            if self._step == 1:
                return [SpeechSegment(samples=samples, sample_rate=16000, is_partial=True)]
            if self._step == 2:
                return [SpeechSegment(samples=samples, sample_rate=16000, is_partial=False)]
            return []

        def flush(self) -> list[SpeechSegment]:
            return []

    audio = _FakeAudio()
    pipeline = PipelineManager(
        audio_capture=audio,
        vad=_PartialThenFinalVAD(),  # type: ignore[arg-type]
        asr=_FakeASR(),
        translator=None,
        on_event=events.append,
    )
    pipeline.start()
    try:
        audio.push(np.ones(1600, dtype=np.float32) * 0.1)
        time.sleep(0.15)
        audio.push(np.ones(1600, dtype=np.float32) * 0.1)
        deadline = time.time() + 2.0
        while time.time() < deadline:
            if any(e.is_final for e in events):
                break
            time.sleep(0.05)
    finally:
        pipeline.stop()

    assert any(e.is_partial for e in events)
    assert any(e.is_final for e in events)
    assert len({e.utterance_id for e in events}) == 1
