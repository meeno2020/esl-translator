"""Reverse simultaneous interpretation (Push-to-Talk): Mic -> ASR -> Translate -> TTS -> VB-Cable."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from loguru import logger

from esl_translator.asr.base import ASRResult
from esl_translator.audio.mic_and_output import MicrophoneRecorder, play_audio_to_device
from esl_translator.config.settings import ReverseSection
from esl_translator.translate.base import TranslatorBackend
from esl_translator.tts.base import TTSEngine

HOTKEY_LABELS: dict[str, str] = {
    "ctrl_r": "右 Ctrl (Windows 推荐)",
    "alt_r": "右 Alt / Option",
    "f9": "F9",
    "f10": "F10",
}


@dataclass(frozen=True)
class ReverseEvent:
    source_text: str
    translated_text: str
    output_device: str = ""
    total_ms: float = 0.0
    error: str = ""


TranscribeFn = Callable[[np.ndarray], ASRResult]
PlayFn = Callable[[np.ndarray, int, str], str]


class ReverseInterpreter:
    """Global Push-to-Talk controller for speaking Chinese -> broadcasting English to VB-Cable."""

    def __init__(
        self,
        config: ReverseSection,
        transcribe_fn: TranscribeFn,
        translator: TranslatorBackend,
        tts: TTSEngine,
        recorder: MicrophoneRecorder | None = None,
        play_fn: PlayFn = play_audio_to_device,
        on_status: Callable[[str], None] | None = None,
        on_result: Callable[[ReverseEvent], None] | None = None,
    ) -> None:
        self._cfg = config
        self._transcribe_fn = transcribe_fn
        self._translator = translator
        self._tts = tts
        self._recorder = recorder or MicrophoneRecorder(device_name=config.mic_device)
        self._play_fn = play_fn
        self._on_status = on_status
        self._on_result = on_result

        self._listener = None
        self._key_down = False
        self._busy = False
        self._lock = threading.Lock()

    def _emit_status(self, msg: str) -> None:
        logger.info("[Reverse] {}", msg)
        if self._on_status is not None:
            try:
                self._on_status(msg)
            except Exception as exc:
                logger.debug("Reverse status callback error: {}", exc)

    def _emit_result(self, ev: ReverseEvent) -> None:
        if self._on_result is not None:
            try:
                self._on_result(ev)
            except Exception as exc:
                logger.exception("Reverse result callback error: {}", exc)

    def start(self) -> None:
        if not self._cfg.enabled:
            return
        if self._listener is not None:
            return
        from pynput import keyboard

        target_key = self._resolve_pynput_key(self._cfg.hotkey, keyboard.Key)

        def _on_press(key) -> None:
            if key == target_key:
                self.trigger_press()

        def _on_release(key) -> None:
            if key == target_key:
                self.trigger_release()

        self._listener = keyboard.Listener(on_press=_on_press, on_release=_on_release)
        self._listener.daemon = True
        self._listener.start()
        logger.info("Reverse PTT hotkey listener started (hotkey={})", self._cfg.hotkey)

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception as exc:
                logger.debug("Error stopping hotkey listener: {}", exc)
            self._listener = None
        if self._recorder.is_recording:
            self._recorder.stop()
        self._key_down = False

    @staticmethod
    def _resolve_pynput_key(hotkey_name: str, key_enum):
        mapping = {
            "ctrl_r": key_enum.ctrl_r,
            "alt_r": key_enum.alt_r,
            "f9": key_enum.f9,
            "f10": key_enum.f10,
        }
        return mapping.get(hotkey_name.lower(), key_enum.ctrl_r)

    def trigger_press(self) -> None:
        with self._lock:
            if self._key_down or self._busy:
                return
            self._key_down = True
        try:
            self._recorder.start()
            label = HOTKEY_LABELS.get(self._cfg.hotkey, self._cfg.hotkey)
            self._emit_status(f"🎤 反向同传录音中...（松开 {label} 发送至虚拟麦克风）")
        except Exception as exc:
            logger.exception("Failed to start PTT mic: {}", exc)
            with self._lock:
                self._key_down = False
            self._emit_status(f"麦克风启动失败: {exc}")

    def trigger_release(self) -> None:
        with self._lock:
            if not self._key_down:
                return
            self._key_down = False
            self._busy = True

        audio = self._recorder.stop()
        threading.Thread(target=self._process_audio, args=(audio,), daemon=True).start()

    def _process_audio(self, audio: np.ndarray) -> None:
        t0 = time.perf_counter()
        try:
            # Ignore accidental taps shorter than 0.25s
            if audio.size < 4000:
                self._emit_status("录音过短，已忽略")
                return

            self._emit_status("⏳ 反向同传：正在识别并翻译...")
            asr_res = self._transcribe_fn(audio)
            source_text = (asr_res.text or "").strip()
            if not source_text:
                self._emit_status("未检测到有效语音")
                return

            parts = list(
                self._translator.translate_stream(
                    source_text,
                    source_lang=self._cfg.source_lang,
                    target_lang=self._cfg.target_lang,
                )
            )
            translated = "".join(parts).strip()
            if not translated:
                raise RuntimeError("翻译返回为空")

            self._emit_status(f"🔊 反向同传合成播报中: {translated[:40]}")
            tts_audio = self._tts.synthesize(translated, voice=self._cfg.tts_voice)
            if tts_audio.samples.size == 0:
                raise RuntimeError("TTS 合成音频为空")

            out_name = self._play_fn(
                tts_audio.samples, tts_audio.sample_rate, self._cfg.output_device
            )
            total_ms = (time.perf_counter() - t0) * 1000
            self._emit_status(f"✓ 反向同传已播报 ({total_ms:.0f}ms) -> {out_name}")
            self._emit_result(
                ReverseEvent(
                    source_text=source_text,
                    translated_text=translated,
                    output_device=out_name,
                    total_ms=total_ms,
                )
            )
        except Exception as exc:
            logger.warning("Reverse interpretation failed: {}", exc)
            self._emit_status(f"反向同传失败: {exc}")
            self._emit_result(
                ReverseEvent(
                    source_text="",
                    translated_text="",
                    total_ms=(time.perf_counter() - t0) * 1000,
                    error=str(exc),
                )
            )
        finally:
            with self._lock:
                self._busy = False
