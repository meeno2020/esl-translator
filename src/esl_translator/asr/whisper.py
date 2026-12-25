"""Faster-Whisper ASR engine with automatic CUDA GPU acceleration and CPU fallback."""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from esl_translator.asr.base import ASRResult


def _register_nvidia_dll_dirs() -> None:
    """Ensure pip-installed nvidia-cublas/cudnn DLLs are discoverable on Windows."""
    if sys.platform != "win32":
        return
    try:
        import nvidia  # type: ignore[import-not-found]
    except ImportError:
        return

    for base in getattr(nvidia, "__path__", []):
        base_path = Path(base)
        for bin_dir in base_path.glob("*/bin"):
            if bin_dir.is_dir():
                bin_str = str(bin_dir)
                try:
                    os.add_dll_directory(bin_str)
                except OSError:
                    pass
                if bin_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")


DEFAULT_PUNCTUATED_PROMPTS: dict[str, str] = {
    "zh": "以下是简体中文，请注意断句，正确使用逗号、句号、问号和感叹号。你好，欢迎收看本期视频！",
    "en": "Hello, welcome to the meeting. Please transcribe clearly with proper punctuation!",
    "auto": "Hello, welcome to the meeting. 以下是普通话简体中文，请注意断句，正确使用逗号、句号、问号和感叹号。",
}


class FasterWhisperEngine:
    """High-accuracy multilingual ASR powered by CTranslate2 / faster-whisper."""

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        download_root: Path | str | None = None,
        device: str = "auto",
        compute_type: str = "auto",
        language: str = "auto",
        num_threads: int = 4,
        initial_prompt: str = "",
    ) -> None:
        self._model_size = model_size
        self._download_root = str(download_root) if download_root else None
        self._device = device
        self._compute_type = compute_type
        self._language = None if language in {"", "auto"} else language
        self._num_threads = num_threads
        self._hotwords = initial_prompt.strip()
        self._initial_prompt = self._build_initial_prompt(language, initial_prompt)
        self._model: Any = None
        self._active_device: str = "cpu"

    @staticmethod
    def _build_initial_prompt(language: str, user_prompt: str) -> str:
        lang_key = language if language in DEFAULT_PUNCTUATED_PROMPTS else "auto"
        base = DEFAULT_PUNCTUATED_PROMPTS[lang_key]
        custom = user_prompt.strip()
        if not custom:
            return base
        return f"{base} {custom}"

    @property
    def name(self) -> str:
        return f"whisper-{self._model_size} ({self._active_device})"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        import ctranslate2

        dev = self._device
        if dev == "auto":
            dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"

        ctype = self._compute_type
        if ctype == "auto":
            ctype = "float16" if dev == "cuda" else "int8"
        return dev, ctype

    def load(self) -> None:
        if self._model is not None:
            return

        # Speed up HuggingFace downloads in mainland China if user hasn't set HF_ENDPOINT
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        # Disable hf-xet so large model.bin downloads go through hf-mirror instead of blocked Xet CDN
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        _register_nvidia_dll_dirs()

        from faster_whisper import WhisperModel

        dev, ctype = self._resolve_device_and_compute()
        t0 = time.perf_counter()
        try:
            self._model = WhisperModel(
                self._model_size,
                device=dev,
                compute_type=ctype,
                cpu_threads=self._num_threads,
                download_root=self._download_root,
            )
            self._active_device = dev
        except Exception as exc:
            if dev == "cuda":
                logger.warning(
                    "CUDA Whisper load failed ({}); falling back to CPU int8.", exc
                )
                self._model = WhisperModel(
                    self._model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self._num_threads,
                    download_root=self._download_root,
                )
                self._active_device = "cpu"
            else:
                raise

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "FasterWhisper '{}' loaded on {} ({:.0f} ms)",
            self._model_size,
            self._active_device,
            elapsed_ms,
        )

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            gc.collect()
            logger.info("FasterWhisper unloaded")

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        is_partial: bool = False,
    ) -> ASRResult:
        if self._model is None:
            self.load()
        if samples.size == 0:
            return ASRResult(text="", language="", latency_ms=0.0)

        t0 = time.perf_counter()
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        beam_size = 1 if is_partial else 3

        try:
            segments, info = self._model.transcribe(
                audio,
                language=self._language,
                initial_prompt=self._initial_prompt or None,
                hotwords=self._hotwords or None,
                beam_size=beam_size,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,
                without_timestamps=True,
                no_speech_threshold=0.55,
            )
            text = "".join(seg.text for seg in segments).strip()
            lang = getattr(info, "language", "") or ""
        except RuntimeError as exc:
            # Handle runtime CUDA DLL / kernel mismatch by gracefully falling back to CPU once
            if self._active_device == "cuda":
                logger.warning("CUDA inference failed ({}); switching FasterWhisper to CPU.", exc)
                self.unload()
                self._device = "cpu"
                self._compute_type = "int8"
                self.load()
                return self.transcribe(samples, sample_rate=sample_rate, is_partial=is_partial)
            raise

        latency_ms = (time.perf_counter() - t0) * 1000
        return ASRResult(text=text, language=lang, latency_ms=latency_ms)
