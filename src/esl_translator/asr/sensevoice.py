"""SenseVoice ASR engine backed by sherpa-onnx."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from esl_translator.asr.base import ASRResult


class SenseVoiceEngine:
    """Fast local multilingual ASR (zh/en/ja/ko/yue) with built-in punctuation."""

    def __init__(
        self,
        model_dir: Path | str,
        language: str = "auto",
        num_threads: int = 4,
        use_itn: bool = True,
        use_int8: bool = True,
        provider: str = "cpu",
    ) -> None:
        self._model_dir = Path(model_dir)
        self._language = "" if language == "auto" else language
        self._num_threads = num_threads
        self._use_itn = use_itn
        self._use_int8 = use_int8
        self._provider = provider
        self._recognizer: Any = None

    @property
    def name(self) -> str:
        return "sensevoice"

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    def load(self) -> None:
        if self._recognizer is not None:
            return
        import sherpa_onnx

        model_int8 = self._model_dir / "model.int8.onnx"
        model_fp32 = self._model_dir / "model.onnx"
        if self._use_int8 and model_int8.exists():
            model_file = model_int8
        elif model_fp32.exists():
            model_file = model_fp32
        else:
            model_file = model_int8
        tokens_file = self._model_dir / "tokens.txt"

        if not model_file.exists() or not tokens_file.exists():
            raise FileNotFoundError(
                f"SenseVoice model files not found in {self._model_dir} "
                "(expected model.int8.onnx/model.onnx and tokens.txt)"
            )

        t0 = time.perf_counter()
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_file),
            tokens=str(tokens_file),
            num_threads=self._num_threads,
            use_itn=self._use_itn,
            language=self._language,
            provider=self._provider,
            debug=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "SenseVoice loaded from {} ({:.0f} ms, threads={})",
            model_file.name,
            elapsed_ms,
            self._num_threads,
        )

    def unload(self) -> None:
        if self._recognizer is not None:
            self._recognizer = None
            gc.collect()
            logger.info("SenseVoice unloaded")

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        is_partial: bool = False,
    ) -> ASRResult:
        if self._recognizer is None:
            self.load()
        if samples.size == 0:
            return ASRResult(text="", language="", latency_ms=0.0)

        t0 = time.perf_counter()
        # Pad 160ms of silence on both ends to prevent edge-syllable clipping in SenseVoice CTC
        pad = np.zeros(int(sample_rate * 0.16), dtype=np.float32)
        padded = np.concatenate((pad, samples.astype(np.float32, copy=False), pad))
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, padded)
        self._recognizer.decode_stream(stream)
        result = stream.result
        latency_ms = (time.perf_counter() - t0) * 1000

        text = (result.text or "").strip()
        lang = getattr(result, "lang", "") or ""
        return ASRResult(text=text, language=lang, latency_ms=latency_ms)
