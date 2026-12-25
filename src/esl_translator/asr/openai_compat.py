"""OpenAI-compatible remote/standalone ASR engine (/v1/audio/transcriptions).

Supports:
- Local standalone ASR servers (e.g. D:\\NOGPULLM SenseVoice / MegaSince2026 Whisper / whisper.cpp)
- Cloud OpenAI-compatible APIs (OpenAI gpt-4o-transcribe / whisper-1, Groq Whisper, etc.)
"""

from __future__ import annotations

import io
import time
import wave

import numpy as np
from loguru import logger
from openai import APIConnectionError, AuthenticationError, OpenAI

from esl_translator.asr.base import ASRResult


def pcm_float32_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode 16kHz mono float32 PCM into in-memory 16-bit WAV bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    int16_pcm = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_pcm.tobytes())
    return buf.getvalue()


class OpenAICompatibleASREngine:
    """Calls any OpenAI-compatible /v1/audio/transcriptions HTTP endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "sensevoice",
        language: str = "auto",
        initial_prompt: str = "",
        timeout_seconds: float = 15.0,
    ) -> None:
        self._base_url = base_url.strip()
        self._api_key = api_key.strip()
        self._model = model.strip() or "whisper-1"
        self._language = None if language in {"", "auto"} else language
        self._initial_prompt = initial_prompt.strip()
        self._timeout = timeout_seconds
        self._client: OpenAI | None = None

    @property
    def name(self) -> str:
        return f"api-asr ({self._model})"

    @property
    def is_loaded(self) -> bool:
        return self._client is not None

    def load(self) -> None:
        if self._client is not None:
            return
        self._client = OpenAI(
            base_url=self._base_url,
            api_key=self._api_key or "not-needed",
            timeout=self._timeout,
            max_retries=0,
        )
        logger.info("OpenAICompatibleASREngine ready ({} @ {})", self._model, self._base_url)

    def unload(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        is_partial: bool = False,
    ) -> ASRResult:
        if self._client is None:
            self.load()
        assert self._client is not None
        if samples.size == 0:
            return ASRResult(text="", language="", latency_ms=0.0)

        t0 = time.perf_counter()
        wav_bytes = pcm_float32_to_wav_bytes(samples, sample_rate=sample_rate)
        audio_file = io.BytesIO(wav_bytes)
        audio_file.name = "audio.wav"

        kwargs: dict = {
            "model": self._model,
            "file": audio_file,
        }
        if self._language:
            kwargs["language"] = self._language
        if self._initial_prompt:
            kwargs["prompt"] = self._initial_prompt

        try:
            resp = self._client.audio.transcriptions.create(**kwargs)
        except APIConnectionError as exc:
            raise RuntimeError(f"无法连接 ASR 服务 ({self._base_url})") from exc
        except AuthenticationError as exc:
            raise RuntimeError("ASR API Key 无效或未配置") from exc

        latency_ms = (time.perf_counter() - t0) * 1000
        text = (getattr(resp, "text", None) or "").strip()
        lang = (getattr(resp, "language", None) or "").strip()
        return ASRResult(text=text, language=lang, latency_ms=latency_ms)

    def health_check(self) -> tuple[bool, str]:
        """Send 0.4s silent WAV to verify endpoint reachability and auth."""
        try:
            self.load()
            silent = np.zeros(6400, dtype=np.float32)
            res = self.transcribe(silent, sample_rate=16000)
            return True, f"OK ({self._model}, {res.latency_ms:.0f}ms)"
        except Exception as exc:
            return False, str(exc)
