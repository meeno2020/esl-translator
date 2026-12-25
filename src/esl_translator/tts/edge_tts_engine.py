"""Edge-TTS engine with zero-dependency in-memory MP3 decoding via PyAV."""

from __future__ import annotations

import asyncio
import io
import time

import av
import edge_tts
import numpy as np
from loguru import logger

from esl_translator.tts.base import TTSAudio

EDGE_VOICE_PRESETS: list[tuple[str, str]] = [
    ("en-US-AndrewNeural", "英文男声 — Andrew (自然美音，推荐)"),
    ("en-US-AriaNeural", "英文女声 — Aria (清晰美音)"),
    ("en-US-GuyNeural", "英文男声 — Guy (沉稳美音)"),
    ("en-GB-RyanNeural", "英文男声 — Ryan (英音)"),
    ("en-GB-SoniaNeural", "英文女声 — Sonia (英音)"),
    ("zh-CN-YunxiNeural", "中文男声 — 云希"),
    ("zh-CN-XiaoxiaoNeural", "中文女声 — 晓晓"),
]


def decode_mp3_bytes_to_float32(mp3_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode MP3 bytes in memory to mono float32 PCM using PyAV (no external ffmpeg)."""
    if not mp3_bytes:
        return np.empty(0, dtype=np.float32), 24000

    chunks: list[np.ndarray] = []
    sample_rate = 24000
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        stream = container.streams.audio[0]
        sample_rate = int(stream.rate or 24000)
        resampler = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=sample_rate
        )
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32, copy=False))

    if not chunks:
        return np.empty(0, dtype=np.float32), sample_rate
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32), sample_rate


class EdgeTTSEngine:
    """Fast online Microsoft Edge Neural TTS engine (free, high-quality voices)."""

    def __init__(self, voice: str = "en-US-AndrewNeural", rate: str = "+0%") -> None:
        self._voice = voice
        self._rate = rate

    @property
    def name(self) -> str:
        return f"edge-tts ({self._voice})"

    def synthesize(self, text: str, voice: str | None = None) -> TTSAudio:
        cleaned = text.strip()
        if not cleaned:
            return TTSAudio(samples=np.empty(0, dtype=np.float32), sample_rate=24000, latency_ms=0.0)

        use_voice = voice or self._voice
        t0 = time.perf_counter()

        async def _fetch() -> bytes:
            comm = edge_tts.Communicate(cleaned, voice=use_voice, rate=self._rate)
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        mp3_bytes = asyncio.run(_fetch())
        samples, sr = decode_mp3_bytes_to_float32(mp3_bytes)
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "EdgeTTS synthesized {:.2f}s audio in {:.0f} ms (voice={})",
            samples.size / sr if sr else 0.0,
            latency_ms,
            use_voice,
        )
        return TTSAudio(samples=samples, sample_rate=sr, latency_ms=latency_ms)
