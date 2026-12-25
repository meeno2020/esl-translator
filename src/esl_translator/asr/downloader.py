"""Lightweight model manager for downloading the 0.6MB Silero VAD ONNX model."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

import httpx
from loguru import logger

ProgressCallback = Callable[[str, int, int], None]

SILERO_VAD_URLS = [
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-models/resolve/main/silero_vad.onnx",
]


class ModelManager:
    """Ensures the lightweight Silero VAD ONNX model is present locally."""

    def __init__(self, models_dir: Path | str) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def ensure_silero_vad(
        self,
        filename: str = "silero_vad.onnx",
        on_progress: ProgressCallback | None = None,
    ) -> Path:
        target = self.models_dir / filename
        if target.exists() and target.stat().st_size > 100_000:
            return target

        logger.info("Downloading Silero VAD model to {}", target)
        tmp = target.with_suffix(target.suffix + ".part")
        last_exc: Exception | None = None
        for url in SILERO_VAD_URLS:
            try:
                logger.info("Fetching silero_vad from {}", url)
                with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                    with client.stream("GET", url) as resp:
                        resp.raise_for_status()
                        total = int(resp.headers.get("content-length", 0))
                        downloaded = 0
                        with tmp.open("wb") as f:
                            for chunk in resp.iter_bytes(chunk_size=131072):
                                f.write(chunk)
                                downloaded += len(chunk)
                                if on_progress is not None:
                                    on_progress("silero_vad", downloaded, total)
                shutil.move(str(tmp), str(target))
                logger.info("Downloaded {} ({:.1f} KB)", target.name, target.stat().st_size / 1e3)
                return target
            except Exception as exc:
                last_exc = exc
                logger.warning("Failed to download from {}: {}", url, exc)
                tmp.unlink(missing_ok=True)
        raise RuntimeError(f"All download mirrors failed for silero_vad: {last_exc}") from last_exc
