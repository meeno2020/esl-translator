"""Model manager for downloading and verifying local VAD and ASR models."""

from __future__ import annotations

import shutil
import tarfile
from pathlib import Path
from typing import Callable

import httpx
from loguru import logger

ProgressCallback = Callable[[str, int, int], None]

SILERO_VAD_URLS = [
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-models/resolve/main/silero_vad.onnx",
]

SENSEVOICE_URLS = [
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
]


class ModelManager:
    """Handles locating and downloading required local ONNX models."""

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
        self._download_with_fallback(SILERO_VAD_URLS, target, "silero_vad", on_progress)
        return target

    def ensure_sensevoice(
        self,
        model_dir_name: str = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        on_progress: ProgressCallback | None = None,
    ) -> Path:
        model_dir = self.models_dir / model_dir_name
        if self._is_sensevoice_ready(model_dir):
            return model_dir

        archive_path = self.models_dir / f"{model_dir_name}.tar.bz2"
        logger.info("Downloading SenseVoice model archive to {}", archive_path)
        self._download_with_fallback(SENSEVOICE_URLS, archive_path, "sensevoice", on_progress)

        logger.info("Extracting {} ...", archive_path.name)
        with tarfile.open(archive_path, "r:bz2") as tar:
            tar.extractall(path=self.models_dir)
        archive_path.unlink(missing_ok=True)

        if not self._is_sensevoice_ready(model_dir):
            raise RuntimeError(f"SenseVoice model files missing after extraction in {model_dir}")
        return model_dir

    @staticmethod
    def _is_sensevoice_ready(model_dir: Path) -> bool:
        if not model_dir.is_dir():
            return False
        has_tokens = (model_dir / "tokens.txt").exists()
        has_model = (model_dir / "model.int8.onnx").exists() or (model_dir / "model.onnx").exists()
        return has_tokens and has_model

    def _download_with_fallback(
        self,
        urls: list[str],
        dest: Path,
        label: str,
        on_progress: ProgressCallback | None,
    ) -> None:
        tmp = dest.with_suffix(dest.suffix + ".part")
        last_exc: Exception | None = None
        for url in urls:
            try:
                logger.info("Fetching {} from {}", label, url)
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
                                    on_progress(label, downloaded, total)
                shutil.move(str(tmp), str(dest))
                logger.info("Downloaded {} ({:.1f} MB)", dest.name, dest.stat().st_size / 1e6)
                return
            except Exception as exc:
                last_exc = exc
                logger.warning("Failed to download from {}: {}", url, exc)
                tmp.unlink(missing_ok=True)
        raise RuntimeError(f"All download mirrors failed for {label}: {last_exc}") from last_exc
