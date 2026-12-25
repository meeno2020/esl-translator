"""Abstract ASR engine protocol for pluggable hot-swapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ASRResult:
    text: str
    language: str = ""
    latency_ms: float = 0.0


class ASREngine(Protocol):
    """Pluggable ASR engine interface (SenseVoice, Whisper, etc.)."""

    @property
    def name(self) -> str:
        ...

    @property
    def is_loaded(self) -> bool:
        ...

    def load(self) -> None:
        ...

    def unload(self) -> None:
        ...

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        is_partial: bool = False,
    ) -> ASRResult:
        ...
