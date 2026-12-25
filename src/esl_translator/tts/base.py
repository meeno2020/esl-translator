"""Abstract TTS engine protocol for pluggable cloud/local synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TTSAudio:
    samples: np.ndarray
    sample_rate: int
    latency_ms: float = 0.0


class TTSEngine(Protocol):
    @property
    def name(self) -> str:
        ...

    def synthesize(self, text: str, voice: str | None = None) -> TTSAudio:
        ...
