"""Abstract audio capture interfaces for cross-platform support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    sample_rate: int
    channels: int
    is_loopback: bool = False
    is_default: bool = False


AudioChunkCallback = Callable[[np.ndarray], None]


class AudioCaptureBackend(Protocol):
    """Cross-platform audio capture backend protocol."""

    def list_devices(self) -> list[AudioDeviceInfo]:
        """List available capture devices."""
        ...

    def start(self, on_chunk: AudioChunkCallback) -> None:
        """Start capturing audio and emit 16kHz mono float32 chunks via on_chunk."""
        ...

    def stop(self) -> None:
        """Stop capturing and release hardware resources."""
        ...

    @property
    def is_running(self) -> bool:
        ...
