"""Abstract streaming translator protocol."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol


class TranslatorBackend(Protocol):
    def translate_stream(
        self,
        text: str,
        source_lang: str = "auto",
        target_lang: str = "中文",
        context: list[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        ...

    def health_check(self) -> tuple[bool, str]:
        ...
