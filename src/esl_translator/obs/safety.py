"""Real-time profanity / sensitive keyword masker for safe live broadcasting."""

from __future__ import annotations

import re


class ProfanityFilter:
    """Masks user-configured banned words (Chinese & English) with '***' in real time."""

    def __init__(self, words_text: str = "", enabled: bool = True) -> None:
        self._enabled = enabled
        self._pattern: re.Pattern[str] | None = None
        self.update_words(words_text)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    def update_words(self, words_text: str) -> None:
        raw = re.split(r"[,，;\n\r]+", words_text or "")
        terms = [w.strip() for w in raw if w.strip()]
        if not terms:
            self._pattern = None
            return
        # Match longer terms first so compound phrases are masked cleanly
        terms.sort(key=len, reverse=True)
        escaped = [re.escape(t) for t in terms]
        self._pattern = re.compile("|".join(escaped), re.IGNORECASE)

    def sanitize(self, text: str) -> tuple[str, bool]:
        """Return (masked_text, was_masked)."""
        if not self._enabled or not text or self._pattern is None:
            return text, False
        masked, count = self._pattern.subn("***", text)
        return masked, count > 0
