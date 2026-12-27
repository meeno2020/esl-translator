"""Windows native screen-share stealth mode (WDA_EXCLUDEFROMCAPTURE)."""

from __future__ import annotations

import ctypes
import os
import sys

from loguru import logger
from PySide6.QtWidgets import QWidget

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011  # Windows 10 2004+ / Windows 11


def set_window_capture_excluded(widget: QWidget, excluded: bool) -> bool:
    """Hide a window from screen capture / Teams / Zoom / OBS desktop sharing while keeping it visible locally."""
    if sys.platform != "win32":
        return False
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return False

    try:
        hwnd = int(widget.winId())
        if hwnd == 0:
            return False
        affinity = WDA_EXCLUDEFROMCAPTURE if excluded else WDA_NONE
        ok = bool(ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, affinity))
        if not ok:
            logger.debug("SetWindowDisplayAffinity returned False for hwnd={}", hwnd)
        return ok
    except Exception as exc:
        logger.debug("SetWindowDisplayAffinity unavailable: {}", exc)
        return False
