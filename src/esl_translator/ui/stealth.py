"""Windows native screen-share stealth mode (WDA_EXCLUDEFROMCAPTURE)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import sys

from loguru import logger
from PySide6.QtWidgets import QWidget

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011  # Windows 10 2004+ / Windows 11


def set_window_capture_excluded(widget: QWidget, excluded: bool) -> bool:
    """Hide a top-level window from screen capture / desktop sharing while keeping it visible locally."""
    if sys.platform != "win32":
        return False
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return False

    try:
        top = widget.window()
        if top is None or not top.isWindow():
            return False
        hwnd = int(top.winId())
        if hwnd == 0:
            return False
        user32 = ctypes.windll.user32
        func = user32.SetWindowDisplayAffinity
        func.argtypes = [wintypes.HWND, wintypes.DWORD]
        func.restype = wintypes.BOOL
        affinity = WDA_EXCLUDEFROMCAPTURE if excluded else WDA_NONE
        ok = bool(func(hwnd, affinity))
        if not ok:
            err = ctypes.GetLastError()
            logger.debug("SetWindowDisplayAffinity returned False for hwnd={} (err={})", hwnd, err)
        return ok
    except Exception as exc:
        logger.debug("SetWindowDisplayAffinity unavailable: {}", exc)
        return False
