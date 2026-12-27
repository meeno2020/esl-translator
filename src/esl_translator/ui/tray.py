"""System tray icon and quick-action menu for ESL Translator."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def _create_tray_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#2563EB"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(4, 4, 56, 56, 14, 14)
    painter.setPen(QColor("#FFFFFF"))
    font = QFont("Segoe UI", 22, QFont.Weight.Bold)
    painter.setFont(font)
    painter.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "译")
    painter.end()
    return QIcon(pix)


class AppSystemTray(QSystemTrayIcon):
    """System tray controller allowing unlock, settings, export, and quit."""

    def __init__(
        self,
        on_toggle_visible: Callable[[], None],
        on_toggle_lock: Callable[[], None],
        on_toggle_listen: Callable[[], None],
        on_open_workspace: Callable[[], None],
        on_open_settings: Callable[[], None],
        on_open_history: Callable[[], None],
        on_open_analysis: Callable[[], None],
        on_export: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        super().__init__(_create_tray_icon())
        self.setToolTip("ESL Translator — 实时双语翻译")

        menu = QMenu()

        self._visible_action = QAction("显示 / 隐藏悬浮窗", menu)
        self._visible_action.triggered.connect(on_toggle_visible)
        menu.addAction(self._visible_action)

        self._lock_action = QAction("锁定 / 解锁鼠标穿透", menu)
        self._lock_action.triggered.connect(on_toggle_lock)
        menu.addAction(self._lock_action)

        self._listen_action = QAction("开始 / 停止监听", menu)
        self._listen_action.triggered.connect(on_toggle_listen)
        menu.addAction(self._listen_action)

        menu.addSeparator()

        workspace_action = QAction("打开一体化副驾工作台...", menu)
        workspace_action.triggered.connect(on_open_workspace)
        menu.addAction(workspace_action)

        settings_action = QAction("设置...", menu)
        settings_action.triggered.connect(on_open_settings)
        menu.addAction(settings_action)

        analysis_action = QAction("AI 实时分析侧边栏...", menu)
        analysis_action.triggered.connect(on_open_analysis)
        menu.addAction(analysis_action)

        history_action = QAction("历史记录与搜索...", menu)
        history_action.triggered.connect(on_open_history)
        menu.addAction(history_action)

        export_action = QAction("导出当前逐字稿...", menu)
        export_action.triggered.connect(on_export)
        menu.addAction(export_action)

        menu.addSeparator()

        quit_action = QAction("退出", menu)
        quit_action.triggered.connect(on_quit)
        menu.addAction(quit_action)

        self.setContextMenu(menu)
        self.activated.connect(self._on_activated)
        self._on_toggle_visible = on_toggle_visible

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._on_toggle_visible()

    def update_lock_text(self, locked: bool) -> None:
        self._lock_action.setText("解锁悬浮窗（取消穿透）" if locked else "锁定悬浮窗（鼠标穿透）")

    def update_listen_text(self, listening: bool) -> None:
        self._listen_action.setText("停止监听" if listening else "开始监听")
