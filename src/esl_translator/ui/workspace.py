"""Dockable & detachable Copilot Workspace (QMainWindow + QDockWidget).

Users can either:
- Use all panels docked together in one unified workspace, toggling which panels are visible; OR
- Drag any dock panel out into an independent floating window; OR
- Open individual panels directly from the overlay / system tray.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDockWidget, QMainWindow, QToolBar, QWidget

from esl_translator.ui.stealth import set_window_capture_excluded


class CopilotWorkspaceWindow(QMainWindow):
    """Customizable dockable workspace hosting History/Transcript and AI Copilot panels."""

    def __init__(
        self,
        history_widget: QWidget,
        analysis_widget: QWidget,
        agenda_widget: QWidget | None = None,
        on_toggle_theme: Callable[[], None] | None = None,
        on_toggle_stealth: Callable[[bool], None] | None = None,
        on_open_settings: Callable[[], None] | None = None,
        stealth_mode: bool = False,
    ) -> None:
        super().__init__()
        self._on_toggle_theme = on_toggle_theme
        self._on_toggle_stealth = on_toggle_stealth
        self._on_open_settings = on_open_settings
        self._stealth = stealth_mode

        self.setWindowTitle("ESL Translator — 一体化副驾工作台（可自由拖拽拆分各面板）")
        self.resize(1280, 720)
        self.setDockNestingEnabled(True)
        # Hide empty central widget so docks fill 100% of the workspace cleanly
        central = QWidget()
        central.setMaximumWidth(0)
        self.setCentralWidget(central)

        features = (
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        # Dock 1: PPT / Speech / Live Script Agenda (optional left panel)
        self.agenda_dock: QDockWidget | None = None
        if agenda_widget is not None:
            self.agenda_dock = QDockWidget("📑 本场 PPT / 议程大纲（可拖出独立）", self)
            self.agenda_dock.setObjectName("dock_agenda")
            self.agenda_dock.setFeatures(features)
            agenda_widget.setWindowFlag(Qt.WindowType.Widget, True)
            self.agenda_dock.setWidget(agenda_widget)
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.agenda_dock)
            self.agenda_dock.topLevelChanged.connect(lambda _f: self._apply_stealth_all())

        # Dock 2: History & Live Transcript
        self.history_dock = QDockWidget("📜 历史与实时逐字稿（可拖出独立）", self)
        self.history_dock.setObjectName("dock_history")
        self.history_dock.setFeatures(features)
        history_widget.setWindowFlag(Qt.WindowType.Widget, True)
        self.history_dock.setWidget(history_widget)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.history_dock)

        # Dock 3: AI Real-time Analysis & Teleprompter
        self.analysis_dock = QDockWidget("🤖 AI 实时分析与提词（可拖出独立）", self)
        self.analysis_dock.setObjectName("dock_analysis")
        self.analysis_dock.setFeatures(features)
        analysis_widget.setWindowFlag(Qt.WindowType.Widget, True)
        self.analysis_dock.setWidget(analysis_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.analysis_dock)

        if self.agenda_dock is not None:
            self.splitDockWidget(self.agenda_dock, self.history_dock, Qt.Orientation.Horizontal)

        # Apply stealth whenever a dock floats out into its own top-level window
        self.history_dock.topLevelChanged.connect(lambda _f: self._apply_stealth_all())
        self.analysis_dock.topLevelChanged.connect(lambda _f: self._apply_stealth_all())

        self._build_toolbar()
        self._restore_layout()

    def _build_toolbar(self) -> None:
        tb = QToolBar("工作台控制栏", self)
        tb.setObjectName("workspace_toolbar")
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        # Toggle individual dock visibility (users choose which panels appear!)
        if self.agenda_dock is not None:
            agenda_act = self.agenda_dock.toggleViewAction()
            agenda_act.setText("☑ PPT/脚本大纲")
            tb.addAction(agenda_act)

        hist_act = self.history_dock.toggleViewAction()
        hist_act.setText("☑ 历史与逐字稿")
        tb.addAction(hist_act)

        ai_act = self.analysis_dock.toggleViewAction()
        ai_act.setText("☑ AI 分析与提词")
        tb.addAction(ai_act)

        tb.addSeparator()

        self._stealth_act = QAction("🛡️ 共享隐身: 关", self)
        self._stealth_act.setCheckable(True)
        self._stealth_act.setChecked(self._stealth)
        self._stealth_act.setToolTip("开启后，共享整个屏幕或录屏时本工作台及所有拆分面板均自动隐身")
        self._stealth_act.triggered.connect(self._on_stealth_clicked)
        tb.addAction(self._stealth_act)
        self._sync_stealth_label()

        theme_act = QAction("🌓 切换深/浅主题", self)
        theme_act.triggered.connect(lambda: self._on_toggle_theme() if self._on_toggle_theme else None)
        tb.addAction(theme_act)

        settings_act = QAction("⚙️ 设置", self)
        settings_act.triggered.connect(lambda: self._on_open_settings() if self._on_open_settings else None)
        tb.addAction(settings_act)

    def _on_stealth_clicked(self, checked: bool) -> None:
        self.set_stealth_mode(checked)
        if self._on_toggle_stealth is not None:
            self._on_toggle_stealth(checked)

    def _sync_stealth_label(self) -> None:
        self._stealth_act.setChecked(self._stealth)
        self._stealth_act.setText("🛡️ 共享隐身: 开" if self._stealth else "🛡️ 共享隐身: 关")

    def set_stealth_mode(self, enabled: bool) -> None:
        self._stealth = enabled
        self._sync_stealth_label()
        self._apply_stealth_all()

    def _apply_stealth_all(self) -> None:
        set_window_capture_excluded(self, self._stealth)
        if self.agenda_dock is not None and self.agenda_dock.isFloating():
            set_window_capture_excluded(self.agenda_dock, self._stealth)
        if self.history_dock.isFloating():
            set_window_capture_excluded(self.history_dock, self._stealth)
        if self.analysis_dock.isFloating():
            set_window_capture_excluded(self.analysis_dock, self._stealth)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._apply_stealth_all()

    def _restore_layout(self) -> None:
        qs = QSettings("ESLTranslator", "Workspace")
        if geom := qs.value("geometry"):
            self.restoreGeometry(geom)
        if state := qs.value("state"):
            self.restoreState(state)

    def save_layout(self) -> None:
        qs = QSettings("ESLTranslator", "Workspace")
        qs.setValue("geometry", self.saveGeometry())
        qs.setValue("state", self.saveState())

    def closeEvent(self, event) -> None:  # noqa: N802
        self.save_layout()
        # Hide workspace instead of destroying docked widgets
        event.ignore()
        self.hide()
