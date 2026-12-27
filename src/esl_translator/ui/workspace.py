"""Dockable & detachable Copilot Workspace (QMainWindow + QDockWidget).

Users can either:
- Use all panels docked together in one unified workspace, toggling which panels are visible; OR
- Drag any dock panel out into an independent floating window; OR
- Open individual panels directly from the overlay / system tray.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QDockWidget, QLabel, QMainWindow, QPushButton, QSizePolicy, QToolBar, QWidget

from esl_translator.ui.stealth import set_window_capture_excluded


class CopilotWorkspaceWindow(QMainWindow):
    """Customizable dockable workspace hosting History/Transcript and AI Copilot panels."""

    def __init__(
        self,
        history_widget: QWidget,
        analysis_widget: QWidget,
        agenda_widget: QWidget | None = None,
        obs_widget: QWidget | None = None,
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

        # Dock 4: Streamer OBS Director Panel (hidden by default; 1-click toggle for streamers)
        self.obs_dock: QDockWidget | None = None
        if obs_widget is not None:
            self.obs_dock = QDockWidget("📺 主播 OBS 导播台（可拖出独立）", self)
            self.obs_dock.setObjectName("dock_obs")
            self.obs_dock.setFeatures(features)
            obs_widget.setWindowFlag(Qt.WindowType.Widget, True)
            self.obs_dock.setWidget(obs_widget)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.obs_dock)
            self.obs_dock.hide()
            self.obs_dock.topLevelChanged.connect(lambda _f: self._apply_stealth_all())

        # Apply stealth whenever a dock floats out into its own top-level window
        self.history_dock.topLevelChanged.connect(lambda _f: self._apply_stealth_all())
        self.analysis_dock.topLevelChanged.connect(lambda _f: self._apply_stealth_all())

        self._build_toolbar()
        self._restore_layout()

    def _add_dock_pill(self, tb: QToolBar, dock: QDockWidget, label: str) -> QPushButton:
        btn = QPushButton(f"● {label}")
        btn.setCheckable(True)
        btn.setChecked(not dock.isHidden())
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setProperty("variant", "dock_toggle")

        def _sync_text(checked: bool) -> None:
            btn.setText(f"● {label}" if checked else f"○ {label}")

        btn.toggled.connect(lambda checked: (dock.setVisible(checked), _sync_text(checked)))
        dock.visibilityChanged.connect(
            lambda visible: (
                btn.blockSignals(True),
                btn.setChecked(visible),
                _sync_text(visible),
                btn.blockSignals(False),
            )
        )
        _sync_text(btn.isChecked())
        tb.addWidget(btn)
        return btn

    def _build_toolbar(self) -> None:
        tb = QToolBar("工作台控制栏", self)
        tb.setObjectName("workspace_toolbar")
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        section_lbl = QLabel("面板显示：")
        section_lbl.setStyleSheet("font-size: 12px; padding-right: 4px;")
        tb.addWidget(section_lbl)

        if self.agenda_dock is not None:
            self._add_dock_pill(tb, self.agenda_dock, "PPT / 脚本大纲")
        self._add_dock_pill(tb, self.history_dock, "历史与逐字稿")
        self._add_dock_pill(tb, self.analysis_dock, "AI 分析与提词")
        if self.obs_dock is not None:
            self._add_dock_pill(tb, self.obs_dock, "主播 OBS")

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        spacer.setStyleSheet("background: transparent;")
        tb.addWidget(spacer)

        self._stealth_btn = QPushButton()
        self._stealth_btn.setCheckable(True)
        self._stealth_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stealth_btn.setProperty("variant", "toolbar_btn")
        self._stealth_btn.setToolTip("开启后，共享整个屏幕或录屏时本工作台及所有拆分面板均自动隐身")
        self._stealth_btn.toggled.connect(self._on_stealth_clicked)
        tb.addWidget(self._stealth_btn)
        self._sync_stealth_label()

        theme_btn = QPushButton("🌓 深/浅主题")
        theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        theme_btn.setProperty("variant", "toolbar_btn")
        theme_btn.clicked.connect(lambda: self._on_toggle_theme() if self._on_toggle_theme else None)
        tb.addWidget(theme_btn)

        settings_btn = QPushButton("⚙️ 设置")
        settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        settings_btn.setProperty("variant", "toolbar_btn")
        settings_btn.clicked.connect(lambda: self._on_open_settings() if self._on_open_settings else None)
        tb.addWidget(settings_btn)

    def _on_stealth_clicked(self, checked: bool) -> None:
        if checked == self._stealth:
            return
        self.set_stealth_mode(checked)
        if self._on_toggle_stealth is not None:
            self._on_toggle_stealth(checked)

    def _sync_stealth_label(self) -> None:
        self._stealth_btn.blockSignals(True)
        self._stealth_btn.setChecked(self._stealth)
        self._stealth_btn.setText("🛡️ 共享隐身: 开" if self._stealth else "🛡️ 共享隐身: 关")
        self._stealth_btn.blockSignals(False)

    def set_stealth_mode(self, enabled: bool) -> None:
        self._stealth = enabled
        self._sync_stealth_label()
        self._apply_stealth_all()

    def _apply_stealth_all(self) -> None:
        set_window_capture_excluded(self, self._stealth)
        if self.agenda_dock is not None and self.agenda_dock.isFloating():
            set_window_capture_excluded(self.agenda_dock, self._stealth)
        if self.obs_dock is not None and self.obs_dock.isFloating():
            set_window_capture_excluded(self.obs_dock, self._stealth)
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
