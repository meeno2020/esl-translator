"""PySide6 frameless translucent floating bilingual subtitle overlay with hover auto-hide & stealth."""

from __future__ import annotations

from collections import OrderedDict
import re
from typing import Callable

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizeGrip,
    QVBoxLayout,
    QWidget,
)

from esl_translator.config.settings import OverlaySection
from esl_translator.core.pipeline import SubtitleEvent
from esl_translator.ui.stealth import set_window_capture_excluded


class SubtitleOverlayWindow(QWidget):
    """Floating translucent bilingual subtitle bar with hover auto-hide toolbar and stealth mode."""

    subtitle_received = Signal(object)
    status_received = Signal(str)

    def __init__(
        self,
        config: OverlaySection,
        provider_label: str = "",
        translation_enabled: bool = True,
        on_toggle_listen: Callable[[bool], None] | None = None,
        on_toggle_translate: Callable[[bool], None] | None = None,
        on_open_workspace: Callable[[], None] | None = None,
        on_open_settings: Callable[[], None] | None = None,
        on_open_history: Callable[[], None] | None = None,
        on_open_analysis: Callable[[], None] | None = None,
        on_export: Callable[[], None] | None = None,
        on_lock_changed: Callable[[bool], None] | None = None,
        on_stealth_changed: Callable[[bool], None] | None = None,
    ) -> None:
        super().__init__()
        self._cfg = config
        self._on_toggle_listen = on_toggle_listen
        self._on_toggle_translate = on_toggle_translate
        self._on_open_workspace = on_open_workspace
        self._on_open_settings = on_open_settings
        self._on_open_history = on_open_history
        self._on_open_analysis = on_open_analysis
        self._on_export = on_export
        self._on_lock_changed = on_lock_changed
        self._on_stealth_changed = on_stealth_changed
        self._drag_pos: QPoint | None = None
        self._listening = False
        self._locked = False
        self._stealth = config.stealth_mode
        self._translation_enabled = translation_enabled
        self._show_source = config.show_source
        self._items: OrderedDict[int, SubtitleEvent] = OrderedDict()

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(650)
        self._hide_timer.timeout.connect(self._auto_hide_chrome)

        self._setup_window()
        self._build_ui(provider_label)

        self.subtitle_received.connect(self._handle_subtitle)
        self.status_received.connect(self._handle_status)

    def _setup_window(self) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if self._cfg.always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.resize(self._cfg.width, self._cfg.height)
        self.setMinimumSize(460, 110)

    def _build_ui(self, provider_label: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 16, 8)
        root.setSpacing(6)

        # Collapsible top toolbar (auto-hides on mouse leave when listening)
        self._toolbar_widget = QWidget()
        self._toolbar_widget.setStyleSheet("background: transparent;")
        bar = QHBoxLayout(self._toolbar_widget)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)

        self._dot_label = QLabel("●")
        self._dot_label.setStyleSheet("color: #64748B; font-size: 11px; background: transparent;")
        bar.addWidget(self._dot_label)

        self._status_label = QLabel(f"ESL Translator  |  {provider_label or '就绪'}")
        self._status_label.setStyleSheet("color: #A6B4C8; font-size: 12px; background: transparent;")
        bar.addWidget(self._status_label)
        bar.addStretch(1)

        if self._on_open_workspace is not None:
            ws_btn = self._make_button("工作台")
            ws_btn.setToolTip("打开一体化可拆分工作台（历史 + AI 提词助手）")
            ws_btn.clicked.connect(lambda: self._on_open_workspace() if self._on_open_workspace else None)
            bar.addWidget(ws_btn)

        self._src_btn = self._make_button("原文: 开" if self._show_source else "原文: 关")
        self._src_btn.clicked.connect(self._toggle_source)
        bar.addWidget(self._src_btn)

        self._tr_btn = self._make_button("翻译: 开" if self._translation_enabled else "翻译: 关")
        self._tr_btn.clicked.connect(self._toggle_translate)
        bar.addWidget(self._tr_btn)

        ai_btn = self._make_button("AI助手")
        ai_btn.clicked.connect(lambda: self._on_open_analysis() if self._on_open_analysis else None)
        bar.addWidget(ai_btn)

        history_btn = self._make_button("历史")
        history_btn.clicked.connect(lambda: self._on_open_history() if self._on_open_history else None)
        bar.addWidget(history_btn)

        self._stealth_btn = self._make_button("🛡️ 隐身" if not self._stealth else "🛡️ 已隐身")
        self._stealth_btn.setToolTip("开启后，共享屏幕/录屏时本窗口将自动隐身，仅自己肉眼可见")
        self._stealth_btn.clicked.connect(lambda: self.set_stealth_mode(not self._stealth))
        bar.addWidget(self._stealth_btn)

        settings_btn = self._make_button("设置")
        settings_btn.clicked.connect(lambda: self._on_open_settings() if self._on_open_settings else None)
        bar.addWidget(settings_btn)

        self._lock_btn = self._make_button("锁定")
        self._lock_btn.setToolTip("开启鼠标穿透，可在右下角托盘菜单解锁")
        self._lock_btn.clicked.connect(lambda: self.set_locked(not self._locked))
        bar.addWidget(self._lock_btn)

        self._listen_btn = self._make_button("开始监听", accent=True)
        self._listen_btn.clicked.connect(self._on_listen_clicked)
        bar.addWidget(self._listen_btn)

        close_btn = self._make_button("✕")
        close_btn.setFixedWidth(26)
        close_btn.clicked.connect(self.close)
        bar.addWidget(close_btn)

        root.addWidget(self._toolbar_widget)

        # Bilingual subtitle area
        self._source_label = QLabel("等待音频输入...（播放英文视频或会议语音即可实时翻译）")
        self._source_label.setWordWrap(True)
        self._source_label.setFont(QFont(self._cfg.font_family, self._cfg.source_font_size))
        self._source_label.setStyleSheet("color: #CBD5E1; background: transparent;")
        self._source_label.setVisible(self._show_source)
        root.addWidget(self._source_label)

        self._target_label = QLabel("")
        self._target_label.setWordWrap(True)
        target_font = QFont(self._cfg.font_family, self._cfg.target_font_size)
        target_font.setBold(True)
        self._target_label.setFont(target_font)
        self._target_label.setStyleSheet("color: #F8FAFC; background: transparent;")
        root.addWidget(self._target_label, stretch=1)

        # Bottom-right resize grip
        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.addStretch(1)
        self._grip = QSizeGrip(self)
        self._grip.setStyleSheet("background: transparent;")
        bottom.addWidget(self._grip)
        root.addLayout(bottom)

    @staticmethod
    def _make_button(text: str, accent: bool = False) -> QPushButton:
        btn = QPushButton(text)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        if accent:
            btn.setStyleSheet(
                "QPushButton { background: #2563EB; color: white; border: none; "
                "border-radius: 6px; padding: 3px 10px; font-size: 12px; font-weight: bold; }"
                "QPushButton:hover { background: #1D4ED8; }"
            )
        else:
            btn.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.10); color: #E2E8F0; border: none; "
                "border-radius: 6px; padding: 3px 7px; font-size: 12px; }"
                "QPushButton:hover { background: rgba(255,255,255,0.22); }"
            )
        return btn

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._stealth:
            set_window_capture_excluded(self, True)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hide_timer.stop()
        self._toolbar_widget.setVisible(True)
        self._grip.setVisible(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._cfg.auto_hide_toolbar and self._listening:
            self._hide_timer.start()
        super().leaveEvent(event)

    def _auto_hide_chrome(self) -> None:
        if self._cfg.auto_hide_toolbar and self._listening and not self.underMouse():
            self._toolbar_widget.setVisible(False)
            self._grip.setVisible(False)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(self.rect().adjusted(1, 1, -1, -1), 14, 14)
        alpha = int(max(0.2, min(1.0, self._cfg.opacity)) * 255)
        painter.fillPath(path, QColor(15, 23, 42, alpha))
        border_color = QColor(16, 185, 129, 110) if self._stealth else QColor(148, 163, 184, 70)
        painter.setPen(border_color)
        painter.drawPath(path)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag_pos = None
        event.accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        event.accept()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def _toggle_source(self) -> None:
        self._show_source = not self._show_source
        self._source_label.setVisible(self._show_source)
        self._src_btn.setText("原文: 开" if self._show_source else "原文: 关")

    def _toggle_translate(self) -> None:
        self._translation_enabled = not self._translation_enabled
        self._tr_btn.setText("翻译: 开" if self._translation_enabled else "翻译: 关")
        if self._on_toggle_translate is not None:
            self._on_toggle_translate(self._translation_enabled)

    def _on_listen_clicked(self) -> None:
        next_state = not self._listening
        self.set_listening_state(next_state)
        if self._on_toggle_listen is not None:
            self._on_toggle_listen(next_state)

    def set_listening_state(self, listening: bool) -> None:
        self._listening = listening
        self._listen_btn.setText("停止监听" if listening else "开始监听")
        self._dot_label.setStyleSheet(
            f"color: {'#10B981' if listening else '#64748B'}; font-size: 11px; background: transparent;"
        )
        if not listening:
            self._hide_timer.stop()
            self._toolbar_widget.setVisible(True)
            self._grip.setVisible(True)

    def toggle_listening(self) -> None:
        self._on_listen_clicked()

    @property
    def is_locked(self) -> bool:
        return self._locked

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, locked)
        if was_visible:
            self.show()
        self._lock_btn.setText("已锁" if locked else "锁定")
        if locked:
            self._status_label.setText("悬浮窗已锁定穿透（右键系统托盘图标可解锁）")
        if self._on_lock_changed is not None:
            self._on_lock_changed(locked)

    @property
    def is_stealth(self) -> bool:
        return self._stealth

    def set_stealth_mode(self, enabled: bool) -> None:
        self._stealth = enabled
        set_window_capture_excluded(self, enabled)
        self._stealth_btn.setText("🛡️ 已隐身" if enabled else "🛡️ 隐身")
        if enabled:
            self._stealth_btn.setStyleSheet(
                "QPushButton { background: rgba(16,185,129,0.28); color: #6EE7B7; border: 1px solid #10B981; "
                "border-radius: 6px; padding: 3px 7px; font-size: 12px; }"
            )
            self._status_label.setText("已开启共享屏幕隐身（录屏/共享桌面时自动隐藏）")
        else:
            self._stealth_btn.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.10); color: #E2E8F0; border: none; "
                "border-radius: 6px; padding: 3px 7px; font-size: 12px; }"
                "QPushButton:hover { background: rgba(255,255,255,0.22); }"
            )
        self.update()
        if self._on_stealth_changed is not None:
            self._on_stealth_changed(enabled)

    def apply_overlay_config(self, cfg: OverlaySection) -> None:
        self._cfg = cfg
        self._source_label.setFont(QFont(cfg.font_family, cfg.source_font_size))
        target_font = QFont(cfg.font_family, cfg.target_font_size)
        target_font.setBold(True)
        self._target_label.setFont(target_font)
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, cfg.always_on_top)
        if was_visible:
            self.show()
        if not cfg.auto_hide_toolbar:
            self._hide_timer.stop()
            self._toolbar_widget.setVisible(True)
            self._grip.setVisible(True)
        self.set_stealth_mode(cfg.stealth_mode)
        self.update()

    def set_translation_enabled_ui(self, enabled: bool) -> None:
        self._translation_enabled = enabled
        self._tr_btn.setText("翻译: 开" if enabled else "翻译: 关")

    @staticmethod
    def _format_display_text(text: str) -> str:
        """Insert clean line breaks on sentence boundaries for long multi-clause utterances."""
        cleaned = text.strip()
        if len(cleaned) <= 28:
            return cleaned
        return re.sub(r"([。！？!?])\s*(?=[^\s])", r"\1\n", cleaned)

    def _handle_status(self, message: str) -> None:
        self._status_label.setText(message)

    def _handle_subtitle(self, event: SubtitleEvent) -> None:
        prev = self._items.get(event.utterance_id)
        if prev is not None and not event.translated_text and not event.error and prev.translated_text:
            event = SubtitleEvent(
                utterance_id=event.utterance_id,
                source_text=event.source_text,
                translated_text=prev.translated_text,
                language=event.language,
                is_partial=event.is_partial,
                is_final=event.is_final,
                skipped_translation=event.skipped_translation,
                asr_ms=event.asr_ms,
                ttft_ms=prev.ttft_ms,
                total_ms=event.total_ms,
                timestamp=event.timestamp,
                error=event.error,
            )
        self._items[event.utterance_id] = event
        while len(self._items) > max(1, self._cfg.max_items):
            self._items.popitem(last=False)

        items = list(self._items.values())
        all_asr_only = all(
            (e.skipped_translation or not self._translation_enabled) and not e.translated_text
            for e in items
        )

        if all_asr_only:
            self._source_label.setVisible(False)
            lines = [self._format_display_text(e.source_text) for e in items if e.source_text]
            self._target_label.setText("\n".join(lines))
        else:
            self._source_label.setVisible(self._show_source)
            sources = [self._format_display_text(e.source_text) for e in items if e.source_text]
            targets: list[str] = []
            for e in items:
                if e.translated_text:
                    targets.append(self._format_display_text(e.translated_text))
                elif e.error:
                    targets.append(f"[{e.error}]")
                elif e.skipped_translation:
                    targets.append(self._format_display_text(e.source_text))
                elif not e.is_partial and not e.is_final:
                    targets.append("(翻译中...)")
            self._source_label.setText("\n".join(sources))
            self._target_label.setText("\n".join(targets) if targets else "(等待翻译...)")

        if event.is_partial:
            self._status_label.setText(f"实时听写中... | ASR {event.asr_ms:.0f}ms")
        elif event.is_final:
            if event.skipped_translation:
                self._status_label.setText(f"同语种免译 | ASR {event.asr_ms:.0f}ms")
            elif not self._translation_enabled:
                self._status_label.setText(f"纯听写模式 | ASR {event.asr_ms:.0f}ms")
            elif event.error:
                self._status_label.setText(f"ASR {event.asr_ms:.0f}ms | {event.error}")
            else:
                self._status_label.setText(
                    f"ASR {event.asr_ms:.0f}ms | TTFT {event.ttft_ms:.0f}ms | 总计 {event.total_ms:.0f}ms"
                )
