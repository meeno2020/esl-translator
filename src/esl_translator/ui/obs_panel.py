"""Streamer OBS Director Panel: Browser Source server, profanity filter, panic clear, highlights."""

from __future__ import annotations

import time
import webbrowser
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from esl_translator.config.settings import AppSettings, save_settings
from esl_translator.obs import OBSSubtitleServer, ProfanityFilter


class OBSDirectorPanel(QWidget):
    """Dockable or standalone streamer control deck for OBS clean transparent subtitles."""

    def __init__(
        self,
        obs_server: OBSSubtitleServer,
        profanity_filter: ProfanityFilter,
        get_settings: Callable[[], AppSettings],
        get_latest_subtitle: Callable[[], tuple[str, str]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._obs = obs_server
        self._filter = profanity_filter
        self._get_settings = get_settings
        self._get_latest_subtitle = get_latest_subtitle
        self._highlights: list[str] = []

        self.setWindowTitle("ESL Translator — 主播 OBS 导播台")
        self.resize(380, 620)
        self._build_ui()

    def _build_ui(self) -> None:
        s = self._get_settings().obs
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Group 1: OBS Browser Source Server
        srv_box = QGroupBox("OBS 纯净透明字幕源（浏览器源）")
        srv_layout = QVBoxLayout(srv_box)
        srv_layout.setSpacing(8)

        port_row = QHBoxLayout()
        port_row.addWidget(QLabel("端口:"))
        self._port_spin = QSpinBox()
        self._port_spin.setRange(1024, 65535)
        self._port_spin.setValue(s.port)
        port_row.addWidget(self._port_spin)

        self._toggle_srv_btn = QPushButton("▶ 启动 OBS 字幕服务")
        self._toggle_srv_btn.setProperty("variant", "primary")
        self._toggle_srv_btn.clicked.connect(self._toggle_server)
        port_row.addWidget(self._toggle_srv_btn, stretch=1)
        srv_layout.addLayout(port_row)

        self._url_label = QLabel(f"未启动（默认地址：http://127.0.0.1:{s.port}/obs）")
        self._url_label.setWordWrap(True)
        self._url_label.setStyleSheet("font-size: 12px;")
        srv_layout.addWidget(self._url_label)

        url_btns = QHBoxLayout()
        copy_url_btn = QPushButton("📋 复制 OBS 地址")
        copy_url_btn.clicked.connect(self._copy_obs_url)
        url_btns.addWidget(copy_url_btn)

        preview_btn = QPushButton("🌐 浏览器预览")
        preview_btn.clicked.connect(self._open_browser_preview)
        url_btns.addWidget(preview_btn)
        srv_layout.addLayout(url_btns)

        # Panic clear & pause
        panic_row = QHBoxLayout()
        clear_btn = QPushButton("⛔ 一键清屏")
        clear_btn.setStyleSheet(
            "QPushButton { background: #DC2626; color: white; border: none; "
            "border-radius: 7px; padding: 6px 10px; font-weight: bold; }"
            "QPushButton:hover { background: #B91C1C; }"
        )
        clear_btn.clicked.connect(self._panic_clear)
        panic_row.addWidget(clear_btn)

        self._pause_btn = QPushButton("⏸️ 暂停推送 OBS")
        self._pause_btn.setCheckable(True)
        self._pause_btn.toggled.connect(self._toggle_pause)
        panic_row.addWidget(self._pause_btn)
        srv_layout.addLayout(panic_row)

        # Live audience style controls
        style_form = QFormLayout()
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("双语字幕（原文 + 译文）", "bilingual")
        self._mode_combo.addItem("仅译文（出海英文字幕 / 海外转播中文）", "target_only")
        self._mode_combo.addItem("仅原文（纯母语字幕）", "source_only")
        m_idx = self._mode_combo.findData(s.display_mode)
        if m_idx >= 0:
            self._mode_combo.setCurrentIndex(m_idx)
        self._mode_combo.currentIndexChanged.connect(self._on_style_changed)
        style_form.addRow("观众端版式:", self._mode_combo)

        self._font_spin = QSpinBox()
        self._font_spin.setRange(18, 72)
        self._font_spin.setSuffix(" px")
        self._font_spin.setValue(s.font_size)
        self._font_spin.valueChanged.connect(self._on_style_changed)
        style_form.addRow("观众端字号:", self._font_spin)
        srv_layout.addLayout(style_form)

        root.addWidget(srv_box)

        # Group 2: Profanity / Sensitive Word Filter
        safe_box = QGroupBox("🛡️ 违禁词 / 敏感词实时打码")
        safe_layout = QVBoxLayout(safe_box)
        self._filter_chk = QCheckBox("开启敏感词自动替换为 ***（保护直播间安全）")
        self._filter_chk.setChecked(s.profanity_filter)
        self._filter_chk.toggled.connect(self._on_filter_changed)
        safe_layout.addWidget(self._filter_chk)

        self._banned_edit = QPlainTextEdit(s.banned_words)
        self._banned_edit.setPlaceholderText("输入需要打码的敏感词，逗号或换行分隔...")
        self._banned_edit.setMaximumHeight(64)
        self._banned_edit.textChanged.connect(self._on_filter_changed)
        safe_layout.addWidget(self._banned_edit)
        root.addWidget(safe_box)

        # Group 3: Live Highlights Marker (for post-stream video clipping)
        hl_box = QGroupBox("⭐ 直播高光切片打点")
        hl_layout = QVBoxLayout(hl_box)

        hl_btns = QHBoxLayout()
        mark_btn = QPushButton("⭐ 标记此刻为高光")
        mark_btn.setProperty("variant", "chip")
        mark_btn.clicked.connect(self._mark_highlight)
        hl_btns.addWidget(mark_btn, stretch=1)

        export_hl_btn = QPushButton("导出打点")
        export_hl_btn.clicked.connect(self._export_highlights)
        hl_btns.addWidget(export_hl_btn)
        hl_layout.addLayout(hl_btns)

        self._hl_list = QListWidget()
        self._hl_list.setMaximumHeight(110)
        hl_layout.addWidget(self._hl_list)
        root.addWidget(hl_box, stretch=1)

    def _toggle_server(self) -> None:
        if self._obs.is_running:
            self._obs.stop()
            self._toggle_srv_btn.setText("▶ 启动 OBS 字幕服务")
            self._toggle_srv_btn.setProperty("variant", "primary")
            self._port_spin.setEnabled(True)
            self._url_label.setText("OBS 字幕服务已停止")
        else:
            port = int(self._port_spin.value())
            try:
                url = self._obs.start(port=port)
                self._obs.update_style(
                    display_mode=str(self._mode_combo.currentData() or "bilingual"),
                    font_size=int(self._font_spin.value()),
                )
                self._toggle_srv_btn.setText("■ 停止 OBS 服务")
                self._toggle_srv_btn.setProperty("variant", "success")
                self._port_spin.setEnabled(False)
                self._url_label.setText(f"● 运行中：{url}（OBS 添加「浏览器」源填入此地址即可）")
                self._persist_obs_settings()
            except Exception as exc:
                QMessageBox.warning(self, "启动失败", f"无法绑定端口 {port}: {exc}")
        self._toggle_srv_btn.style().unpolish(self._toggle_srv_btn)
        self._toggle_srv_btn.style().polish(self._toggle_srv_btn)

    def _copy_obs_url(self) -> None:
        url = self._obs.url if self._obs.is_running else f"http://127.0.0.1:{self._port_spin.value()}/obs"
        QApplication.clipboard().setText(url)
        self._url_label.setText(f"✓ 已复制 OBS 浏览器源地址：{url}")

    def _open_browser_preview(self) -> None:
        if not self._obs.is_running:
            self._toggle_server()
        if self._obs.is_running:
            webbrowser.open(self._obs.url)

    def _panic_clear(self) -> None:
        self._obs.clear_screen()
        self._url_label.setText("⛔ 已立即清空 OBS 观众端字幕画面")

    def _toggle_pause(self, paused: bool) -> None:
        self._obs.set_paused(paused)
        self._pause_btn.setText("▶ 恢复推送 OBS" if paused else "⏸️ 暂停推送 OBS")
        self._url_label.setText("⏸️ 已暂停向 OBS 推送字幕并清屏" if paused else f"● 已恢复推送：{self._obs.url}")

    def _on_style_changed(self) -> None:
        mode = str(self._mode_combo.currentData() or "bilingual")
        size = int(self._font_spin.value())
        self._obs.update_style(display_mode=mode, font_size=size)
        self._persist_obs_settings()

    def _on_filter_changed(self) -> None:
        self._filter.set_enabled(self._filter_chk.isChecked())
        self._filter.update_words(self._banned_edit.toPlainText())
        self._persist_obs_settings()

    def _persist_obs_settings(self) -> None:
        settings = self._get_settings()
        settings.obs.port = int(self._port_spin.value())
        settings.obs.display_mode = str(self._mode_combo.currentData() or "bilingual")
        settings.obs.font_size = int(self._font_spin.value())
        settings.obs.profanity_filter = self._filter_chk.isChecked()
        settings.obs.banned_words = self._banned_edit.toPlainText().strip()
        try:
            save_settings(settings)
        except Exception:
            pass

    def _mark_highlight(self) -> None:
        clock = time.strftime("%H:%M:%S")
        src, dst = self._get_latest_subtitle()
        snippet = dst or src or "（手动打点）"
        entry = f"[{clock}] {snippet[:70]}"
        self._highlights.append(entry)
        self._hl_list.addItem(entry)
        self._hl_list.scrollToBottom()

    def _export_highlights(self) -> None:
        if not self._highlights:
            QMessageBox.information(self, "导出高光打点", "暂无高光打点记录。")
            return
        export_dir = self._get_settings().resolve_data_dir() / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        default_name = time.strftime("stream_highlights_%Y%m%d_%H%M%S.txt")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出高光打点清单",
            str(export_dir / default_name),
            "文本文件 (*.txt)",
        )
        if not file_path:
            return
        Path(file_path).write_text("\n".join(self._highlights) + "\n", encoding="utf-8")
        self._url_label.setText(f"✓ 已导出 {len(self._highlights)} 条高光打点 -> {Path(file_path).name}")
