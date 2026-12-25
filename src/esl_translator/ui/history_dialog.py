"""History viewer and SQLite FTS5 full-text search dialog."""

from __future__ import annotations

import html
import threading
import time
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from esl_translator.storage import TranscriptRepository, export_session


class HistoryDialog(QDialog):
    """Browse past sessions, run live full-text search, AI rename, and export transcripts."""

    utterance_added = Signal(int)
    _ai_rename_done = Signal(int, str, str)

    def __init__(
        self,
        repo: TranscriptRepository,
        default_export_dir: Path,
        on_send_to_ai: Callable[[int], None] | None = None,
        on_ai_rename: Callable[[int], str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._repo = repo
        self._export_dir = default_export_dir
        self._on_send_to_ai = on_send_to_ai
        self._on_ai_rename = on_ai_rename
        self._selected_session_id: int | None = None
        self._last_rendered_utterance_id: int = 0
        self._auto_scroll = True

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(250)
        self._search_timer.timeout.connect(self._run_search)

        self.setWindowTitle("ESL Translator — 历史记录与全文检索（实时同步）")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.resize(920, 560)
        self._build_ui()
        self._load_sessions()
        self.utterance_added.connect(self._on_utterance_added)
        self._ai_rename_done.connect(self._on_ai_rename_finished)

    def refresh(self) -> None:
        """Reload latest sessions from SQLite when re-opening the window."""
        self._load_sessions()

    def _on_utterance_added(self, session_id: int) -> None:
        """Live-update session list count and transcript view as new utterances arrive."""
        if not self.isVisible():
            return
        # Update matching session item text in left list (or reload if it's a brand new session)
        found = False
        session = self._repo.get_session(session_id)
        if session is not None:
            for row in range(self._session_list.count()):
                item = self._session_list.item(row)
                if item is not None and int(item.data(Qt.ItemDataRole.UserRole)) == session_id:
                    item.setText(
                        f"{session.title}\n{session.utterance_count} 条 | {session.asr_engine or 'ASR'} | {session.provider or '-'}"
                    )
                    found = True
                    break
        if not found:
            self._load_sessions(preserve_selection=True)
            return

        if self._search_edit.text().strip():
            self._run_search()
        elif self._selected_session_id == session_id:
            self._append_new_utterances(session_id)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Top search & action bar
        top = QHBoxLayout()
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("输入中英文关键词即时检索历史原文或译文...")
        self._search_edit.returnPressed.connect(self._run_search)
        self._search_edit.textChanged.connect(lambda _txt: self._search_timer.start())
        top.addWidget(self._search_edit, stretch=1)

        search_btn = QPushButton("搜索")
        search_btn.clicked.connect(self._run_search)
        top.addWidget(search_btn)

        clear_btn = QPushButton("重置")
        clear_btn.clicked.connect(self._clear_search)
        top.addWidget(clear_btn)

        self._auto_scroll_btn = QPushButton("自动滚屏: 开")
        self._auto_scroll_btn.setStyleSheet(
            "QPushButton { background: #16A34A; color: white; border: none; "
            "border-radius: 4px; padding: 4px 8px; }"
        )
        self._auto_scroll_btn.clicked.connect(self._toggle_auto_scroll)
        top.addWidget(self._auto_scroll_btn)

        rename_btn = QPushButton("重命名")
        rename_btn.setToolTip("也可双击左侧会话直接改名")
        rename_btn.clicked.connect(self._rename_selected)
        top.addWidget(rename_btn)

        self._ai_rename_btn = QPushButton("AI 命名")
        self._ai_rename_btn.setToolTip("根据逐字稿内容由大模型自动生成简短标题")
        self._ai_rename_btn.clicked.connect(self._trigger_ai_rename)
        top.addWidget(self._ai_rename_btn)

        ai_send_btn = QPushButton("发给 AI 分析")
        ai_send_btn.setStyleSheet(
            "QPushButton { background: #2563EB; color: white; border: none; "
            "border-radius: 4px; padding: 4px 8px; }"
        )
        ai_send_btn.clicked.connect(self._send_selected_to_ai)
        top.addWidget(ai_send_btn)

        export_btn = QPushButton("导出")
        export_btn.clicked.connect(self._export_selected)
        top.addWidget(export_btn)

        del_btn = QPushButton("删除会话")
        del_btn.clicked.connect(self._delete_selected)
        top.addWidget(del_btn)

        root.addLayout(top)

        # Split pane: left = session list, right = transcript / search results
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self._session_list = QListWidget()
        self._session_list.setMinimumWidth(250)
        self._session_list.currentItemChanged.connect(self._on_session_selected)
        self._session_list.itemDoubleClicked.connect(lambda _item: self._rename_selected())
        splitter.addWidget(self._session_list)

        self._viewer = QTextBrowser()
        self._viewer.setOpenExternalLinks(False)
        self._viewer.verticalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)
        splitter.addWidget(self._viewer)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, stretch=1)

        self._status_label = QLabel("就绪")
        root.addWidget(self._status_label)

    def _load_sessions(self, preserve_selection: bool = False) -> None:
        prev_sid = self._selected_session_id if preserve_selection else None
        self._session_list.blockSignals(True)
        self._session_list.clear()
        sessions = self._repo.list_sessions(limit=100)
        select_row = 0
        for idx, s in enumerate(sessions):
            label = f"{s.title}\n{s.utterance_count} 条 | {s.asr_engine or 'ASR'} | {s.provider or '-'}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, s.id)
            self._session_list.addItem(item)
            if prev_sid is not None and s.id == prev_sid:
                select_row = idx
        self._session_list.blockSignals(False)

        self._status_label.setText(f"共 {len(sessions)} 条历史会话（实时同步中）")
        if sessions:
            self._session_list.setCurrentRow(select_row)
            self._on_session_selected(self._session_list.currentItem(), None)
        else:
            self._selected_session_id = None
            self._viewer.setHtml("<p style='color:gray;'>暂无历史记录。</p>")

    def _on_scroll_range_changed(self, _min_val: int, max_val: int) -> None:
        if self._auto_scroll and not self._search_edit.text().strip():
            self._viewer.verticalScrollBar().setValue(max_val)

    def _scroll_viewer_to_bottom(self) -> None:
        self._viewer.moveCursor(QTextCursor.MoveOperation.End)
        self._viewer.ensureCursorVisible()
        bar = self._viewer.verticalScrollBar()
        bar.setValue(bar.maximum())

    @staticmethod
    def _format_utterance_html(u) -> str:
        clock = time.strftime("%H:%M:%S", time.localtime(u.timestamp))
        src = html.escape(u.source_text)
        dst = html.escape(u.translated_text) if u.translated_text else ""
        block = f"<p><span style='color:#64748B;'>[{clock}]</span> <b>{src}</b>"
        if dst and dst != src:
            block += f"<br/><span style='color:#2563EB;'>{dst}</span>"
        block += "</p>"
        return block

    def _append_new_utterances(self, session_id: int) -> None:
        """Incrementally append newly persisted utterances without rebuilding the whole document."""
        utterances = self._repo.get_utterances(session_id)
        new_items = [u for u in utterances if u.id > self._last_rendered_utterance_id]
        if not new_items:
            return

        bar = self._viewer.verticalScrollBar()
        old_val = bar.value()

        cursor = self._viewer.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        for u in new_items:
            cursor.insertHtml(self._format_utterance_html(u))
            self._last_rendered_utterance_id = u.id

        if self._auto_scroll:
            self._scroll_viewer_to_bottom()
        else:
            bar.setValue(old_val)

    def _toggle_auto_scroll(self) -> None:
        self._auto_scroll = not self._auto_scroll
        if self._auto_scroll:
            self._auto_scroll_btn.setText("自动滚屏: 开")
            self._auto_scroll_btn.setStyleSheet(
                "QPushButton { background: #16A34A; color: white; border: none; "
                "border-radius: 4px; padding: 4px 8px; }"
            )
            self._scroll_viewer_to_bottom()
        else:
            self._auto_scroll_btn.setText("自动滚屏: 关")
            self._auto_scroll_btn.setStyleSheet("")

    def _rename_selected(self) -> None:
        if self._selected_session_id is None:
            return
        session = self._repo.get_session(self._selected_session_id)
        if session is None:
            return
        new_title, ok = QInputDialog.getText(
            self,
            "重命名会话",
            "请输入新的会话名称：",
            text=session.title,
        )
        if ok and new_title.strip():
            self._repo.rename_session(session.id, new_title.strip())
            self._load_sessions(preserve_selection=True)
            self._status_label.setText(f"已重命名为「{new_title.strip()}」")

    def _trigger_ai_rename(self) -> None:
        if self._selected_session_id is None or self._on_ai_rename is None:
            return
        sid = self._selected_session_id
        self._ai_rename_btn.setEnabled(False)
        self._status_label.setText("正在使用 AI 生成会话标题...")

        def _worker() -> None:
            try:
                title = self._on_ai_rename(sid)
                self._ai_rename_done.emit(sid, title, "")
            except Exception as exc:
                self._ai_rename_done.emit(sid, "", str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_ai_rename_finished(self, sid: int, title: str, error: str) -> None:
        self._ai_rename_btn.setEnabled(True)
        if error:
            self._status_label.setText(f"AI 命名失败: {error}")
            return
        if title:
            self._repo.rename_session(sid, title)
            self._load_sessions(preserve_selection=True)
            self._status_label.setText(f"AI 已命名 -> 「{title}」")
        else:
            self._status_label.setText("未能生成标题（会话内容可能为空）")

    def _send_selected_to_ai(self) -> None:
        if self._selected_session_id is None:
            return
        if self._on_send_to_ai is not None:
            self._on_send_to_ai(self._selected_session_id)

    def _on_session_selected(self, current: QListWidgetItem | None, _prev) -> None:
        if current is None:
            self._selected_session_id = None
            return
        sid = int(current.data(Qt.ItemDataRole.UserRole))
        self._selected_session_id = sid
        self._render_session(sid, scroll_to_bottom=self._auto_scroll)

    def _render_session(self, session_id: int, scroll_to_bottom: bool = False) -> None:
        session = self._repo.get_session(session_id)
        if session is None:
            return
        utterances = self._repo.get_utterances(session_id)
        blocks = [
            f"<h3>{html.escape(session.title)}</h3>"
            f"<p style='color:#64748B;font-size:12px;'>"
            f"ASR: {html.escape(session.asr_engine)} | 翻译: {html.escape(session.provider)} | 共 {len(utterances)} 条</p><hr/>"
        ]
        self._last_rendered_utterance_id = 0
        for u in utterances:
            blocks.append(self._format_utterance_html(u))
            self._last_rendered_utterance_id = u.id
        self._viewer.setHtml("\n".join(blocks))
        if scroll_to_bottom:
            self._scroll_viewer_to_bottom()
            QTimer.singleShot(0, self._scroll_viewer_to_bottom)

    def _run_search(self) -> None:
        query = self._search_edit.text().strip()
        if not query:
            if self._selected_session_id is not None:
                self._render_session(self._selected_session_id)
            return

        try:
            hits = self._repo.search_utterances(query, limit=100)
        except Exception as exc:
            self._status_label.setText(f"搜索语法错误: {exc}")
            return

        self._status_label.setText(f"关键词「{query}」命中 {len(hits)} 条记录")
        if not hits:
            self._viewer.setHtml(f"<p style='color:gray;'>未找到包含「{html.escape(query)}」的记录。</p>")
            return

        blocks = [f"<h3>搜索结果：{html.escape(query)}（共 {len(hits)} 条）</h3><hr/>"]
        for u in hits:
            clock = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(u.timestamp))
            src = html.escape(u.source_text)
            dst = html.escape(u.translated_text) if u.translated_text else ""
            block = f"<p><span style='color:#64748B;'>[{clock} | 会话 #{u.session_id}]</span> <b>{src}</b>"
            if dst and dst != src:
                block += f"<br/><span style='color:#2563EB;'>{dst}</span>"
            block += "</p>"
            blocks.append(block)
        self._viewer.setHtml("\n".join(blocks))

    def _clear_search(self) -> None:
        self._search_edit.clear()
        if self._selected_session_id is not None:
            self._render_session(self._selected_session_id)
        self._status_label.setText("已恢复会话视图")

    def _export_selected(self) -> None:
        if self._selected_session_id is None:
            QMessageBox.information(self, "导出", "请先选择一个历史会话。")
            return
        session = self._repo.get_session(self._selected_session_id)
        if session is None:
            return
        utterances = self._repo.get_utterances(session.id)
        if not utterances:
            QMessageBox.information(self, "导出", "该会话没有逐字稿内容。")
            return

        self._export_dir.mkdir(parents=True, exist_ok=True)
        default_name = time.strftime("transcript_%Y%m%d_%H%M%S.srt", time.localtime(session.started_at))
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出逐字稿",
            str(self._export_dir / default_name),
            "SRT 双语字幕 (*.srt);;纯文本逐字稿 (*.txt);;WebVTT 字幕 (*.vtt);;JSON 数据 (*.json)",
        )
        if not file_path:
            return
        saved = export_session(session, utterances, Path(file_path))
        self._status_label.setText(f"已导出 -> {saved.name}")

    def _delete_selected(self) -> None:
        if self._selected_session_id is None:
            return
        reply = QMessageBox.question(
            self,
            "确认删除",
            "确定要永久删除该历史会话及其全部逐字稿吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._repo.delete_session(self._selected_session_id)
            self._load_sessions()
