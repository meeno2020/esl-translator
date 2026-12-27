"""Real-time LLM analysis & suggestion panel with interactive English reply cards (Copy & Speak)."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Callable

from loguru import logger
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from esl_translator.analysis.assistant import (
    QUICK_PROMPTS,
    MeetingAssistant,
    format_transcript_context,
)
from esl_translator.config.settings import AppSettings
from esl_translator.storage import TranscriptRepository
from esl_translator.ui.stealth import set_window_capture_excluded

_QUOTED_EN_RE = re.compile(r'["“]([A-Za-z][A-Za-z0-9\s,\.\'\-\?\!;:]{14,240})["”]')


def extract_english_suggestions(markdown_text: str, max_cards: int = 3) -> list[str]:
    """Extract up to max_cards clean English reply sentences from LLM Markdown output."""
    if not markdown_text:
        return []
    candidates: list[str] = []
    seen: set[str] = set()

    for m in _QUOTED_EN_RE.finditer(markdown_text):
        sent = m.group(1).strip()
        key = sent.lower()
        if sent and key not in seen:
            seen.add(key)
            candidates.append(sent)
            if len(candidates) >= max_cards:
                return candidates

    # Fallback: standalone English lines (e.g., bullet items without quotes)
    for raw_line in markdown_text.splitlines():
        line = re.sub(r"^[\s\-\*\d\.\)>`]+", "", raw_line).strip()
        line = line.strip("*_`\"'“” ")
        if len(line) < 18 or len(line) > 220:
            continue
        ascii_letters = sum(1 for ch in line if ch.isascii() and ch.isalpha())
        cjk = sum(1 for ch in line if "\u4e00" <= ch <= "\u9fff")
        if ascii_letters >= 14 and cjk == 0:
            key = line.lower()
            if key not in seen:
                seen.add(key)
                candidates.append(line)
                if len(candidates) >= max_cards:
                    break
    return candidates


class AnalysisPanelWindow(QWidget):
    """Dockable or standalone side panel for real-time Q&A, live tracking, and clickable reply cards."""

    utterance_added = Signal(int)
    _token_signal = Signal(str)
    _done_signal = Signal()
    _error_signal = Signal(str)
    _speak_status_signal = Signal(str)

    AUTO_ANALYSIS_EVERY_N = 5
    AUTO_ANALYSIS_PROMPT = (
        "请基于最新逐字稿，用极简结构实时输出：\n"
        "1. **刚刚在讨论什么**（2-3 条简短要点）\n"
        "2. **风险/注意点或关键结论**（1-2 条）\n"
        "3. **推荐英文回应**（给 1-2 句最自然得体的英文发言建议，英文句请用双引号括起，并附中文释义）"
    )

    def __init__(
        self,
        repo: TranscriptRepository,
        get_settings: Callable[[], AppSettings],
        get_active_session_id: Callable[[], int | None],
        get_agenda_context: Callable[[], str] | None = None,
        on_speak_text: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._repo = repo
        self._get_settings = get_settings
        self._get_active_session_id = get_active_session_id
        self._get_agenda_context = get_agenda_context
        self._on_speak_text = on_speak_text

        self._assistant: MeetingAssistant | None = None
        self._assistant_signature: tuple[str, str, str, bool] | None = None
        self._cancel_event = threading.Event()
        self._busy = False
        self._auto_live = False
        self._pinned_session_id: int | None = None
        self._pending_new_utterances = 0
        self._markdown_blocks: list[str] = []
        self._current_answer_parts: list[str] = []

        self.setWindowTitle("ESL Translator — AI 实时分析与提词助手")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.resize(500, 660)

        self.utterance_added.connect(self._on_utterance_added)
        self._token_signal.connect(self._on_token)
        self._done_signal.connect(self._on_done)
        self._error_signal.connect(self._on_error)
        self._speak_status_signal.connect(lambda msg: self._ctx_label.setText(msg))

        self._build_ui()
        self.refresh_context_badge()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # Header status & utility actions
        header = QHBoxLayout()
        self._ctx_label = QLabel("上下文: 尚未加载逐字稿")
        self._ctx_label.setStyleSheet("font-size: 12px;")
        header.addWidget(self._ctx_label, stretch=1)

        self._unpin_btn = QPushButton("切回实时")
        self._unpin_btn.setVisible(False)
        self._unpin_btn.clicked.connect(lambda: self.pin_session(None))
        header.addWidget(self._unpin_btn)

        self._auto_btn = QPushButton("实时追踪: 关")
        self._auto_btn.setToolTip(f"开启后每新增 {self.AUTO_ANALYSIS_EVERY_N} 句逐字稿自动刷新实时要点与英文建议")
        self._auto_btn.clicked.connect(self._toggle_auto_live)
        header.addWidget(self._auto_btn)

        clear_btn = QPushButton("清空")
        clear_btn.setFixedWidth(52)
        clear_btn.clicked.connect(self._clear_chat)
        header.addWidget(clear_btn)

        save_md_btn = QPushButton("导出 MD")
        save_md_btn.setFixedWidth(72)
        save_md_btn.clicked.connect(self._export_markdown)
        header.addWidget(save_md_btn)

        root.addLayout(header)

        # Quick prompt buttons (2 rows of 2)
        row1 = QHBoxLayout()
        row2 = QHBoxLayout()
        for idx, (label, prompt) in enumerate(QUICK_PROMPTS):
            btn = QPushButton(label)
            btn.setProperty("variant", "chip")
            btn.clicked.connect(lambda _checked=False, p=prompt, t=label: self.ask_question(p, display_label=t))
            (row1 if idx < 2 else row2).addWidget(btn)
        root.addLayout(row1)
        root.addLayout(row2)

        # Streaming Markdown conversation viewer
        self._viewer = QTextBrowser()
        self._viewer.setOpenExternalLinks(True)
        self._viewer.setPlaceholderText(
            "点击上方快捷按钮，或在下方输入任何问题。\n"
            "当 AI 生成英文回复建议时，下方会自动出现可一键「复制」或「播报进会议」的卡片！"
        )
        root.addWidget(self._viewer, stretch=1)

        # Interactive clickable English reply cards container
        self._cards_frame = QFrame()
        self._cards_layout = QVBoxLayout(self._cards_frame)
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        self._cards_layout.setSpacing(6)
        self._cards_frame.setVisible(False)
        root.addWidget(self._cards_frame)

        # Bottom input bar
        input_row = QHBoxLayout()
        self._input_edit = QLineEdit()
        self._input_edit.setPlaceholderText("对当前会议/视频内容提问（按回车发送）...")
        self._input_edit.returnPressed.connect(self._on_send_clicked)
        input_row.addWidget(self._input_edit, stretch=1)

        self._send_btn = QPushButton("发送")
        self._send_btn.setProperty("variant", "primary")
        self._send_btn.setFixedWidth(72)
        self._send_btn.clicked.connect(self._on_send_clicked)
        input_row.addWidget(self._send_btn)

        root.addLayout(input_row)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        settings = self._get_settings()
        set_window_capture_excluded(self, settings.overlay.stealth_mode)

    def _clear_reply_cards(self) -> None:
        while self._cards_layout.count():
            item = self._cards_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._cards_frame.setVisible(False)

    def _rebuild_reply_cards(self, answer_markdown: str) -> None:
        self._clear_reply_cards()
        suggestions = extract_english_suggestions(answer_markdown, max_cards=3)
        if not suggestions:
            return

        title = QLabel("⚡ 可直接使用的英文回复卡（点击复制或直接播报进会议）：")
        title.setStyleSheet("font-size: 12px; font-weight: bold;")
        self._cards_layout.addWidget(title)

        for sent in suggestions:
            card = QFrame()
            card.setFrameShape(QFrame.Shape.StyledPanel)
            row = QHBoxLayout(card)
            row.setContentsMargins(8, 6, 8, 6)
            row.setSpacing(6)

            lbl = QLabel(sent)
            lbl.setWordWrap(True)
            row.addWidget(lbl, stretch=1)

            copy_btn = QPushButton("📋 复制")
            copy_btn.setFixedWidth(64)
            copy_btn.clicked.connect(lambda _c=False, s=sent: self._copy_reply(s))
            row.addWidget(copy_btn)

            if self._on_speak_text is not None:
                speak_btn = QPushButton("🔊 播报")
                speak_btn.setProperty("variant", "primary")
                speak_btn.setFixedWidth(68)
                speak_btn.setToolTip("直接用英文 TTS 播报至虚拟麦克风 (VB-Cable)")
                speak_btn.clicked.connect(lambda _c=False, s=sent: self._speak_reply(s))
                row.addWidget(speak_btn)

            self._cards_layout.addWidget(card)

        self._cards_frame.setVisible(True)

    def _copy_reply(self, text: str) -> None:
        QApplication.clipboard().setText(text)
        self._ctx_label.setText(f"✓ 已复制英文回复: {text[:36]}...")

    def _speak_reply(self, text: str) -> None:
        if self._on_speak_text is None:
            return
        self._ctx_label.setText(f"🔊 正在播报至虚拟麦克风: {text[:36]}...")

        def _worker() -> None:
            try:
                assert self._on_speak_text is not None
                self._on_speak_text(text)
                self._speak_status_signal.emit(f"✓ 已播报英文回复: {text[:36]}...")
            except Exception as exc:
                self._speak_status_signal.emit(f"播报失败: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    def pin_session(self, session_id: int | None) -> None:
        """Pin analysis to a specific historical session, or None to follow the live session."""
        self._pinned_session_id = session_id
        self._unpin_btn.setVisible(session_id is not None)
        if session_id is not None and self._auto_live:
            self._toggle_auto_live()
        self._clear_chat()
        self.refresh_context_badge()

    def _resolve_target_session_id(self) -> int | None:
        if self._pinned_session_id is not None:
            return self._pinned_session_id
        sid = self._get_active_session_id()
        if isinstance(sid, int):
            return sid
        sessions = self._repo.list_sessions(limit=1)
        return sessions[0].id if sessions else None

    def _ensure_assistant(self) -> MeetingAssistant:
        settings = self._get_settings()
        if settings.analysis.use_separate_provider:
            p_name = settings.analysis.provider
            provider_cfg = settings.translation.providers.get(p_name) or settings.translation.get_active_provider()
        else:
            provider_cfg = settings.translation.get_active_provider()

        sig = (
            provider_cfg.base_url,
            provider_cfg.api_key,
            provider_cfg.model,
            settings.analysis.no_think,
        )
        if self._assistant is None or self._assistant_signature != sig:
            if self._assistant is not None:
                self._assistant.close()
            self._assistant = MeetingAssistant(
                provider=provider_cfg,
                temperature=settings.analysis.temperature,
                timeout_seconds=settings.analysis.timeout_seconds,
                no_think=settings.analysis.no_think,
            )
            self._assistant_signature = sig
        return self._assistant

    def refresh_context_badge(self) -> str:
        settings = self._get_settings()
        sid = self._resolve_target_session_id()
        if sid is None:
            self._ctx_label.setText("上下文: 暂无逐字稿（先开始监听后即可分析）")
            return ""
        utterances = self._repo.get_utterances(sid)
        max_n = settings.analysis.context_utterances
        used = min(len(utterances), max_n)
        model_name = (
            settings.translation.providers.get(settings.analysis.provider).model
            if settings.analysis.use_separate_provider
            and settings.analysis.provider in settings.translation.providers
            else settings.translation.get_active_provider().model
        )
        prefix = f"历史会话 #{sid}" if self._pinned_session_id is not None else f"实时会话 #{sid}"
        self._ctx_label.setText(f"{prefix} | 最近 {used}/{len(utterances)} 条逐字稿 | 模型: {model_name}")
        return format_transcript_context(utterances, max_items=max_n)

    def _toggle_auto_live(self) -> None:
        self._auto_live = not self._auto_live
        self._pending_new_utterances = 0
        if self._auto_live:
            self._auto_btn.setText("实时追踪: 开")
            self._auto_btn.setProperty("variant", "success")
            self._auto_btn.style().unpolish(self._auto_btn)
            self._auto_btn.style().polish(self._auto_btn)
            if not self._busy:
                self.ask_question(
                    self.AUTO_ANALYSIS_PROMPT,
                    display_label=f"⚡ 实时追踪更新 ({time.strftime('%H:%M:%S')})",
                    replace_live=True,
                )
        else:
            self._auto_btn.setText("实时追踪: 关")
            self._auto_btn.setProperty("variant", "")
            self._auto_btn.style().unpolish(self._auto_btn)
            self._auto_btn.style().polish(self._auto_btn)

    def _on_utterance_added(self, _session_id: int) -> None:
        if not self.isVisible():
            return
        self.refresh_context_badge()
        if self._auto_live:
            self._pending_new_utterances += 1
            if self._pending_new_utterances >= self.AUTO_ANALYSIS_EVERY_N and not self._busy:
                self._pending_new_utterances = 0
                self.ask_question(
                    self.AUTO_ANALYSIS_PROMPT,
                    display_label=f"⚡ 实时追踪更新 ({time.strftime('%H:%M:%S')})",
                    replace_live=True,
                )

    def _on_send_clicked(self) -> None:
        if self._busy:
            self._cancel_event.set()
            return
        text = self._input_edit.text().strip()
        if not text:
            return
        self._input_edit.clear()
        self.ask_question(text)

    def ask_question(
        self,
        prompt: str,
        display_label: str | None = None,
        replace_live: bool = False,
    ) -> None:
        if self._busy:
            return
        context_text = self.refresh_context_badge()
        agenda_text = self._get_agenda_context() if self._get_agenda_context is not None else ""
        assistant = self._ensure_assistant()

        if replace_live:
            self._markdown_blocks = []

        title = display_label or prompt
        self._markdown_blocks.append(f"### 🧑‍💻 {title}\n")
        self._current_answer_parts = []
        self._render_markdown()

        self._busy = True
        self._cancel_event.clear()
        self._send_btn.setText("停止")

        def _worker() -> None:
            try:
                for token in assistant.ask_stream(prompt, context_text, agenda_context=agenda_text):
                    if self._cancel_event.is_set():
                        break
                    self._token_signal.emit(token)
                self._done_signal.emit()
            except Exception as exc:
                logger.warning("AI analysis failed: {}", exc)
                self._error_signal.emit(str(exc))

        threading.Thread(target=_worker, name="esl-ai-analysis", daemon=True).start()

    def _on_token(self, token: str) -> None:
        self._current_answer_parts.append(token)
        self._render_markdown()

    def _on_done(self) -> None:
        answer = "".join(self._current_answer_parts).strip()
        if answer:
            self._markdown_blocks.append(answer + "\n\n---")
            self._rebuild_reply_cards(answer)
        self._current_answer_parts = []
        self._busy = False
        self._send_btn.setText("发送")
        self._render_markdown()

    def _on_error(self, message: str) -> None:
        self._markdown_blocks.append(f"> ⚠️ **分析失败**：{message}\n\n---")
        self._current_answer_parts = []
        self._busy = False
        self._send_btn.setText("发送")
        self._render_markdown()

    def _render_markdown(self) -> None:
        parts = list(self._markdown_blocks)
        if self._current_answer_parts:
            parts.append("".join(self._current_answer_parts))
        full_md = "\n\n".join(parts)
        self._viewer.setMarkdown(full_md)
        bar = self._viewer.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _clear_chat(self) -> None:
        if self._busy:
            self._cancel_event.set()
        self._markdown_blocks.clear()
        self._current_answer_parts.clear()
        self._clear_reply_cards()
        if self._assistant is not None:
            self._assistant.reset_chat()
        self._viewer.clear()
        self.refresh_context_badge()

    def _export_markdown(self) -> None:
        if not self._markdown_blocks:
            QMessageBox.information(self, "导出分析纪要", "当前对话为空，暂无可导出的内容。")
            return
        settings = self._get_settings()
        export_dir = settings.resolve_data_dir() / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        default_name = time.strftime("meeting_notes_%Y%m%d_%H%M%S.md")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 Markdown 纪要",
            str(export_dir / default_name),
            "Markdown 文档 (*.md)",
        )
        if not file_path:
            return
        Path(file_path).write_text("\n\n".join(self._markdown_blocks) + "\n", encoding="utf-8")
        self._ctx_label.setText(f"已导出纪要 -> {Path(file_path).name}")

    def cleanup(self) -> None:
        self._cancel_event.set()
        if self._assistant is not None:
            self._assistant.close()
            self._assistant = None
