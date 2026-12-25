"""Real-time LLM analysis & suggestion side panel with streaming Markdown output."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from loguru import logger
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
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


class AnalysisPanelWindow(QWidget):
    """Non-modal side panel for real-time Q&A, live auto-summary, and meeting minutes."""

    utterance_added = Signal(int)
    _token_signal = Signal(str)
    _done_signal = Signal()
    _error_signal = Signal(str)

    AUTO_ANALYSIS_EVERY_N = 5
    AUTO_ANALYSIS_PROMPT = (
        "请基于最新逐字稿，用极简结构实时输出：\n"
        "1. **刚刚在讨论什么**（2-3 条简短要点）\n"
        "2. **风险/注意点或关键结论**（1-2 条）\n"
        "3. **推荐英文回应**（给 1 句最自然得体的英文发言建议 + 中文释义）"
    )

    def __init__(
        self,
        repo: TranscriptRepository,
        get_settings: Callable[[], AppSettings],
        get_active_session_id: Callable[[], int | None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._repo = repo
        self._get_settings = get_settings
        self._get_active_session_id = get_active_session_id

        self._assistant: MeetingAssistant | None = None
        self._assistant_signature: tuple[str, str, str, bool] | None = None
        self._cancel_event = threading.Event()
        self._busy = False
        self._auto_live = False
        self._pinned_session_id: int | None = None
        self._pending_new_utterances = 0
        self._markdown_blocks: list[str] = []
        self._current_answer_parts: list[str] = []

        self.setWindowTitle("ESL Translator — AI 实时分析助手")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.resize(480, 620)

        self.utterance_added.connect(self._on_utterance_added)
        self._token_signal.connect(self._on_token)
        self._done_signal.connect(self._on_done)
        self._error_signal.connect(self._on_error)

        self._build_ui()
        self.refresh_context_badge()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # Header status & utility actions
        header = QHBoxLayout()
        self._ctx_label = QLabel("上下文: 尚未加载逐字稿")
        self._ctx_label.setStyleSheet("color: #475569; font-size: 12px;")
        header.addWidget(self._ctx_label, stretch=1)

        self._unpin_btn = QPushButton("切回实时")
        self._unpin_btn.setVisible(False)
        self._unpin_btn.clicked.connect(lambda: self.pin_session(None))
        header.addWidget(self._unpin_btn)

        self._auto_btn = QPushButton("实时追踪: 关")
        self._auto_btn.setToolTip(f"开启后每新增 {self.AUTO_ANALYSIS_EVERY_N} 句逐字稿自动刷新一次实时要点与英文建议")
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
            btn.setStyleSheet(
                "QPushButton { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; "
                "border-radius: 6px; padding: 5px 8px; font-size: 12px; }"
                "QPushButton:hover { background: #DBEAFE; }"
            )
            btn.clicked.connect(lambda _checked=False, p=prompt, t=label: self.ask_question(p, display_label=t))
            (row1 if idx < 2 else row2).addWidget(btn)
        root.addLayout(row1)
        root.addLayout(row2)

        # Streaming Markdown conversation viewer
        self._viewer = QTextBrowser()
        self._viewer.setOpenExternalLinks(True)
        self._viewer.setPlaceholderText(
            "点击上方快捷按钮，或在下方输入任何问题（例如：'对方刚才说的 SLA 是什么意思？给我一个礼貌的英文追问'）。"
        )
        root.addWidget(self._viewer, stretch=1)

        # Bottom input bar
        input_row = QHBoxLayout()
        self._input_edit = QLineEdit()
        self._input_edit.setPlaceholderText("对当前会议/视频内容提问（按回车发送）...")
        self._input_edit.returnPressed.connect(self._on_send_clicked)
        input_row.addWidget(self._input_edit, stretch=1)

        self._send_btn = QPushButton("发送")
        self._send_btn.setFixedWidth(72)
        self._send_btn.setStyleSheet(
            "QPushButton { background: #2563EB; color: white; border: none; "
            "border-radius: 6px; padding: 6px 12px; font-weight: bold; }"
            "QPushButton:hover { background: #1D4ED8; }"
        )
        self._send_btn.clicked.connect(self._on_send_clicked)
        input_row.addWidget(self._send_btn)

        root.addLayout(input_row)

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
            self._auto_btn.setStyleSheet(
                "QPushButton { background: #16A34A; color: white; border: none; "
                "border-radius: 6px; padding: 4px 8px; font-size: 12px; }"
            )
            if not self._busy:
                self.ask_question(
                    self.AUTO_ANALYSIS_PROMPT,
                    display_label=f"⚡ 实时追踪更新 ({time.strftime('%H:%M:%S')})",
                    replace_live=True,
                )
        else:
            self._auto_btn.setText("实时追踪: 关")
            self._auto_btn.setStyleSheet("")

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
        assistant = self._ensure_assistant()

        if replace_live:
            # Keep auto-live view crisp by showing latest live digest cleanly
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
                for token in assistant.ask_stream(prompt, context_text):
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
