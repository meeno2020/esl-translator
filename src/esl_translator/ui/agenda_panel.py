"""Interactive Meeting Host / Presenter / Streamer Agenda & Teleprompter Panel."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from esl_translator.agenda import (
    AgendaDocument,
    format_agenda_context,
    parse_agenda_file,
    parse_agenda_text,
)


class _PasteScriptDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("粘贴演讲稿 / 直播大纲")
        self.resize(520, 380)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("支持 Markdown 标题（# / ##）或空行分段，每段自动识别为一个议题/卖点："))
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText(
            "## 1. 开场与背景\n说明今天会议目标...\n\n## 2. 核心架构优势\n延迟低于 500ms，支持本地与云端..."
        )
        layout.addWidget(self.editor, stretch=1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("导入大纲")
        btns.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)


class AgendaPanelWindow(QWidget):
    """Dockable panel to load PPTX/DOCX/MD/TXT scripts, track progress, and trigger AI teleprompter."""

    def __init__(
        self,
        on_trigger_ai: Callable[[str, str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_trigger_ai = on_trigger_ai
        self._doc: AgendaDocument | None = None

        self.setWindowTitle("ESL Translator — 本场 PPT / 演讲大纲与提词")
        self.resize(360, 560)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Top import actions
        top = QHBoxLayout()
        import_btn = QPushButton("📂 导入 PPT / 文档")
        import_btn.setProperty("variant", "primary")
        import_btn.setToolTip("支持 .pptx（含演讲备注）/ .docx / .md / .txt")
        import_btn.clicked.connect(self._import_file)
        top.addWidget(import_btn)

        paste_btn = QPushButton("📝 粘贴大纲")
        paste_btn.clicked.connect(self._paste_script)
        top.addWidget(paste_btn)

        clear_btn = QPushButton("清空")
        clear_btn.setFixedWidth(50)
        clear_btn.clicked.connect(self.clear_agenda)
        top.addWidget(clear_btn)
        root.addLayout(top)

        self._source_label = QLabel("尚未导入资料（导入后 AI 将自动结合本场 PPT/脚本实时提词）")
        self._source_label.setWordWrap(True)
        self._source_label.setStyleSheet("font-size: 12px;")
        root.addWidget(self._source_label)

        # Checklist of slides / sections
        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._on_row_changed)
        self._list.itemDoubleClicked.connect(self._toggle_item_done)
        root.addWidget(self._list, stretch=2)

        # Selected slide / section detail preview
        self._preview = QPlainTextEdit()
        self._preview.setReadOnly(True)
        self._preview.setPlaceholderText("单击上方议题可设为「当前正在讲」并查看要点；双击可标记为「已讲完 ✅」。")
        self._preview.setMaximumHeight(140)
        root.addWidget(self._preview, stretch=1)

        # Progress control row
        prog_row = QHBoxLayout()
        done_next_btn = QPushButton("✅ 本页讲完 → 下一页")
        done_next_btn.setProperty("variant", "success")
        done_next_btn.clicked.connect(self._mark_done_and_next)
        prog_row.addWidget(done_next_btn)
        root.addLayout(prog_row)

        # Host / Streamer Teleprompter AI triggers
        ai_row = QHBoxLayout()
        prompt_btn = QPushButton("🎯 当前页提词")
        prompt_btn.setProperty("variant", "chip")
        prompt_btn.clicked.connect(self._ask_teleprompter)
        ai_row.addWidget(prompt_btn)

        missing_btn = QPushButton("⚠️ 检查漏讲")
        missing_btn.setProperty("variant", "chip")
        missing_btn.clicked.connect(self._ask_missing_points)
        ai_row.addWidget(missing_btn)

        wrap_btn = QPushButton("🎤 控场总结")
        wrap_btn.setProperty("variant", "chip")
        wrap_btn.clicked.connect(self._ask_host_wrapup)
        ai_row.addWidget(wrap_btn)
        root.addLayout(ai_row)

    def load_document(self, doc: AgendaDocument) -> None:
        self._doc = doc
        self._render_list()
        if doc.items:
            self._list.setCurrentRow(0)
            self._source_label.setText(
                f"📄 已载入：{doc.source_name}（共 {len(doc.items)} 页/项 | 双击标记已讲完）"
            )
        else:
            self._source_label.setText(f"📄 {doc.source_name} 中未解析到文本内容")
            self._preview.clear()

    def get_agenda_context(self) -> str:
        return format_agenda_context(self._doc)

    def clear_agenda(self) -> None:
        self._doc = None
        self._list.clear()
        self._preview.clear()
        self._source_label.setText("已清空本场资料")

    def _import_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "导入本场 PPT / 演讲稿 / 直播脚本",
            "",
            "支持格式 (*.pptx *.docx *.md *.txt);;PowerPoint (*.pptx);;Word (*.docx);;Markdown/文本 (*.md *.txt)",
        )
        if not file_path:
            return
        try:
            doc = parse_agenda_file(file_path)
            self.load_document(doc)
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))

    def _paste_script(self) -> None:
        dlg = _PasteScriptDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            text = dlg.editor.toPlainText().strip()
            if text:
                self.load_document(parse_agenda_text(text, source_name="粘贴的大纲/脚本"))

    def _render_list(self, target_row: int | None = None) -> None:
        cur_row = target_row if target_row is not None else self._list.currentRow()
        self._list.blockSignals(True)
        self._list.clear()
        if self._doc is not None:
            icons = {"done": "✅", "active": "👉", "pending": "⬜"}
            for item in self._doc.items:
                icon = icons.get(item.status, "⬜")
                lw_item = QListWidgetItem(f"{icon} {item.title}")
                lw_item.setData(Qt.ItemDataRole.UserRole, item.index)
                self._list.addItem(lw_item)
        row = -1
        if self._doc and self._doc.items:
            row = max(0, min(cur_row, len(self._doc.items) - 1))
            self._list.setCurrentRow(row)
        self._list.blockSignals(False)
        if row >= 0:
            self._update_preview(row)

    def _on_row_changed(self, row: int) -> None:
        if self._doc is None or not (0 <= row < len(self._doc.items)):
            return
        for idx, item in enumerate(self._doc.items):
            if idx == row:
                if item.status != "done":
                    item.status = "active"
            elif item.status == "active":
                item.status = "pending"
        self._render_list(target_row=row)

    def _update_preview(self, row: int) -> None:
        if self._doc is None or not (0 <= row < len(self._doc.items)):
            self._preview.clear()
            return
        item = self._doc.items[row]
        body = item.content or "（该页无额外正文要点）"
        self._preview.setPlainText(f"【{item.title}】\n\n{body}")

    def _toggle_item_done(self, _lw_item: QListWidgetItem) -> None:
        row = self._list.currentRow()
        if self._doc is None or not (0 <= row < len(self._doc.items)):
            return
        item = self._doc.items[row]
        item.status = "active" if item.status == "done" else "done"
        self._render_list()

    def _mark_done_and_next(self) -> None:
        if self._doc is None or not self._doc.items:
            return
        row = max(0, self._list.currentRow())
        self._doc.items[row].status = "done"
        next_row = min(row + 1, len(self._doc.items) - 1)
        if next_row != row and self._doc.items[next_row].status == "pending":
            self._doc.items[next_row].status = "active"
        self._render_list()
        self._list.setCurrentRow(next_row)

    def _fire_ai(self, label: str, prompt: str) -> None:
        if self._on_trigger_ai is not None:
            self._on_trigger_ai(prompt, label)

    def _ask_teleprompter(self) -> None:
        active = self._doc.active_item if self._doc else None
        title = active.title if active else "当前议题"
        prompt = (
            f"我现在是会议主持人/主讲人，正在讲「{title}」。\n"
            "请结合我上传的 PPT/大纲资料和最新逐字稿，立刻给我一份极简提词器卡片：\n"
            "1. **接下来最该讲的 3 个核心要点/数据**（一针见血，方便扫一眼就说）\n"
            "2. **2 句自然地道的英文主讲/过渡话术**（用双引号括起，附简短中文释义）"
        )
        self._fire_ai(f"🎯 实时提词 ({title})", prompt)

    def _ask_missing_points(self) -> None:
        prompt = (
            "请对照我上传的「本场 PPT / 大纲资料」与目前的「最新逐字稿」，帮我快速核对：\n"
            "1. **已经讲到并覆盖的要点**\n"
            "2. **⚠️ 还没讲到/容易漏掉的关键要点或数据**（按重要性排序，提醒我接下来补齐）"
        )
        self._fire_ai("⚠️ 检查漏讲要点", prompt)

    def _ask_host_wrapup(self) -> None:
        active = self._doc.active_item if self._doc else None
        title = active.title if active else "当前议题"
        prompt = (
            f"请帮我针对「{title}」及刚刚的讨论，生成一段**主持人阶段收口总结**：\n"
            "1. 中文 3 行核心总结（方便我确认共识）\n"
            "2. 2 句专业得体的英文控场收口 & 过渡到下一个议题的话术（英文句请用双引号括起，附中文释义）"
        )
        self._fire_ai(f"🎤 主持人控场总结 ({title})", prompt)
