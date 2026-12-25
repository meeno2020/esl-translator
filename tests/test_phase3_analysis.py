"""Phase 3 tests: MeetingAssistant context formatting, streaming, and AnalysisPanelWindow UI."""

from __future__ import annotations

import os
from pathlib import Path

from esl_translator.analysis import QUICK_PROMPTS, format_transcript_context
from esl_translator.config.settings import AppSettings
from esl_translator.storage import TranscriptRepository, UtteranceRecord


def test_format_transcript_context_speakers_and_window() -> None:
    utterances = [
        UtteranceRecord(
            id=1,
            session_id=1,
            seq=1,
            timestamp=1700000000.0,
            source_text="We need to reduce latency by 30%.",
            translated_text="我们需要把延迟降低 30%。",
            language="en",
            asr_ms=120.0,
            total_ms=500.0,
        ),
        UtteranceRecord(
            id=2,
            session_id=1,
            seq=2,
            timestamp=1700000010.0,
            source_text="[我方] 我们可以下周先做一版压测。",
            translated_text="We can run a load test next week first.",
            language="self",
            asr_ms=90.0,
            total_ms=420.0,
        ),
    ]

    ctx = format_transcript_context(utterances, max_items=10)
    assert "[对方/视频]" in ctx
    assert "[我方]" in ctx
    assert "reduce latency by 30%" in ctx
    assert "我们可以下周先做一版压测" in ctx

    # Respects sliding window cap
    ctx_small = format_transcript_context(utterances, max_items=1)
    assert "reduce latency" not in ctx_small
    assert "压测" in ctx_small


def test_quick_prompts_defined() -> None:
    labels = [label for label, _ in QUICK_PROMPTS]
    assert "总结要点" in labels
    assert "提炼分歧" in labels
    assert "英文回复建议" in labels
    assert "会议纪要与待办" in labels


def test_analysis_panel_ui_smoke(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.ui.analysis_panel import AnalysisPanelWindow

    app = QApplication.instance() or QApplication([])
    repo = TranscriptRepository(tmp_path / "analysis.db")
    try:
        sid = repo.create_session(title="Q4 Planning", asr_engine="whisper", provider="llama_cpp:Qwen3-8B")
        repo.add_utterance(
            session_id=sid,
            seq=1,
            source_text="Should we prioritize mobile or desktop first?",
            translated_text="我们应该优先做移动端还是桌面端？",
            language="en",
        )
        settings = AppSettings()
        panel = AnalysisPanelWindow(
            repo=repo,
            get_settings=lambda: settings,
            get_active_session_id=lambda: sid,
        )
        ctx = panel.refresh_context_badge()
        assert "最近 1/1 条逐字稿" in panel._ctx_label.text()
        assert "prioritize mobile or desktop" in ctx

        # Simulate streaming tokens into viewer
        panel._markdown_blocks.append("### 🧑‍💻 总结要点\n")
        panel._on_token("- 核心议题：**移动端 vs 桌面端优先级**")
        panel._on_done()
        assert "移动端" in panel._viewer.toPlainText()

        panel.cleanup()
        panel.close()
        app.processEvents()
    finally:
        repo.close()
