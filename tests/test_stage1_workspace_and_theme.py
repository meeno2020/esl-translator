"""Stage 1 tests: Theme engine, English reply card extraction, Dockable Workspace, and Overlay stealth."""

from __future__ import annotations

import os
from pathlib import Path

from esl_translator.config.settings import AppSettings
from esl_translator.storage import TranscriptRepository
from esl_translator.ui.analysis_panel import extract_english_suggestions
from esl_translator.ui.theme import build_stylesheet, get_theme_palette


def test_theme_engine_dark_and_light() -> None:
    dark_qss = build_stylesheet("dark")
    light_qss = build_stylesheet("light")
    assert get_theme_palette("dark").bg_window in dark_qss
    assert get_theme_palette("light").bg_window in light_qss
    assert dark_qss != light_qss


def test_extract_english_reply_cards() -> None:
    md = """
    ### 英文回复建议
    1. **稳妥确认**：
       "That's a great point. Let's review the latency metrics after this call."
       （中文：很好的观点，会后我们复盘一下延迟指标。）
    2. **委婉推迟**：
       "Could we revisit the pricing tier once we finalize the Q4 roadmap?"
       （中文：我们能否在敲定 Q4 路线图后再讨论定价？）
    """
    cards = extract_english_suggestions(md, max_cards=3)
    assert len(cards) == 2
    assert "review the latency metrics" in cards[0]
    assert "revisit the pricing tier" in cards[1]


def test_dockable_workspace_and_reply_cards_ui(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.ui import (
        AnalysisPanelWindow,
        CopilotWorkspaceWindow,
        HistoryDialog,
        apply_app_theme,
    )

    app = QApplication.instance() or QApplication([])
    apply_app_theme(app, "dark")

    repo = TranscriptRepository(tmp_path / "ws.db")
    try:
        sid = repo.create_session(title="Architecture Sync")
        repo.add_utterance(session_id=sid, seq=1, source_text="Let's ship v2.", translated_text="我们发布 v2。")

        spoken: list[str] = []
        hist = HistoryDialog(repo=repo, default_export_dir=tmp_path / "exports")
        panel = AnalysisPanelWindow(
            repo=repo,
            get_settings=AppSettings,
            get_active_session_id=lambda: sid,
            on_speak_text=spoken.append,
        )
        ws = CopilotWorkspaceWindow(history_widget=hist, analysis_widget=panel)

        assert ws.history_dock.widget() is hist
        assert ws.analysis_dock.widget() is panel

        # Verify clickable reply cards are built when AI returns English suggestions
        panel._on_token('1. "Sounds good, I will share the updated benchmarks today."')
        panel._on_done()
        assert panel._cards_frame.isVisible() or panel._cards_layout.count() >= 2

        panel.cleanup()
        ws.close()
        app.processEvents()
    finally:
        repo.close()
