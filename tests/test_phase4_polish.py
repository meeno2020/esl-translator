"""Phase 4 polish tests: presets, session rename/pin, Chinese LIKE search, non-closing child windows."""

from __future__ import annotations

import os
from pathlib import Path

from esl_translator.config.settings import AppSettings, GlossaryPreset
from esl_translator.core.pipeline import is_asr_hallucination
from esl_translator.storage import TranscriptRepository


def test_asr_hallucination_filter() -> None:
    assert is_asr_hallucination("请不吝点赞 订阅 转发 打赏支持明镜与点点栏目") is True
    assert is_asr_hallucination("请不吝点赞订阅") is True
    assert is_asr_hallucination("Thanks for watching!") is True
    assert is_asr_hallucination("Subtitles by the Amara.org community") is True
    # Must NOT filter genuine meeting sentences
    assert is_asr_hallucination("Thank you very much.") is False
    assert is_asr_hallucination("Please subscribe to the Kafka event topic.") is False
    assert is_asr_hallucination("感谢大家今天参加会议。") is False


def test_chinese_substring_search_and_rename(tmp_path: Path) -> None:
    repo = TranscriptRepository(tmp_path / "p4.db")
    try:
        sid = repo.create_session(title="原始标题")
        repo.add_utterance(
            session_id=sid,
            seq=1,
            source_text="Very expensive rental for a cabana.",
            translated_text="躺椅区的租金很贵。",
            language="en",
        )
        # Chinese substring search should succeed via LIKE fallback
        hits = repo.search_utterances("躺椅区")
        assert len(hits) == 1
        assert "cabana" in hits[0].source_text

        repo.rename_session(sid, "Oracle 酒店预订演示")
        updated = repo.get_session(sid)
        assert updated is not None
        assert updated.title == "Oracle 酒店预订演示"
    finally:
        repo.close()


def test_settings_dialog_presets_apply_and_save() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    settings = AppSettings(
        presets=[
            GlossaryPreset(
                name="测试会议预设",
                initial_prompt="Hospitality cloud demo.",
                glossary="Cabana, Rate Code, OfferCloud",
            )
        ]
    )
    dlg = SettingsDialog(settings)
    idx = dlg._preset_combo.findData("测试会议预设")
    assert idx >= 0
    dlg._preset_combo.setCurrentIndex(idx)
    dlg._apply_selected_preset()

    updated = dlg.build_updated_settings()
    assert updated.active_preset == "测试会议预设"
    assert updated.asr.initial_prompt == "Hospitality cloud demo."
    assert updated.translation.glossary == "Cabana, Rate Code, OfferCloud"

    dlg.close()
    app.processEvents()


def test_analysis_panel_pin_historical_session(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.ui.analysis_panel import AnalysisPanelWindow

    app = QApplication.instance() or QApplication([])
    repo = TranscriptRepository(tmp_path / "pin.db")
    try:
        sid1 = repo.create_session(title="旧会议")
        repo.add_utterance(session_id=sid1, seq=1, source_text="Old topic", translated_text="旧议题")
        sid2 = repo.create_session(title="当前会议")
        repo.add_utterance(session_id=sid2, seq=1, source_text="Live topic", translated_text="实时议题")

        panel = AnalysisPanelWindow(
            repo=repo,
            get_settings=AppSettings,
            get_active_session_id=lambda: sid2,
        )
        assert f"实时会话 #{sid2}" in panel._ctx_label.text()

        panel.pin_session(sid1)
        assert f"历史会话 #{sid1}" in panel._ctx_label.text()

        panel.pin_session(None)
        assert f"实时会话 #{sid2}" in panel._ctx_label.text()

        panel.cleanup()
        panel.close()
        app.processEvents()
    finally:
        repo.close()
