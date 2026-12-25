"""Phase 1 unit tests: SQLite transcript store, exporters, accent prompts, settings dialog."""

from __future__ import annotations

import json
import os
from pathlib import Path

from esl_translator.config.settings import AppSettings, load_settings, save_settings
from esl_translator.storage import TranscriptRepository, export_session
from esl_translator.translate.openai_compat import _build_system_prompt


def test_sqlite_transcript_crud_and_fts_search(tmp_path: Path) -> None:
    repo = TranscriptRepository(tmp_path / "transcripts.db")
    try:
        sid = repo.create_session(
            title="Weekly Sync",
            asr_engine="whisper",
            provider="deepseek:deepseek-chat",
            source_lang="en",
            target_lang="中文",
            started_at=1000.0,
        )
        repo.add_utterance(
            session_id=sid,
            seq=1,
            source_text="Let's review the Kubernetes deployment latency.",
            translated_text="我们来复盘一下 Kubernetes 部署延迟。",
            language="en",
            asr_ms=120.0,
            total_ms=650.0,
            timestamp=1002.5,
        )
        repo.add_utterance(
            session_id=sid,
            seq=2,
            source_text="The Hong Kong team will ship tomorrow.",
            translated_text="香港团队明天会发布。",
            language="en",
            asr_ms=110.0,
            total_ms=590.0,
            timestamp=1006.0,
        )
        repo.end_session(sid, ended_at=1015.0)

        session = repo.get_session(sid)
        assert session is not None
        assert session.utterance_count == 2
        assert session.ended_at == 1015.0

        utterances = repo.get_utterances(sid)
        assert len(utterances) == 2
        assert utterances[0].seq == 1

        hits = repo.search_utterances("Kubernetes")
        assert len(hits) == 1
        assert "Kubernetes" in hits[0].source_text

        # Export all 4 formats
        for ext in ("txt", "srt", "vtt", "json"):
            out = export_session(session, utterances, tmp_path / f"out.{ext}")
            assert out.exists()
            text = out.read_text(encoding="utf-8")
            assert "Kubernetes" in text
            assert "香港团队明天会发布" in text

        srt_text = (tmp_path / "out.srt").read_text(encoding="utf-8")
        assert "00:00:02,500 --> 00:00:06,000" in srt_text

        vtt_text = (tmp_path / "out.vtt").read_text(encoding="utf-8")
        assert vtt_text.startswith("WEBVTT")

        parsed = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
        assert parsed["session"]["title"] == "Weekly Sync"
        assert len(parsed["utterances"]) == 2
    finally:
        repo.close()


def test_accent_correction_and_glossary_prompt() -> None:
    prompt = _build_system_prompt(
        "auto",
        "中文",
        accent_correction=True,
        glossary="Kubernetes, Q4 OKR",
    )
    assert "非母语口音" in prompt
    assert "Kubernetes, Q4 OKR" in prompt


def test_settings_dialog_roundtrip(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    settings = AppSettings()
    dlg = SettingsDialog(settings)

    # Simulate user editing DeepSeek + ASR API + hotwords + glossary
    dlg._provider_combo.setCurrentText("deepseek")
    dlg._api_key_edit.setText("sk-test-123")
    dlg._glossary_edit.setPlainText("Latency, Pod, SLA")
    dlg._initial_prompt_edit.setPlainText("Technical standup with Indian and HK speakers")
    dlg._asr_api_url_edit.setText("http://127.0.0.1:8099/v1")
    dlg._asr_api_model_edit.setText("large-v3-turbo")

    updated = dlg.build_updated_settings()
    assert updated.translation.active_provider == "deepseek"
    assert updated.translation.providers["deepseek"].api_key == "sk-test-123"
    assert updated.translation.glossary == "Latency, Pod, SLA"
    assert updated.asr.initial_prompt == "Technical standup with Indian and HK speakers"
    assert updated.asr.api_base_url == "http://127.0.0.1:8099/v1"
    assert updated.asr.api_model == "large-v3-turbo"

    # Persist and reload from YAML
    saved_path = save_settings(updated, tmp_path / "config.yaml")
    reloaded = load_settings(config_path=saved_path, default_path=Path("config.default.yaml"))
    assert reloaded.translation.active_provider == "deepseek"
    assert reloaded.asr.api_model == "large-v3-turbo"
    assert reloaded.asr.initial_prompt == "Technical standup with Indian and HK speakers"

    dlg.close()
    app.processEvents()
