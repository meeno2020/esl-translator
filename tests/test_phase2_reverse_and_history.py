"""Phase 2 tests: Reverse PTT pipeline, HistoryDialog FTS5 search, and VB-Cable resolution."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from esl_translator.asr.base import ASRResult
from esl_translator.config.settings import ReverseSection
from esl_translator.core.reverse import ReverseEvent, ReverseInterpreter
from esl_translator.storage import TranscriptRepository
from esl_translator.tts.base import TTSAudio


class _FakeRecorder:
    def __init__(self) -> None:
        self._recording = False

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> None:
        self._recording = True

    def stop(self) -> np.ndarray:
        self._recording = False
        return np.ones(16000, dtype=np.float32) * 0.1


class _FakeTranslator:
    def translate_stream(
        self,
        text: str,
        source_lang: str = "auto",
        target_lang: str = "English",
        context=None,
    ) -> Iterator[str]:
        yield "I agree with your proposal, "
        yield "let's ship it tomorrow."

    def health_check(self) -> tuple[bool, str]:
        return True, "OK"


class _FakeTTS:
    @property
    def name(self) -> str:
        return "fake-tts"

    def synthesize(self, text: str, voice: str | None = None) -> TTSAudio:
        return TTSAudio(samples=np.zeros(24000, dtype=np.float32), sample_rate=24000, latency_ms=20.0)


def test_reverse_interpreter_end_to_end() -> None:
    results: list[ReverseEvent] = []
    played: list[tuple[int, int, str]] = []

    def _fake_play(samples: np.ndarray, sr: int, dev_name: str) -> str:
        played.append((samples.size, sr, dev_name))
        return "CABLE Input (VB-Audio Virtual Cable)"

    rev = ReverseInterpreter(
        config=ReverseSection(hotkey="ctrl_r", output_device="CABLE Input"),
        transcribe_fn=lambda _audio: ASRResult(text="我同意你的方案，明天上线吧。", language="zh", latency_ms=50.0),
        translator=_FakeTranslator(),
        tts=_FakeTTS(),
        recorder=_FakeRecorder(),  # type: ignore[arg-type]
        play_fn=_fake_play,
        on_result=results.append,
    )

    rev.trigger_press()
    rev.trigger_release()

    deadline = time.time() + 3.0
    while time.time() < deadline and not results:
        time.sleep(0.03)

    assert len(results) == 1
    assert results[0].error == ""
    assert results[0].source_text == "我同意你的方案，明天上线吧。"
    assert results[0].translated_text == "I agree with your proposal, let's ship it tomorrow."
    assert results[0].output_device == "CABLE Input (VB-Audio Virtual Cable)"
    assert len(played) == 1 and played[0] == (24000, 24000, "CABLE Input")


def test_history_dialog_search_and_delete(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from esl_translator.ui.history_dialog import HistoryDialog

    app = QApplication.instance() or QApplication([])
    repo = TranscriptRepository(tmp_path / "hist.db")
    try:
        sid = repo.create_session(title="Product Review", asr_engine="whisper", provider="llama_cpp:Qwen3-8B")
        repo.add_utterance(
            session_id=sid,
            seq=1,
            source_text="Let's finalize the roadmap.",
            translated_text="我们来敲定路线图。",
            language="en",
        )
        dlg = HistoryDialog(repo=repo, default_export_dir=tmp_path / "exports")
        assert dlg._session_list.count() == 1
        assert "路线图" in dlg._viewer.toPlainText()

        dlg._search_edit.setText("roadmap")
        dlg._run_search()
        assert "命中 1 条" in dlg._status_label.text()

        dlg.close()
        app.processEvents()
    finally:
        repo.close()
