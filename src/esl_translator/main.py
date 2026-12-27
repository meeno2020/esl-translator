"""GUI application entrypoint for ESL Translator (Phase 2: Listen + Reverse PTT + History)."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from loguru import logger
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QSystemTrayIcon

from esl_translator.analysis import MeetingAssistant, format_transcript_context
from esl_translator.asr import ASREngine, ModelManager, OpenAICompatibleASREngine
from esl_translator.audio import WasapiLoopbackCapture
from esl_translator.audio.mic_and_output import (
    list_input_microphones,
    list_output_devices,
    play_audio_to_device,
)
from esl_translator.config import AppSettings, load_settings, save_settings
from esl_translator.core import PipelineManager, ReverseEvent, ReverseInterpreter, SubtitleEvent
from esl_translator.obs import OBSSubtitleServer, ProfanityFilter
from esl_translator.storage import TranscriptRepository, export_session
from esl_translator.translate import OpenAICompatibleTranslator
from esl_translator.tts import EdgeTTSEngine
from esl_translator.ui import (
    AgendaPanelWindow,
    AnalysisPanelWindow,
    AppSystemTray,
    CopilotWorkspaceWindow,
    HistoryDialog,
    OBSDirectorPanel,
    SettingsDialog,
    SubtitleOverlayWindow,
    apply_app_theme,
)
from esl_translator.ui.stealth import set_window_capture_excluded
from esl_translator.vad import SileroVAD


def _build_asr_engine(
    settings: AppSettings,
    window: SubtitleOverlayWindow,
) -> ASREngine:
    window.status_received.emit(
        f"正在连接 ASR 服务 ({settings.asr.api_model} @ {settings.asr.api_base_url})..."
    )
    return OpenAICompatibleASREngine(
        base_url=settings.asr.api_base_url,
        api_key=settings.asr.api_key,
        model=settings.asr.api_model,
        language=settings.asr.language,
        initial_prompt=settings.asr.initial_prompt,
        timeout_seconds=settings.asr.timeout_seconds,
    )


def main() -> None:
    state: dict[str, object] = {
        "settings": load_settings(),
        "pipeline": None,
        "reverse": None,
        "translator": None,
        "session_id": None,
        "saved_uids": set(),
        "reverse_seq": 100000,
    }

    settings: AppSettings = state["settings"]  # type: ignore[assignment]
    log_dir = Path.cwd() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level=settings.app.log_level)
    logger.add(
        log_dir / "esl_translator.log",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
        enqueue=True,
    )
    logger.info("ESL Translator started (log file: {})", log_dir / "esl_translator.log")

    app = QApplication(sys.argv)
    # Prevent closing non-modal child windows (History / AI / Settings) from terminating
    # the app when the main SubtitleOverlayWindow uses Qt.WindowType.Tool.
    app.setQuitOnLastWindowClosed(False)
    apply_app_theme(app, settings.overlay.theme)
    models = ModelManager(settings.resolve_models_dir())
    repo = TranscriptRepository(settings.resolve_data_dir() / "transcripts.db")
    obs_server = OBSSubtitleServer(
        port=settings.obs.port,
        display_mode=settings.obs.display_mode,
        font_size=settings.obs.font_size,
    )
    profanity_filter = ProfanityFilter(
        words_text=settings.obs.banned_words,
        enabled=settings.obs.profanity_filter,
    )
    latest_subtitle_holder: dict[str, tuple[str, str]] = {"latest": ("", "")}

    provider_cfg = settings.translation.get_active_provider()
    provider_label = f"{settings.translation.active_provider}: {provider_cfg.model}"

    history_dialog_holder: dict[str, HistoryDialog | None] = {"dialog": None}
    analysis_panel_holder: dict[str, AnalysisPanelWindow | None] = {"panel": None}
    agenda_panel_holder: dict[str, AgendaPanelWindow | None] = {"agenda": None}
    obs_panel_holder: dict[str, OBSDirectorPanel | None] = {"obs": None}
    workspace_holder: dict[str, CopilotWorkspaceWindow | None] = {"workspace": None}

    def _speak_english_reply(text: str) -> None:
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        tts = EdgeTTSEngine(voice=cur.reverse.tts_voice, rate=cur.reverse.tts_rate)
        audio = tts.synthesize(text)
        play_audio_to_device(audio.samples, audio.sample_rate, cur.reverse.output_device)

    def _apply_stealth_everywhere(enabled: bool) -> None:
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        cur.overlay.stealth_mode = enabled
        if window.is_stealth != enabled:
            window.set_stealth_mode(enabled)
        ws = workspace_holder["workspace"]
        if ws is not None:
            ws.set_stealth_mode(enabled)
        hist = history_dialog_holder["dialog"]
        if hist is not None and hist.parent() is None:
            set_window_capture_excluded(hist, enabled)
        panel = analysis_panel_holder["panel"]
        if panel is not None and panel.parent() is None:
            set_window_capture_excluded(panel, enabled)

    def _toggle_theme_quick() -> None:
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        cur.overlay.theme = "light" if cur.overlay.theme == "dark" else "dark"
        apply_app_theme(app, cur.overlay.theme)
        save_settings(cur)
        window.status_received.emit(
            f"已切换全局主题 -> {'暗夜磨砂玻璃' if cur.overlay.theme == 'dark' else '极简浅色毛玻璃'}"
        )

    def _notify_utterance_saved(sid: int) -> None:
        hist = history_dialog_holder["dialog"]
        if hist is not None:
            hist.utterance_added.emit(sid)
        panel = analysis_panel_holder["panel"]
        if panel is not None:
            panel.utterance_added.emit(sid)

    def _handle_pipeline_event(ev: SubtitleEvent) -> None:
        safe_src, _ = profanity_filter.sanitize(ev.source_text)
        safe_dst, _ = profanity_filter.sanitize(ev.translated_text)
        if safe_src != ev.source_text or safe_dst != ev.translated_text:
            ev = SubtitleEvent(
                utterance_id=ev.utterance_id,
                source_text=safe_src,
                translated_text=safe_dst,
                language=ev.language,
                is_partial=ev.is_partial,
                is_final=ev.is_final,
                skipped_translation=ev.skipped_translation,
                asr_ms=ev.asr_ms,
                ttft_ms=ev.ttft_ms,
                total_ms=ev.total_ms,
                timestamp=ev.timestamp,
                error=ev.error,
            )

        window.subtitle_received.emit(ev)
        if ev.source_text:
            latest_subtitle_holder["latest"] = (ev.source_text, ev.translated_text)
            obs_server.publish_subtitle(
                source_text=ev.source_text,
                translated_text=ev.translated_text,
                speaker="other",
                is_partial=ev.is_partial,
            )
        if ev.is_final and ev.source_text:
            sid = state["session_id"]
            saved_uids: set[int] = state["saved_uids"]  # type: ignore[assignment]
            if isinstance(sid, int) and ev.utterance_id not in saved_uids:
                saved_uids.add(ev.utterance_id)
                try:
                    repo.add_utterance(
                        session_id=sid,
                        seq=ev.utterance_id,
                        source_text=ev.source_text,
                        translated_text=ev.translated_text,
                        language=ev.language,
                        asr_ms=ev.asr_ms,
                        total_ms=ev.total_ms,
                        timestamp=ev.timestamp,
                    )
                    _notify_utterance_saved(sid)
                except Exception as exc:
                    logger.warning("Failed to persist utterance #{}: {}", ev.utterance_id, exc)

    def _handle_reverse_event(rev: ReverseEvent) -> None:
        if rev.error or not rev.source_text:
            return
        seq = int(state["reverse_seq"]) + 1  # type: ignore[arg-type]
        state["reverse_seq"] = seq
        ev = SubtitleEvent(
            utterance_id=seq,
            source_text=f"[我方] {rev.source_text}",
            translated_text=f"🔊 {rev.translated_text}",
            language="self",
            is_final=True,
            total_ms=rev.total_ms,
        )
        window.subtitle_received.emit(ev)
        safe_src, _ = profanity_filter.sanitize(rev.source_text)
        safe_dst, _ = profanity_filter.sanitize(rev.translated_text)
        latest_subtitle_holder["latest"] = (safe_src, safe_dst)
        obs_server.publish_subtitle(
            source_text=safe_src,
            translated_text=safe_dst,
            speaker="self",
            is_partial=False,
        )
        sid = state["session_id"]
        if isinstance(sid, int):
            try:
                repo.add_utterance(
                    session_id=sid,
                    seq=seq,
                    source_text=f"[我方] {rev.source_text}",
                    translated_text=rev.translated_text,
                    language="self",
                    total_ms=rev.total_ms,
                )
                _notify_utterance_saved(sid)
            except Exception as exc:
                logger.warning("Failed to persist reverse utterance: {}", exc)

    def _stop_current_pipeline() -> None:
        rev: ReverseInterpreter | None = state["reverse"]  # type: ignore[assignment]
        if rev is not None:
            rev.stop()
            state["reverse"] = None
        existing: PipelineManager | None = state["pipeline"]  # type: ignore[assignment]
        if existing is not None:
            existing.stop()
            state["pipeline"] = None
        tr: OpenAICompatibleTranslator | None = state["translator"]  # type: ignore[assignment]
        if tr is not None:
            tr.close()
            state["translator"] = None
        sid = state["session_id"]
        if isinstance(sid, int):
            try:
                repo.end_session(sid)
            except Exception as exc:
                logger.debug("Failed to close session {}: {}", sid, exc)

    def _start_pipeline_async() -> None:
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        try:
            window.status_received.emit("正在检查/下载本地语音模型...")

            def _progress(label: str, done: int, total: int) -> None:
                if total > 0:
                    pct = done * 100 // total
                    window.status_received.emit(f"下载 {label}: {pct}%")

            vad_path = models.ensure_silero_vad(cur.vad.model_name, on_progress=_progress)
            asr = _build_asr_engine(cur, window)

            capture = WasapiLoopbackCapture(
                device_name=cur.audio.loopback_device,
                target_sample_rate=cur.audio.target_sample_rate,
                chunk_ms=cur.audio.chunk_ms,
                on_status=lambda msg: window.status_received.emit(msg),
            )
            vad = SileroVAD(
                model_path=vad_path,
                sample_rate=cur.audio.target_sample_rate,
                threshold=cur.vad.threshold,
                min_silence_duration=cur.vad.min_silence_duration,
                min_speech_duration=cur.vad.min_speech_duration,
                max_speech_duration=cur.vad.max_speech_duration,
                partial_interval=cur.vad.partial_interval,
            )
            p_cfg = cur.translation.get_active_provider()
            translator = OpenAICompatibleTranslator(
                provider=p_cfg,
                temperature=cur.translation.temperature,
                timeout_seconds=cur.translation.timeout_seconds,
                accent_correction=cur.translation.accent_correction,
                glossary=cur.translation.glossary,
            )
            state["translator"] = translator

            sid = repo.create_session(
                asr_engine=cur.asr.api_model,
                provider=f"{cur.translation.active_provider}:{p_cfg.model}",
                source_lang=cur.translation.source_lang,
                target_lang=cur.translation.target_lang,
            )
            state["session_id"] = sid
            state["saved_uids"] = set()

            pipeline = PipelineManager(
                audio_capture=capture,
                vad=vad,
                asr=asr,
                translator=translator,
                source_lang=cur.translation.source_lang,
                target_lang=cur.translation.target_lang,
                context_window=cur.translation.context_window,
                translation_enabled=cur.translation.enabled,
                skip_same_language=cur.translation.skip_same_language,
                on_event=_handle_pipeline_event,
                on_status=lambda msg: window.status_received.emit(msg),
            )
            state["pipeline"] = pipeline
            pipeline.start()

            if cur.reverse.enabled:
                tts = EdgeTTSEngine(voice=cur.reverse.tts_voice, rate=cur.reverse.tts_rate)
                reverse = ReverseInterpreter(
                    config=cur.reverse,
                    transcribe_fn=pipeline.transcribe_once,
                    translator=translator,
                    tts=tts,
                    on_status=lambda msg: window.status_received.emit(msg),
                    on_result=_handle_reverse_event,
                )
                reverse.start()
                state["reverse"] = reverse
        except Exception as exc:
            logger.exception("Failed to start pipeline: {}", exc)
            window.status_received.emit(f"启动失败: {exc}")

    def toggle_listen(should_listen: bool) -> None:
        if tray is not None:
            tray.update_listen_text(should_listen)
        if should_listen:
            threading.Thread(target=_start_pipeline_async, daemon=True).start()
        else:
            threading.Thread(target=_stop_current_pipeline, daemon=True).start()

    def toggle_translate(enabled: bool) -> None:
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        cur.translation.enabled = enabled
        existing: PipelineManager | None = state["pipeline"]  # type: ignore[assignment]
        if existing is not None:
            existing.set_translation_enabled(enabled)

    def open_settings() -> None:
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        devices, mics, outs = [], [], []
        try:
            devices = WasapiLoopbackCapture().list_devices()
        except Exception as exc:
            logger.debug("Could not enumerate loopback devices: {}", exc)
        try:
            mics = list_input_microphones()
            outs = list_output_devices()
        except Exception as exc:
            logger.debug("Could not enumerate mic/output devices: {}", exc)

        def _apply(updated: AppSettings) -> None:
            state["settings"] = updated
            save_settings(updated)
            apply_app_theme(app, updated.overlay.theme)
            window.apply_overlay_config(updated.overlay)
            _apply_stealth_everywhere(updated.overlay.stealth_mode)
            window.set_translation_enabled_ui(updated.translation.enabled)
            p_cfg = updated.translation.get_active_provider()
            window.status_received.emit(
                f"设置已保存 | {updated.translation.active_provider}: {p_cfg.model}"
            )
            if state["pipeline"] is not None:
                def _restart() -> None:
                    _stop_current_pipeline()
                    _start_pipeline_async()

                threading.Thread(target=_restart, daemon=True).start()

        dlg = SettingsDialog(
            cur,
            audio_devices=devices,
            mic_devices=mics,
            output_devices=outs,
            on_save=_apply,
            parent=None,
        )
        dlg.raise_()
        dlg.activateWindow()
        dlg.exec()

    def _trigger_ai_from_agenda(prompt: str, label: str) -> None:
        panel = _ensure_analysis_panel()
        ws = workspace_holder["workspace"]
        if ws is not None and ws.isVisible():
            ws.analysis_dock.show()
            ws.analysis_dock.raise_()
        else:
            panel.show()
            panel.raise_()
            panel.activateWindow()
        panel.ask_question(prompt, display_label=label)

    def _ensure_agenda_panel() -> AgendaPanelWindow:
        ag = agenda_panel_holder["agenda"]
        if ag is None:
            ag = AgendaPanelWindow(on_trigger_ai=_trigger_ai_from_agenda)
            agenda_panel_holder["agenda"] = ag
        return ag

    def _ensure_analysis_panel() -> AnalysisPanelWindow:
        panel = analysis_panel_holder["panel"]
        if panel is None:
            panel = AnalysisPanelWindow(
                repo=repo,
                get_settings=lambda: state["settings"],  # type: ignore[return-value]
                get_active_session_id=lambda: state["session_id"] if isinstance(state["session_id"], int) else None,
                get_agenda_context=lambda: agenda_panel_holder["agenda"].get_agenda_context()
                if agenda_panel_holder["agenda"] is not None
                else "",
                on_speak_text=_speak_english_reply,
            )
            analysis_panel_holder["panel"] = panel
        return panel

    def _ensure_history_panel() -> HistoryDialog:
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        dlg = history_dialog_holder["dialog"]
        if dlg is None:
            dlg = HistoryDialog(
                repo=repo,
                default_export_dir=cur.resolve_data_dir() / "exports",
                on_send_to_ai=_send_session_to_ai,
                on_ai_rename=_ai_rename_session,
                parent=None,
            )
            history_dialog_holder["dialog"] = dlg
        return dlg

    def _ensure_obs_panel() -> OBSDirectorPanel:
        panel = obs_panel_holder["obs"]
        if panel is None:
            panel = OBSDirectorPanel(
                obs_server=obs_server,
                profanity_filter=profanity_filter,
                get_settings=lambda: state["settings"],  # type: ignore[return-value]
                get_latest_subtitle=lambda: latest_subtitle_holder["latest"],
            )
            obs_panel_holder["obs"] = panel
        return panel

    def open_workspace() -> None:
        ws = workspace_holder["workspace"]
        if ws is None:
            ag = _ensure_agenda_panel()
            hist = _ensure_history_panel()
            panel = _ensure_analysis_panel()
            obs_p = _ensure_obs_panel()
            cur: AppSettings = state["settings"]  # type: ignore[assignment]
            ws = CopilotWorkspaceWindow(
                history_widget=hist,
                analysis_widget=panel,
                agenda_widget=ag,
                obs_widget=obs_p,
                on_toggle_theme=_toggle_theme_quick,
                on_toggle_stealth=_apply_stealth_everywhere,
                on_open_settings=open_settings,
                stealth_mode=cur.overlay.stealth_mode,
            )
            workspace_holder["workspace"] = ws
        else:
            if history_dialog_holder["dialog"] is not None:
                history_dialog_holder["dialog"].refresh()
            if analysis_panel_holder["panel"] is not None:
                analysis_panel_holder["panel"].refresh_context_badge()
        ws.show()
        ws.raise_()
        ws.activateWindow()

    def _send_session_to_ai(session_id: int) -> None:
        panel = _ensure_analysis_panel()
        panel.pin_session(session_id)
        ws = workspace_holder["workspace"]
        if ws is not None and ws.isVisible():
            ws.analysis_dock.show()
            ws.analysis_dock.raise_()
        else:
            panel.show()
            panel.raise_()
            panel.activateWindow()

    def _ai_rename_session(session_id: int) -> str:
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        utterances = repo.get_utterances(session_id)
        ctx = format_transcript_context(utterances[:20], max_items=20)
        if not ctx:
            return ""
        if cur.analysis.use_separate_provider and cur.analysis.provider in cur.translation.providers:
            p_cfg = cur.translation.providers[cur.analysis.provider]
        else:
            p_cfg = cur.translation.get_active_provider()
        assistant = MeetingAssistant(
            provider=p_cfg,
            temperature=0.2,
            timeout_seconds=20.0,
            no_think=cur.analysis.no_think,
        )
        try:
            return assistant.generate_session_title(ctx)
        finally:
            assistant.close()

    def open_history() -> None:
        ws = workspace_holder["workspace"]
        if ws is not None:
            ws.history_dock.show()
            if not ws.history_dock.isFloating():
                ws.show()
                ws.raise_()
            if history_dialog_holder["dialog"] is not None:
                history_dialog_holder["dialog"].refresh()
            return
        dlg = _ensure_history_panel()
        dlg.refresh()
        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        set_window_capture_excluded(dlg, cur.overlay.stealth_mode)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def toggle_analysis_panel() -> None:
        ws = workspace_holder["workspace"]
        if ws is not None:
            ws.analysis_dock.show()
            if not ws.analysis_dock.isFloating():
                ws.show()
                ws.raise_()
            if analysis_panel_holder["panel"] is not None:
                analysis_panel_holder["panel"].refresh_context_badge()
            return
        panel = _ensure_analysis_panel()
        if panel.isVisible():
            panel.hide()
        else:
            panel.refresh_context_badge()
            cur: AppSettings = state["settings"]  # type: ignore[assignment]
            set_window_capture_excluded(panel, cur.overlay.stealth_mode)
            panel.show()
            panel.raise_()
            panel.activateWindow()

    def export_current_transcript() -> None:
        sid = state["session_id"]
        if not isinstance(sid, int):
            sessions = repo.list_sessions(limit=1)
            if not sessions:
                QMessageBox.information(window, "导出逐字稿", "暂无可导出的会话记录，请先开始监听。")
                return
            sid = sessions[0].id

        session = repo.get_session(sid)
        if session is None:
            QMessageBox.information(window, "导出逐字稿", "未找到对应会话记录。")
            return
        utterances = repo.get_utterances(sid)
        if not utterances:
            QMessageBox.information(window, "导出逐字稿", "当前会话暂无逐字稿内容。")
            return

        cur: AppSettings = state["settings"]  # type: ignore[assignment]
        export_dir = cur.resolve_data_dir() / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        default_name = time.strftime("transcript_%Y%m%d_%H%M%S.srt", time.localtime(session.started_at))

        file_path, _ = QFileDialog.getSaveFileName(
            window,
            "导出逐字稿",
            str(export_dir / default_name),
            "SRT 双语字幕 (*.srt);;纯文本逐字稿 (*.txt);;WebVTT 字幕 (*.vtt);;JSON 数据 (*.json)",
        )
        if not file_path:
            return
        try:
            saved = export_session(session, utterances, Path(file_path))
            window.status_received.emit(f"已导出 {len(utterances)} 条逐字稿 -> {saved.name}")
        except Exception as exc:
            QMessageBox.warning(window, "导出失败", str(exc))

    tray: AppSystemTray | None = None

    window = SubtitleOverlayWindow(
        config=settings.overlay,
        provider_label=provider_label,
        translation_enabled=settings.translation.enabled,
        on_toggle_listen=toggle_listen,
        on_toggle_translate=toggle_translate,
        on_open_workspace=open_workspace,
        on_open_settings=open_settings,
        on_open_history=open_history,
        on_open_analysis=toggle_analysis_panel,
        on_export=export_current_transcript,
        on_lock_changed=lambda locked: tray.update_lock_text(locked) if tray else None,
        on_stealth_changed=_apply_stealth_everywhere,
    )

    if QSystemTrayIcon.isSystemTrayAvailable():
        tray = AppSystemTray(
            on_toggle_visible=lambda: window.hide() if window.isVisible() else window.show(),
            on_toggle_lock=lambda: window.set_locked(not window.is_locked),
            on_toggle_listen=window.toggle_listening,
            on_open_workspace=open_workspace,
            on_open_settings=open_settings,
            on_open_history=open_history,
            on_open_analysis=toggle_analysis_panel,
            on_export=export_current_transcript,
            on_quit=app.quit,
        )
        tray.show()

    window.show()

    def _on_quit() -> None:
        if tray is not None:
            tray.hide()
        ws = workspace_holder["workspace"]
        if ws is not None:
            ws.save_layout()
            ws.hide()
        panel = analysis_panel_holder["panel"]
        if panel is not None:
            panel.cleanup()
            panel.close()
        hist = history_dialog_holder["dialog"]
        if hist is not None:
            hist.close()
        obs_server.stop()
        _stop_current_pipeline()
        repo.close()

    app.aboutToQuit.connect(_on_quit)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
