"""Phase 0 CLI PoC: Verify WASAPI Loopback -> Silero VAD -> SenseVoice -> Streaming Translation."""

from __future__ import annotations

import argparse
import sys
import time

from loguru import logger

from esl_translator.asr import ASREngine, FasterWhisperEngine, ModelManager, SenseVoiceEngine
from esl_translator.audio import WasapiLoopbackCapture
from esl_translator.config import load_settings
from esl_translator.core import PipelineManager, SubtitleEvent
from esl_translator.translate import OpenAICompatibleTranslator
from esl_translator.vad import SileroVAD


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="esl-poc",
        description="Phase 0 CLI verification for WASAPI + Silero VAD + SenseVoice + Streaming LLM",
    )
    parser.add_argument("--list-devices", action="store_true", help="List WASAPI loopback devices and exit")
    parser.add_argument("--device", default="", help="Substring of WASAPI loopback device name")
    parser.add_argument("--provider", default="", help="Override translation provider (ollama/deepseek/custom)")
    parser.add_argument("--asr", default="", choices=["", "whisper", "sensevoice"], help="Override ASR engine")
    parser.add_argument("--no-translate", action="store_true", help="Run ASR only without calling LLM")
    parser.add_argument("--config", default=None, help="Path to custom config.yaml")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    settings = load_settings(args.config)

    logger.remove()
    logger.add(sys.stderr, level=settings.app.log_level)

    capture = WasapiLoopbackCapture(
        device_name=args.device or settings.audio.loopback_device,
        target_sample_rate=settings.audio.target_sample_rate,
        chunk_ms=settings.audio.chunk_ms,
    )

    if args.list_devices:
        devices = capture.list_devices()
        print("Available Windows WASAPI Loopback devices:")
        for d in devices:
            marker = " [DEFAULT]" if d.is_default else ""
            print(f"  [{d.index}] {d.name} ({d.sample_rate} Hz, {d.channels} ch){marker}")
        return

    if args.provider:
        settings.translation.active_provider = args.provider
    if args.asr:
        settings.asr.engine = args.asr

    models = ModelManager(settings.resolve_models_dir())
    vad_model_path = models.ensure_silero_vad(settings.vad.model_name)

    vad = SileroVAD(
        model_path=vad_model_path,
        sample_rate=settings.audio.target_sample_rate,
        threshold=settings.vad.threshold,
        min_silence_duration=settings.vad.min_silence_duration,
        min_speech_duration=settings.vad.min_speech_duration,
        max_speech_duration=settings.vad.max_speech_duration,
        partial_interval=settings.vad.partial_interval,
    )
    asr: ASREngine
    if settings.asr.engine == "whisper":
        asr = FasterWhisperEngine(
            model_size=settings.asr.whisper_model,
            download_root=models.models_dir / "whisper",
            device=settings.asr.whisper_device,
            compute_type=settings.asr.whisper_compute_type,
            language=settings.asr.language,
            num_threads=settings.asr.num_threads,
            initial_prompt=settings.asr.initial_prompt,
        )
    else:
        asr_model_dir = models.ensure_sensevoice(settings.asr.sensevoice_model)
        asr = SenseVoiceEngine(
            model_dir=asr_model_dir,
            language=settings.asr.language,
            num_threads=settings.asr.num_threads,
            use_itn=settings.asr.use_itn,
            use_int8=settings.asr.use_int8,
        )

    translator = None
    if not args.no_translate:
        provider_cfg = settings.translation.get_active_provider()
        translator = OpenAICompatibleTranslator(
            provider=provider_cfg,
            temperature=settings.translation.temperature,
            timeout_seconds=settings.translation.timeout_seconds,
            accent_correction=settings.translation.accent_correction,
            glossary=settings.translation.glossary,
        )
        print(
            f"Translation provider: {settings.translation.active_provider} "
            f"({provider_cfg.model} @ {provider_cfg.base_url})"
        )

    last_printed_uid = -1

    def on_event(ev: SubtitleEvent) -> None:
        nonlocal last_printed_uid
        if ev.utterance_id != last_printed_uid:
            last_printed_uid = ev.utterance_id
            print(f"\n[#{ev.utterance_id} | ASR {ev.asr_ms:.0f}ms] {ev.source_text}")
        if ev.is_final:
            if ev.error:
                print(f"  -> [翻译失败] {ev.error}")
            elif ev.translated_text:
                print(
                    f"  -> {ev.translated_text} "
                    f"(TTFT {ev.ttft_ms:.0f}ms, Total {ev.total_ms:.0f}ms)"
                )

    pipeline = PipelineManager(
        audio_capture=capture,
        vad=vad,
        asr=asr,
        translator=translator,
        source_lang=settings.translation.source_lang,
        target_lang=settings.translation.target_lang,
        context_window=settings.translation.context_window,
        translation_enabled=(not args.no_translate and settings.translation.enabled),
        skip_same_language=settings.translation.skip_same_language,
        on_event=on_event,
    )

    print("Starting real-time capture... Press Ctrl+C to stop.")
    pipeline.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
