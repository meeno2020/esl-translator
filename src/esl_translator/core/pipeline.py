"""Core real-time translation pipeline: Audio -> VAD -> ASR -> (Async Thread) Streaming Translator."""

from __future__ import annotations

import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from loguru import logger

from esl_translator.asr.base import ASREngine
from esl_translator.audio.base import AudioCaptureBackend
from esl_translator.translate.base import TranslatorBackend
from esl_translator.vad.silero import SileroVAD, SpeechSegment


@dataclass
class SubtitleEvent:
    """Represents a single utterance and its streaming ASR / translation update."""

    utterance_id: int
    source_text: str
    translated_text: str = ""
    language: str = ""
    is_partial: bool = False
    is_final: bool = False
    skipped_translation: bool = False
    asr_ms: float = 0.0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    error: str = ""


@dataclass(frozen=True)
class _TranslationJob:
    utterance_id: int
    source_text: str
    language: str
    asr_ms: float
    t_start: float
    is_draft: bool = False


EventCallback = Callable[[SubtitleEvent], None]
StatusCallback = Callable[[str], None]


_HALLUCINATION_EXACT = {
    "请不吝点赞",
    "请不吝点赞订阅",
    "请不吝点赞订阅转发",
    "请不吝点赞订阅转发打赏",
    "请不吝点赞订阅转发打赏支持明镜与点点栏目",
    "点赞订阅",
    "感谢观看",
    "谢谢观看",
    "谢谢大家观看",
    "感谢收看",
    "优优独播剧场",
    "中文字幕",
    "未经作者授权禁止转载",
    "thankyouforwatching",
    "thanksforwatching",
    "pleasesubscribe",
    "likeandsubscribe",
    "subtitlesbyamaraorg",
    "amaraorg",
}

_HALLUCINATION_SUBSTRINGS = (
    "请不吝点赞",
    "转发打赏支持",
    "明镜与点点栏目",
    "由amara",
    "amara.org",
    "优优独播剧场",
    "字幕由",
    "字幕制作",
    "subtitles by",
    "captioned by",
    "transcribed by",
)

_PUNCT_SPACE_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def is_asr_hallucination(text: str) -> bool:
    """Detect classic Whisper silence/YouTube-dataset hallucination artifacts."""
    cleaned = text.strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    for sub in _HALLUCINATION_SUBSTRINGS:
        if sub in lowered:
            return True
    norm = _PUNCT_SPACE_RE.sub("", lowered)
    if norm in _HALLUCINATION_EXACT:
        return True
    return False


def is_same_language(text: str, detected_lang: str, target_lang: str) -> bool:
    """Return True if the utterance is already in the target language."""
    norm_target = target_lang.strip().lower()
    norm_det = detected_lang.strip().lower().strip("<|>")

    target_is_zh = norm_target in {"zh", "zh-cn", "zh-tw", "chinese", "中文", "简体中文", "繁体中文"}
    target_is_en = norm_target in {"en", "english", "英文", "英语"}

    if target_is_zh:
        if norm_det in {"zh", "yue"}:
            return True
        # Heuristic fallback: majority CJK characters
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        alpha = sum(1 for ch in text if ch.isascii() and ch.isalpha())
        if cjk > 0 and cjk >= alpha:
            return True
    elif target_is_en:
        if norm_det == "en":
            return True
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        alpha = sum(1 for ch in text if ch.isascii() and ch.isalpha())
        if alpha > 0 and cjk == 0:
            return True

    return False


class PipelineManager:
    """Decoupled multi-stage pipeline so translation latency/errors never stall ASR."""

    def __init__(
        self,
        audio_capture: AudioCaptureBackend,
        vad: SileroVAD,
        asr: ASREngine,
        translator: TranslatorBackend | None = None,
        source_lang: str = "auto",
        target_lang: str = "中文",
        context_window: int = 3,
        translation_enabled: bool = True,
        skip_same_language: bool = True,
        on_event: EventCallback | None = None,
        on_status: StatusCallback | None = None,
    ) -> None:
        self._audio = audio_capture
        self._vad = vad
        self._asr = asr
        self._translator = translator
        self._source_lang = source_lang
        self._target_lang = target_lang
        self._context_window = max(0, context_window)
        self._translation_enabled = translation_enabled
        self._skip_same_language = skip_same_language
        self._on_event = on_event
        self._on_status = on_status

        # Small bounded queues enforce real-time sync under load
        self._audio_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=120)
        self._segment_queue: queue.Queue[SpeechSegment | None] = queue.Queue(maxsize=4)
        self._partial_lock = threading.Lock()
        self._latest_partial: SpeechSegment | None = None
        self._asr_wake = threading.Event()
        self._translate_queue: queue.Queue[_TranslationJob | None] = queue.Queue(maxsize=12)
        self._draft_lock = threading.Lock()
        self._latest_draft_job: _TranslationJob | None = None
        self._translate_wake = threading.Event()
        self._last_draft_len: int = 0
        self._context: deque[tuple[str, str]] = deque(maxlen=max(1, self._context_window))

        self._stop_event = threading.Event()
        self._asr_lock = threading.Lock()
        self._vad_thread: threading.Thread | None = None
        self._asr_thread: threading.Thread | None = None
        self._translate_thread: threading.Thread | None = None
        self._utterance_seq = 0
        self._active_partial_uid: int | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def set_translation_enabled(self, enabled: bool) -> None:
        self._translation_enabled = enabled
        self._emit_status("翻译已开启" if enabled else "纯听写模式（已关闭翻译）")

    def switch_asr(self, new_asr: ASREngine) -> None:
        """Hot-swap ASR engine safely without restarting audio capture."""
        self._emit_status(f"正在切换 ASR 引擎 -> {new_asr.name} ...")
        with self._asr_lock:
            old_asr = self._asr
            if old_asr.is_loaded:
                old_asr.unload()
            if not new_asr.is_loaded:
                new_asr.load()
            self._asr = new_asr
        self._emit_status(f"已切换至 {new_asr.name}，正在监听...")

    def transcribe_once(self, samples: np.ndarray, sample_rate: int = 16000):
        """Thread-safe one-shot ASR transcription reusing the loaded engine (used by PTT)."""
        with self._asr_lock:
            if not self._asr.is_loaded:
                self._asr.load()
            return self._asr.transcribe(samples, sample_rate=sample_rate, is_partial=False)

    def _emit_status(self, message: str) -> None:
        logger.info("[Pipeline] {}", message)
        if self._on_status is not None:
            try:
                self._on_status(message)
            except Exception as exc:
                logger.debug("Status callback error: {}", exc)

    def _emit_event(self, event: SubtitleEvent) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception as exc:
                logger.exception("Subtitle event callback error: {}", exc)

    def start(self) -> None:
        if self._running:
            return
        self._emit_status("正在加载 ASR 模型...")
        if not self._asr.is_loaded:
            self._asr.load()

        self._stop_event.clear()
        self._asr_wake.clear()
        self._translate_wake.clear()
        self._active_partial_uid = None
        self._last_draft_len = 0
        with self._partial_lock:
            self._latest_partial = None
        with self._draft_lock:
            self._latest_draft_job = None
        self._vad.reset()

        self._vad_thread = threading.Thread(
            target=self._vad_worker, name="esl-vad-worker", daemon=True
        )
        self._asr_thread = threading.Thread(
            target=self._asr_worker, name="esl-asr-worker", daemon=True
        )
        self._translate_thread = threading.Thread(
            target=self._translate_worker, name="esl-translate-worker", daemon=True
        )
        self._vad_thread.start()
        self._asr_thread.start()
        self._translate_thread.start()

        self._audio.start(self._on_audio_chunk)
        self._running = True
        self._emit_status("正在监听系统声音...")

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._emit_status("正在停止监听...")
        self._stop_event.set()
        self._audio.stop()

        for q in (self._audio_queue, self._segment_queue, self._translate_queue):
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        self._asr_wake.set()
        self._translate_wake.set()

        for thread_attr in ("_vad_thread", "_asr_thread", "_translate_thread"):
            t = getattr(self, thread_attr)
            if t is not None:
                t.join(timeout=2.0)
                setattr(self, thread_attr, None)

        self._emit_status("已停止")

    def _on_audio_chunk(self, chunk: np.ndarray) -> None:
        if self._stop_event.is_set():
            return
        self._put_drop_oldest(self._audio_queue, chunk)

    @staticmethod
    def _put_drop_oldest(q: queue.Queue, item) -> None:
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    def _vad_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if chunk is None:
                break
            try:
                segments = self._vad.accept_waveform(chunk)
                for seg in segments:
                    if seg.is_partial:
                        with self._partial_lock:
                            self._latest_partial = seg
                        self._asr_wake.set()
                    else:
                        with self._partial_lock:
                            self._latest_partial = None
                        self._put_drop_oldest(self._segment_queue, seg)
                        self._asr_wake.set()
            except Exception as exc:
                logger.exception("VAD processing error: {}", exc)

        try:
            for seg in self._vad.flush():
                self._put_drop_oldest(self._segment_queue, seg)
                self._asr_wake.set()
        except Exception as exc:
            logger.debug("VAD flush error: {}", exc)

        self._put_drop_oldest(self._segment_queue, None)
        self._asr_wake.set()

    def _asr_worker(self) -> None:
        """Dedicated ASR thread: prioritizes final segments and processes latest partial snapshot."""
        while True:
            segment: SpeechSegment | None = None
            got_final = False
            try:
                segment = self._segment_queue.get_nowait()
                got_final = True
            except queue.Empty:
                with self._partial_lock:
                    if self._latest_partial is not None:
                        segment = self._latest_partial
                        self._latest_partial = None

            if not got_final and segment is None:
                if self._stop_event.is_set():
                    break
                self._asr_wake.wait(timeout=0.1)
                self._asr_wake.clear()
                continue

            if got_final and segment is None:
                break
            assert segment is not None

            # Skip near-silent segments before hitting ASR to prevent Whisper silence hallucinations
            if segment.samples.size == 0 or float(np.sqrt(np.mean(segment.samples * segment.samples))) < 0.0025:
                continue

            t_start = time.perf_counter()
            try:
                with self._asr_lock:
                    asr_res = self._asr.transcribe(
                        segment.samples,
                        sample_rate=segment.sample_rate,
                        is_partial=segment.is_partial,
                    )
            except Exception as exc:
                logger.exception("ASR transcription error: {}", exc)
                continue

            if not asr_res.text or is_asr_hallucination(asr_res.text):
                if asr_res.text:
                    logger.debug("Filtered ASR hallucination: {}", asr_res.text)
                continue

            if segment.is_partial:
                if self._active_partial_uid is None:
                    self._utterance_seq += 1
                    self._active_partial_uid = self._utterance_seq
                    self._last_draft_len = 0
                uid = self._active_partial_uid
                self._emit_event(
                    SubtitleEvent(
                        utterance_id=uid,
                        source_text=asr_res.text,
                        translated_text="",
                        language=asr_res.language,
                        is_partial=True,
                        is_final=False,
                        asr_ms=asr_res.latency_ms,
                        total_ms=(time.perf_counter() - t_start) * 1000,
                    )
                )
                # Trigger live draft translation while speaking so Chinese appears in ~1-1.5s
                if (
                    self._translator is not None
                    and self._translation_enabled
                    and len(asr_res.text) - self._last_draft_len >= 14
                    and not (
                        self._skip_same_language
                        and is_same_language(asr_res.text, asr_res.language, self._target_lang)
                    )
                ):
                    self._last_draft_len = len(asr_res.text)
                    with self._draft_lock:
                        self._latest_draft_job = _TranslationJob(
                            utterance_id=uid,
                            source_text=asr_res.text,
                            language=asr_res.language,
                            asr_ms=asr_res.latency_ms,
                            t_start=t_start,
                            is_draft=True,
                        )
                    self._translate_wake.set()
                continue

            # Final ASR segment: reuse active partial utterance_id for smooth in-place update
            if self._active_partial_uid is not None:
                uid = self._active_partial_uid
                self._active_partial_uid = None
                self._last_draft_len = 0
            else:
                self._utterance_seq += 1
                uid = self._utterance_seq

            # Cancel any stale draft for this utterance now that final text is ready
            with self._draft_lock:
                if self._latest_draft_job is not None and self._latest_draft_job.utterance_id == uid:
                    self._latest_draft_job = None

            should_translate = (
                self._translator is not None and self._translation_enabled
            )
            skipped_same = False
            if should_translate and self._skip_same_language:
                if is_same_language(asr_res.text, asr_res.language, self._target_lang):
                    should_translate = False
                    skipped_same = True

            self._emit_event(
                SubtitleEvent(
                    utterance_id=uid,
                    source_text=asr_res.text,
                    translated_text="",
                    language=asr_res.language,
                    is_partial=False,
                    is_final=(not should_translate),
                    skipped_translation=skipped_same,
                    asr_ms=asr_res.latency_ms,
                    total_ms=(time.perf_counter() - t_start) * 1000,
                )
            )

            if should_translate:
                self._put_drop_oldest(
                    self._translate_queue,
                    _TranslationJob(
                        utterance_id=uid,
                        source_text=asr_res.text,
                        language=asr_res.language,
                        asr_ms=asr_res.latency_ms,
                        t_start=t_start,
                        is_draft=False,
                    ),
                )
                self._translate_wake.set()

        self._put_drop_oldest(self._translate_queue, None)
        self._translate_wake.set()

    def _translate_worker(self) -> None:
        """Dedicated translation thread: prioritizes final utterances and streams live drafts."""
        while True:
            job: _TranslationJob | None = None
            got_final = False
            try:
                job = self._translate_queue.get_nowait()
                got_final = True
            except queue.Empty:
                with self._draft_lock:
                    if self._latest_draft_job is not None:
                        job = self._latest_draft_job
                        self._latest_draft_job = None

            if not got_final and job is None:
                if self._stop_event.is_set():
                    break
                self._translate_wake.wait(timeout=0.1)
                self._translate_wake.clear()
                continue

            if got_final and job is None:
                break
            assert job is not None
            if self._translator is None or not self._translation_enabled:
                continue
            self._run_streaming_translation(job)

    def _run_streaming_translation(self, job: _TranslationJob) -> None:
        assert self._translator is not None
        context_list = list(self._context) if self._context_window > 0 else None
        acc: list[str] = []
        ttft_ms = 0.0
        t_tr_start = time.perf_counter()

        try:
            for delta in self._translator.translate_stream(
                job.source_text,
                source_lang=self._source_lang,
                target_lang=self._target_lang,
                context=context_list,
            ):
                if self._stop_event.is_set():
                    break
                # Abort draft immediately if a final utterance is waiting
                if job.is_draft and not self._translate_queue.empty():
                    return
                if ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t_tr_start) * 1000
                acc.append(delta)
                self._emit_event(
                    SubtitleEvent(
                        utterance_id=job.utterance_id,
                        source_text=job.source_text,
                        translated_text="".join(acc),
                        language=job.language,
                        is_partial=job.is_draft,
                        is_final=False,
                        asr_ms=job.asr_ms,
                        ttft_ms=ttft_ms,
                        total_ms=(time.perf_counter() - job.t_start) * 1000,
                    )
                )

            final_translation = "".join(acc).strip()
            if job.is_draft:
                return

            if final_translation and self._context_window > 0:
                self._context.append((job.source_text, final_translation))

            self._emit_event(
                SubtitleEvent(
                    utterance_id=job.utterance_id,
                    source_text=job.source_text,
                    translated_text=final_translation,
                    language=job.language,
                    is_partial=False,
                    is_final=True,
                    asr_ms=job.asr_ms,
                    ttft_ms=ttft_ms,
                    total_ms=(time.perf_counter() - job.t_start) * 1000,
                )
            )
        except Exception as exc:
            if job.is_draft:
                return
            logger.warning("Translation failed for utterance #{}: {}", job.utterance_id, exc)
            self._emit_event(
                SubtitleEvent(
                    utterance_id=job.utterance_id,
                    source_text=job.source_text,
                    translated_text="".join(acc).strip(),
                    language=job.language,
                    is_partial=False,
                    is_final=True,
                    asr_ms=job.asr_ms,
                    ttft_ms=ttft_ms,
                    total_ms=(time.perf_counter() - job.t_start) * 1000,
                    error=str(exc),
                )
            )
