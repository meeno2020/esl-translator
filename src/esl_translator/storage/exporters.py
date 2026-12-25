"""Transcript exporters for TXT, SRT, VTT, and JSON formats."""

from __future__ import annotations

import json
import time
from pathlib import Path

from esl_translator.storage.database import SessionRecord, UtteranceRecord


def _fmt_clock(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


def _fmt_srt_time(seconds: float) -> str:
    sec = max(0.0, seconds)
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    secs = int(sec % 60)
    millis = int(round((sec - int(sec)) * 1000))
    if millis >= 1000:
        millis = 999
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    return _fmt_srt_time(seconds).replace(",", ".")


def _compute_cue_bounds(
    utterances: list[UtteranceRecord],
    session_start: float,
) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for i, u in enumerate(utterances):
        start = max(0.0, u.timestamp - session_start)
        if i + 1 < len(utterances):
            next_start = max(start + 0.5, utterances[i + 1].timestamp - session_start)
            end = min(next_start, start + 5.0)
        else:
            end = start + 3.5
        bounds.append((start, end))
    return bounds


def render_txt(session: SessionRecord, utterances: list[UtteranceRecord]) -> str:
    lines = [
        f"# {session.title}",
        f"# 开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(session.started_at))}",
        f"# ASR: {session.asr_engine} | 翻译: {session.provider}",
        "",
    ]
    for u in utterances:
        lines.append(f"[{_fmt_clock(u.timestamp)}] {u.source_text}")
        if u.translated_text and u.translated_text != u.source_text:
            lines.append(f"  -> {u.translated_text}")
    return "\n".join(lines).strip() + "\n"


def render_srt(session: SessionRecord, utterances: list[UtteranceRecord]) -> str:
    bounds = _compute_cue_bounds(utterances, session.started_at)
    blocks: list[str] = []
    for idx, (u, (start, end)) in enumerate(zip(utterances, bounds), start=1):
        body = [u.source_text]
        if u.translated_text and u.translated_text != u.source_text:
            body.append(u.translated_text)
        blocks.append(f"{idx}\n{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}\n" + "\n".join(body))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_vtt(session: SessionRecord, utterances: list[UtteranceRecord]) -> str:
    bounds = _compute_cue_bounds(utterances, session.started_at)
    blocks = ["WEBVTT"]
    for u, (start, end) in zip(utterances, bounds):
        body = [u.source_text]
        if u.translated_text and u.translated_text != u.source_text:
            body.append(u.translated_text)
        blocks.append(f"{_fmt_vtt_time(start)} --> {_fmt_vtt_time(end)}\n" + "\n".join(body))
    return "\n\n".join(blocks) + "\n"


def render_json(session: SessionRecord, utterances: list[UtteranceRecord]) -> str:
    payload = {
        "session": {
            "id": session.id,
            "title": session.title,
            "started_at": session.started_at,
            "ended_at": session.ended_at,
            "asr_engine": session.asr_engine,
            "provider": session.provider,
            "source_lang": session.source_lang,
            "target_lang": session.target_lang,
        },
        "utterances": [
            {
                "seq": u.seq,
                "timestamp": u.timestamp,
                "clock": _fmt_clock(u.timestamp),
                "language": u.language,
                "source_text": u.source_text,
                "translated_text": u.translated_text,
                "asr_ms": round(u.asr_ms, 1),
                "total_ms": round(u.total_ms, 1),
            }
            for u in utterances
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def export_session(
    session: SessionRecord,
    utterances: list[UtteranceRecord],
    output_path: Path | str,
    fmt: str | None = None,
) -> Path:
    """Export a session's utterances to TXT, SRT, VTT, or JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_fmt = (fmt or target.suffix.lstrip(".")).lower()

    if resolved_fmt == "txt":
        content = render_txt(session, utterances)
    elif resolved_fmt == "srt":
        content = render_srt(session, utterances)
    elif resolved_fmt == "vtt":
        content = render_vtt(session, utterances)
    elif resolved_fmt == "json":
        content = render_json(session, utterances)
    else:
        raise ValueError(f"Unsupported export format: '{resolved_fmt}' (expected txt/srt/vtt/json)")

    target.write_text(content, encoding="utf-8")
    return target
