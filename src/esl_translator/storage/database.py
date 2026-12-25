"""SQLite transcript persistence with FTS5 search index."""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SessionRecord:
    id: int
    title: str
    started_at: float
    ended_at: float | None
    asr_engine: str
    provider: str
    source_lang: str
    target_lang: str
    utterance_count: int = 0


@dataclass(frozen=True)
class UtteranceRecord:
    id: int
    session_id: int
    seq: int
    timestamp: float
    source_text: str
    translated_text: str
    language: str
    asr_ms: float
    total_ms: float


class TranscriptRepository:
    """Thread-safe SQLite store for real-time bilingual transcripts."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    asr_engine TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT '',
                    source_lang TEXT NOT NULL DEFAULT 'auto',
                    target_lang TEXT NOT NULL DEFAULT '中文'
                );

                CREATE TABLE IF NOT EXISTS utterances (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL,
                    timestamp REAL NOT NULL,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL DEFAULT '',
                    language TEXT NOT NULL DEFAULT '',
                    asr_ms REAL NOT NULL DEFAULT 0.0,
                    total_ms REAL NOT NULL DEFAULT 0.0
                );

                CREATE INDEX IF NOT EXISTS idx_utterances_session_seq
                    ON utterances(session_id, seq);

                CREATE VIRTUAL TABLE IF NOT EXISTS utterances_fts USING fts5(
                    source_text,
                    translated_text,
                    content='utterances',
                    content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS utterances_ai AFTER INSERT ON utterances BEGIN
                    INSERT INTO utterances_fts(rowid, source_text, translated_text)
                    VALUES (new.id, new.source_text, new.translated_text);
                END;

                CREATE TRIGGER IF NOT EXISTS utterances_au AFTER UPDATE ON utterances BEGIN
                    INSERT INTO utterances_fts(utterances_fts, rowid, source_text, translated_text)
                    VALUES ('delete', old.id, old.source_text, old.translated_text);
                    INSERT INTO utterances_fts(rowid, source_text, translated_text)
                    VALUES (new.id, new.source_text, new.translated_text);
                END;

                CREATE TRIGGER IF NOT EXISTS utterances_ad AFTER DELETE ON utterances BEGIN
                    INSERT INTO utterances_fts(utterances_fts, rowid, source_text, translated_text)
                    VALUES ('delete', old.id, old.source_text, old.translated_text);
                END;
                """
            )
            self._conn.commit()

    def create_session(
        self,
        title: str = "",
        asr_engine: str = "",
        provider: str = "",
        source_lang: str = "auto",
        target_lang: str = "中文",
        started_at: float | None = None,
    ) -> int:
        ts = started_at if started_at is not None else time.time()
        session_title = title.strip() or time.strftime("会话 %Y-%m-%d %H:%M:%S", time.localtime(ts))
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO sessions (title, started_at, asr_engine, provider, source_lang, target_lang)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_title, ts, asr_engine, provider, source_lang, target_lang),
            )
            self._conn.commit()
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def end_session(self, session_id: int, ended_at: float | None = None) -> None:
        ts = ended_at if ended_at is not None else time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at = ? WHERE id = ?",
                (ts, session_id),
            )
            self._conn.commit()

    def add_utterance(
        self,
        session_id: int,
        seq: int,
        source_text: str,
        translated_text: str = "",
        language: str = "",
        asr_ms: float = 0.0,
        total_ms: float = 0.0,
        timestamp: float | None = None,
    ) -> int:
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO utterances
                    (session_id, seq, timestamp, source_text, translated_text, language, asr_ms, total_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, seq, ts, source_text, translated_text, language, asr_ms, total_ms),
            )
            self._conn.commit()
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def get_session(self, session_id: int) -> SessionRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT s.*, COUNT(u.id) AS utterance_count
                FROM sessions s
                LEFT JOIN utterances u ON u.session_id = s.id
                WHERE s.id = ?
                GROUP BY s.id
                """,
                (session_id,),
            ).fetchone()
            return self._row_to_session(row) if row else None

    def list_sessions(self, limit: int = 50) -> list[SessionRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*, COUNT(u.id) AS utterance_count
                FROM sessions s
                LEFT JOIN utterances u ON u.session_id = s.id
                GROUP BY s.id
                ORDER BY s.started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._row_to_session(r) for r in rows]

    def get_utterances(self, session_id: int) -> list[UtteranceRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM utterances
                WHERE session_id = ?
                ORDER BY seq ASC, id ASC
                """,
                (session_id,),
            ).fetchall()
            return [self._row_to_utterance(r) for r in rows]

    def search_utterances(self, query: str, limit: int = 50) -> list[UtteranceRecord]:
        cleaned = query.strip()
        if not cleaned:
            return []
        with self._lock:
            rows = []
            try:
                rows = self._conn.execute(
                    """
                    SELECT u.* FROM utterances u
                    JOIN utterances_fts fts ON fts.rowid = u.id
                    WHERE utterances_fts MATCH ?
                    ORDER BY u.timestamp DESC
                    LIMIT ?
                    """,
                    (cleaned, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []

            # Fallback to LIKE substring search (essential for Chinese characters & partial terms)
            if not rows:
                pattern = f"%{cleaned}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM utterances
                    WHERE source_text LIKE ? OR translated_text LIKE ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (pattern, pattern, limit),
                ).fetchall()
            return [self._row_to_utterance(r) for r in rows]

    def rename_session(self, session_id: int, new_title: str) -> None:
        cleaned = new_title.strip()
        if not cleaned:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET title = ? WHERE id = ?",
                (cleaned, session_id),
            )
            self._conn.commit()

    def delete_session(self, session_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            id=int(row["id"]),
            title=str(row["title"]),
            started_at=float(row["started_at"]),
            ended_at=float(row["ended_at"]) if row["ended_at"] is not None else None,
            asr_engine=str(row["asr_engine"]),
            provider=str(row["provider"]),
            source_lang=str(row["source_lang"]),
            target_lang=str(row["target_lang"]),
            utterance_count=int(row["utterance_count"]),
        )

    @staticmethod
    def _row_to_utterance(row: sqlite3.Row) -> UtteranceRecord:
        return UtteranceRecord(
            id=int(row["id"]),
            session_id=int(row["session_id"]),
            seq=int(row["seq"]),
            timestamp=float(row["timestamp"]),
            source_text=str(row["source_text"]),
            translated_text=str(row["translated_text"]),
            language=str(row["language"]),
            asr_ms=float(row["asr_ms"]),
            total_ms=float(row["total_ms"]),
        )
