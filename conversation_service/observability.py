from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENT_DATABASE = PROJECT_ROOT / "conversation_service" / "data" / "observability.sqlite3"
_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    EVENT_DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(EVENT_DATABASE, timeout=30)
    connection.execute("PRAGMA journal_mode=WAL;")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            stage TEXT NOT NULL,
            status TEXT NOT NULL,
            details TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_events_created ON events(created_at DESC)"
    )
    return connection


def log_event(session_id: str, stage: str, status: str, details: dict[str, Any] | None = None) -> str:
    event_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(details or {}, ensure_ascii=False)

    with _lock:
        with _connect() as connection:
            connection.execute(
                """
                INSERT INTO events(event_id, session_id, stage, status, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event_id, session_id, stage, status, payload, created_at),
            )
    return event_id


def get_events(limit: int = 200, session_id: str | None = None) -> list[dict[str, Any]]:
    with _lock:
        with _connect() as connection:
            if session_id:
                rows = connection.execute(
                    """
                    SELECT event_id, session_id, stage, status, details, created_at
                    FROM events WHERE session_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT event_id, session_id, stage, status, details, created_at
                    FROM events
                    ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

    events: list[dict[str, Any]] = []
    for event_id, event_session, stage, status, details, created_at in rows:
        events.append({
            "event_id": event_id,
            "session_id": event_session,
            "stage": stage,
            "status": status,
            "details": json.loads(details),
            "created_at": created_at,
        })
    return events
