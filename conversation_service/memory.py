from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Message:
    role: str
    content: str


class ConversationMemory:
    def __init__(self, database_path: Path):
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_sessions (
                session_id TEXT PRIMARY KEY,
                summary TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_session ON conversation_messages(session_id, id)"
        )
        return connection

    def add_messages(self, session_id: str, messages: Iterable[Message]) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO conversation_sessions(session_id) VALUES (?)",
                (session_id,),
            )
            connection.executemany(
                """
                INSERT INTO conversation_messages(session_id, role, content)
                VALUES (?, ?, ?)
                """,
                [(session_id, message.role, message.content) for message in messages],
            )

    def get_context(self, session_id: str) -> tuple[str, list[Message]]:
        with self._connect() as connection:
            summary_row = connection.execute(
                "SELECT summary FROM conversation_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            summary = summary_row[0] if summary_row else ""

            rows = connection.execute(
                """
                SELECT role, content
                FROM conversation_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT 5
                """,
                (session_id,),
            ).fetchall()

        recent = [Message(role=row[0], content=row[1]) for row in reversed(rows)]
        return summary, recent

    def get_message_count(self, session_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM conversation_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row[0] if row else 0)

    def update_summary(self, session_id: str, summary: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversation_sessions(session_id, summary)
                VALUES (?, ?)
                ON CONFLICT(session_id)
                DO UPDATE SET summary = excluded.summary,
                              updated_at = CURRENT_TIMESTAMP
                """,
                (session_id, summary),
            )

    def export_session(self, session_id: str) -> str:
        summary, recent = self.get_context(session_id)
        payload = {
            "session_id": session_id,
            "summary": summary,
            "recent_messages": [
                {"role": message.role, "content": message.content}
                for message in recent
            ],
        }
        return json.dumps(payload, ensure_ascii=False)
