from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .query_normalization import normalize_query


CACHE_TTL_SECONDS = 2 * 60 * 60


@dataclass(frozen=True)
class CacheHit:
    answer: str
    sources: list[str]
    similarity: float


class SemanticCache:
    def __init__(
        self,
        database_path: Path,
        embedding_model: object,
        threshold: float = 0.90,
        ttl_seconds: int = CACHE_TTL_SECONDS,
    ):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero")
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path = database_path
        self.embedding_model = embedding_model
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        with self._connect() as connection:
            self._purge_expired(connection)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                query_embedding TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        return connection

    @staticmethod
    def _normalize(vector: Iterable[float]) -> np.ndarray:
        array = np.asarray(list(vector), dtype=np.float32)
        norm = float(np.linalg.norm(array))
        return array / norm if norm else array

    def _purge_expired(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            "DELETE FROM semantic_cache WHERE created_at <= datetime('now', ?)",
            (f"-{self.ttl_seconds} seconds",),
        )

    def find(self, query: str) -> CacheHit | None:
        normalized_query = normalize_query(query)
        query_vector = self._normalize(
            self.embedding_model.embed_query(normalized_query)
        )
        with self._connect() as connection:
            self._purge_expired(connection)
            rows = connection.execute(
                "SELECT query_embedding, answer, sources FROM semantic_cache"
            ).fetchall()

        best_similarity = -1.0
        best_answer = ""
        best_sources: list[str] = []

        for embedding_json, answer, sources_json in rows:
            import json

            cached_vector = self._normalize(json.loads(embedding_json))
            similarity = float(np.dot(query_vector, cached_vector))
            if similarity > best_similarity:
                best_similarity = similarity
                best_answer = answer
                best_sources = json.loads(sources_json)

        if best_similarity >= self.threshold:
            return CacheHit(
                answer=best_answer,
                sources=best_sources,
                similarity=best_similarity,
            )
        return None

    def add(self, query: str, answer: str, sources: Iterable[str]) -> None:
        import json

        vector = self.embedding_model.embed_query(normalize_query(query))
        with self._connect() as connection:
            self._purge_expired(connection)
            connection.execute(
                """
                INSERT INTO semantic_cache(query, query_embedding, answer, sources)
                VALUES (?, ?, ?, ?)
                """,
                (
                    query,
                    json.dumps(vector),
                    answer,
                    json.dumps(list(sources)),
                ),
            )

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM semantic_cache")
