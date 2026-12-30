from __future__ import annotations

import re
from typing import Any

from pinecone import Pinecone
from rank_bm25 import BM25Okapi

from .embedding_provider import EmbeddingProvider
from .query_normalization import normalize_query


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    low = min(scores.values())
    high = max(scores.values())
    span = high - low
    if span == 0:
        return {key: 1.0 for key in scores}
    return {key: (score - low) / span for key, score in scores.items()}


class HybridRetriever:
    def __init__(
        self,
        pc: Pinecone,
        index_name: str,
        embeddings: EmbeddingProvider,
        rerank_model: str,
        dense_candidate_count: int = 40,
        rerank_candidate_count: int = 16,
        final_context_count: int = 5,
        rerank_threshold: float = 0.15,
    ):
        self.pc = pc
        self.index = pc.Index(index_name)
        self.embeddings = embeddings
        self.rerank_model = rerank_model
        self.dense_candidate_count = dense_candidate_count
        self.rerank_candidate_count = rerank_candidate_count
        self.final_context_count = final_context_count
        self.rerank_threshold = rerank_threshold

    def retrieve(self, query: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        normalized_query = normalize_query(query)
        query_vector = self.embeddings.embed_query(normalized_query)
        response = self.index.query(
            vector=query_vector,
            top_k=self.dense_candidate_count,
            include_metadata=True,
        )

        candidates: dict[str, dict[str, Any]] = {}
        dense_scores: dict[str, float] = {}

        for match in list(getattr(response, "matches", []) or []):
            metadata = getattr(match, "metadata", {}) or {}
            text = str(metadata.get("text", "") if isinstance(metadata, dict) else "").strip()
            if not text:
                continue

            match_id = str(getattr(match, "id", ""))
            if not match_id:
                continue

            candidates[match_id] = {
                "id": match_id,
                "text": text,
                "metadata": metadata,
            }
            dense_scores[match_id] = float(getattr(match, "score", 0.0) or 0.0)

        if not candidates:
            return "", [], []

        bm25 = BM25Okapi([tokenize(candidate["text"]) for candidate in candidates.values()])
        bm25_scores = bm25.get_scores(tokenize(normalized_query))
        bm25_scores_by_id = {
            key: float(score)
            for key, score in zip(candidates.keys(), bm25_scores)
        }

        dense_normalized = normalize(dense_scores)
        bm25_normalized = normalize(bm25_scores_by_id)

        for key, candidate in candidates.items():
            candidate["hybrid_score"] = (
                0.65 * dense_normalized.get(key, 0.0)
                + 0.35 * bm25_normalized.get(key, 0.0)
            )

        fused = sorted(
            candidates.values(),
            key=lambda candidate: candidate["hybrid_score"],
            reverse=True,
        )[:self.rerank_candidate_count]

        reranked = self.pc.inference.rerank(
            model=self.rerank_model,
            query=query,
            documents=[{"text": candidate["text"][:1400]} for candidate in fused],
            rank_fields=["text"],
            return_documents=True,
            top_n=self.final_context_count,
            parameters={"truncate": "END"},
        )

        blocks: list[str] = []
        sources: list[str] = []
        accepted: list[dict[str, Any]] = []

        for position, result in enumerate(reranked.data, start=1):
            index = int(result.index)
            if index < 0 or index >= len(fused):
                continue

            score = float(result.score)
            if score < self.rerank_threshold:
                continue

            candidate = fused[index].copy()
            candidate["rerank_score"] = score
            accepted.append(candidate)

            metadata = candidate["metadata"]
            file_name = metadata.get("file_name") or metadata.get("source") or "unknown source"
            page = metadata.get("page")
            source = f"[{position}] {file_name}, page {page}" if page is not None else f"[{position}] {file_name}"
            sources.append(source)
            blocks.append(f"{source}\n{candidate['text']}")

        return "\n\n".join(blocks), sources, accepted
