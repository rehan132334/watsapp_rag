from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class ModelCatalog:
    primary: str = "openai/gpt-oss-120b"
    fallback_1: str = "openai/gpt-oss-20b"
    fallback_2: str = "qwen/qwen3.8-27b"
    prompt_guard: str = "meta-llama/llama-prompt-guard-2-86m"


@dataclass(frozen=True)
class Settings:
    pinecone_index: str = os.getenv("PINECONE_INDEX", "watsapp-rag")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    rerank_model: str = os.getenv("RERANK_MODEL", "pinecone-rerank-v0")
    semantic_cache_threshold: float = float(
        os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.90")
    )
    rerank_threshold: float = float(os.getenv("RERANK_THRESHOLD", "0.15"))
    dense_candidate_count: int = int(os.getenv("DENSE_CANDIDATE_COUNT", "40"))
    rerank_candidate_count: int = int(
        os.getenv("RERANK_CANDIDATE_COUNT", "16")
    )
    final_context_count: int = int(os.getenv("FINAL_CONTEXT_COUNT", "5"))
    max_retries: int = int(os.getenv("MODEL_MAX_RETRIES", "3"))
    database_path: Path = PROJECT_ROOT / "conversation_service" / "data" / "conversations.sqlite3"


MODELS = ModelCatalog()
SETTINGS = Settings()
