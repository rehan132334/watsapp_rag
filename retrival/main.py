from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq
from pinecone import Pinecone
from rank_bm25 import BM25Okapi

from conversation_service.embedding_provider import LazyHuggingFaceEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

PINECONE_INDEX = os.getenv("PINECONE_INDEX", "watsapp-rag")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
RERANK_MODEL = os.getenv("RERANK_MODEL", "pinecone-rerank-v0")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
SYSTEM_PROMPT_FILE = PROJECT_ROOT / os.getenv(
    "SYSTEM_PROMPT_FILE", "retrival/system_prompt.txt"
)

DENSE_CANDIDATE_COUNT = int(os.getenv("DENSE_CANDIDATE_COUNT", "40"))
RERANK_CANDIDATE_COUNT = int(os.getenv("RERANK_CANDIDATE_COUNT", "16"))
FINAL_CONTEXT_COUNT = int(os.getenv("FINAL_CONTEXT_COUNT", "5"))
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.65"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.35"))


def require_environment(*names: str) -> None:
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            f"Missing environment variables: {', '.join(missing)}"
        )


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


def get_match_text(match: Any) -> str:
    metadata = getattr(match, "metadata", {}) or {}
    if isinstance(metadata, dict):
        return str(metadata.get("text", "")).strip()
    return ""


def hybrid_search(
    index: Any,
    embeddings: LazyHuggingFaceEmbeddings,
    query: str,
    dense_count: int,
) -> list[dict[str, Any]]:
    query_vector = embeddings.embed_query(query)
    response = index.query(
        vector=query_vector,
        top_k=dense_count,
        include_metadata=True,
    )

    dense_matches = list(getattr(response, "matches", []) or [])
    candidates: dict[str, dict[str, Any]] = {}
    dense_scores: dict[str, float] = {}

    for match in dense_matches:
        text = get_match_text(match)
        if not text:
            continue
        match_id = str(getattr(match, "id", ""))
        if not match_id:
            continue
        candidates[match_id] = {
            "id": match_id,
            "text": text,
            "metadata": getattr(match, "metadata", {}) or {},
        }
        dense_scores[match_id] = float(getattr(match, "score", 0.0) or 0.0)

    if not candidates:
        return []

    corpus = [candidates[key]["text"] for key in candidates]
    tokenized_corpus = [tokenize(text) for text in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(tokenize(query))

    bm25_scores_by_id = {
        key: float(score)
        for key, score in zip(candidates.keys(), bm25_scores)
    }

    dense_normalized = normalize(dense_scores)
    bm25_normalized = normalize(bm25_scores_by_id)

    for key, candidate in candidates.items():
        candidate["hybrid_score"] = (
            DENSE_WEIGHT * dense_normalized.get(key, 0.0)
            + BM25_WEIGHT * bm25_normalized.get(key, 0.0)
        )

    fused = sorted(
        candidates.values(),
        key=lambda candidate: candidate["hybrid_score"],
        reverse=True,
    )
    return fused[:RERANK_CANDIDATE_COUNT]


def rerank_candidates(
    pc: Pinecone,
    query: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not candidates:
        return []

    documents = [{"text": candidate["text"][:1400]} for candidate in candidates]
    reranked = pc.inference.rerank(
        model=RERANK_MODEL,
        query=query,
        documents=documents,
        rank_fields=["text"],
        return_documents=True,
        top_n=FINAL_CONTEXT_COUNT,
        parameters={"truncate": "END"},
    )

    reranked_candidates: list[dict[str, Any]] = []
    for result in reranked.data:
        index = int(result.index)
        if 0 <= index < len(candidates):
            candidate = candidates[index].copy()
            candidate["rerank_score"] = float(result.score)
            reranked_candidates.append(candidate)

    return reranked_candidates


def format_source(metadata: dict[str, Any], position: int) -> str:
    file_name = metadata.get("file_name") or metadata.get("source") or "unknown source"
    page = metadata.get("page")
    if page is not None:
        return f"[{position}] {file_name}, page {page}"
    return f"[{position}] {file_name}"


def build_context(reranked: list[dict[str, Any]]) -> tuple[str, list[str]]:
    blocks: list[str] = []
    sources: list[str] = []

    for position, candidate in enumerate(reranked, start=1):
        metadata = candidate.get("metadata", {})
        source = format_source(metadata, position)
        sources.append(source)
        blocks.append(f"{source}\n{candidate['text']}")

    return "\n\n".join(blocks), sources


def generate_answer(query: str, context: str) -> str:
    system_prompt = SYSTEM_PROMPT_FILE.read_text(encoding="utf-8")
    groq = Groq(api_key=os.environ["GROQ_API_KEY"])

    response = groq.chat.completions.create(
        model=GROQ_MODEL,
        temperature=float(os.getenv("GROQ_TEMPERATURE", "0.2")),
        max_completion_tokens=int(os.getenv("GROQ_MAX_TOKENS", "700")),
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Answer this question using the context below:\n\n"
                    f"Question: {query}\n\nContext:\n{context}"
                ),
            },
        ],
    )
    return response.choices[0].message.content or ""


def retrieve_and_answer(query: str) -> dict[str, Any]:
    require_environment("PINECONE_API_KEY", "GROQ_API_KEY")

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(PINECONE_INDEX)
    embeddings = LazyHuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
    )

    fused = hybrid_search(index, embeddings, query, DENSE_CANDIDATE_COUNT)
    reranked = rerank_candidates(pc, query, fused)
    context, sources = build_context(reranked)

    if not context:
        answer = (
            "I could not find relevant information in the stored documents."
        )
    else:
        answer = generate_answer(query, context)

    return {
        "answer": answer,
        "sources": sources,
        "reranked_results": reranked,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrieve and answer from Pinecone")
    parser.add_argument("--query", help="Single query to run without interactive mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.query:
        result = retrieve_and_answer(args.query)
        print(result["answer"])
        if result["sources"]:
            print("\nSources:")
            for source in result["sources"]:
                print(source)
        return

    print("ALS/MND RAG retrieval. Type 'exit' or 'quit' to stop.")
    while True:
        query = input("\nQuestion: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        result = retrieve_and_answer(query)
        print(f"\n{result['answer']}")
        if result["sources"]:
            print("\nSources:")
            for source in result["sources"]:
                print(source)


if __name__ == "__main__":
    main()
