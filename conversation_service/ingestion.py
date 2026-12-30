from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone

from .config import PROJECT_ROOT, SETTINGS
from .embedding_provider import LazyHuggingFaceEmbeddings
from .cache import SemanticCache


DOCUMENTS_DIR = PROJECT_ROOT / "documents"


def create_splitter(chunk_size: int = 1200, chunk_overlap: int = 250) -> RecursiveCharacterTextSplitter:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )


def prepare_vectors(
    pdf_path: Path,
    pages: list[Document],
    embeddings: Any,
    splitter: RecursiveCharacterTextSplitter,
) -> list[dict[str, Any]]:
    chunks = [chunk for chunk in splitter.split_documents(pages) if chunk.page_content.strip()]
    texts = [chunk.page_content.strip() for chunk in chunks]
    vectors = embeddings.embed_documents(texts)
    if len(vectors) != len(chunks):
        raise ValueError("Embedding provider returned a different number of vectors than chunks")

    prepared: list[dict[str, Any]] = []
    for chunk_index, (chunk, values) in enumerate(zip(chunks, vectors)):
        page_index = chunk.metadata.get("page")
        metadata: dict[str, Any] = {
            "source": str(pdf_path.resolve()),
            "file_name": pdf_path.name,
            "chunk_index": chunk_index,
            "text": chunk.page_content.strip(),
        }
        if page_index is not None:
            metadata["page"] = int(page_index) + 1
        if chunk.metadata.get("start_index") is not None:
            metadata["start_index"] = int(chunk.metadata["start_index"])

        stable_key = f"{pdf_path.name}:{chunk_index}:{metadata['text']}"
        vector_id = hashlib.sha256(stable_key.encode("utf-8")).hexdigest()
        prepared.append({"id": vector_id, "values": values, "metadata": metadata})

    return prepared


def ingest_pdf(
    index: Any,
    embeddings: Any,
    pdf_path: Path,
    splitter: RecursiveCharacterTextSplitter,
    batch_size: int = 100,
) -> int:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    pages = PyPDFLoader(str(pdf_path)).load()
    vectors = prepare_vectors(pdf_path, pages, embeddings, splitter)
    if not vectors:
        return 0

    index.delete(filter={"file_name": {"$eq": pdf_path.name}})
    for start in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[start : start + batch_size])
    return len(vectors)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recursively chunk and index RAG PDFs")
    parser.add_argument("pdfs", nargs="*", type=Path, help="PDF paths; defaults to documents/*.pdf")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=int(os.getenv("RAG_CHUNK_SIZE", "1200")),
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=int(os.getenv("RAG_CHUNK_OVERLAP", "250")),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args(argv)
    pdf_paths = args.pdfs or sorted(DOCUMENTS_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {DOCUMENTS_DIR}")

    if not os.getenv("PINECONE_API_KEY"):
        raise RuntimeError("Missing environment variable: PINECONE_API_KEY")

    splitter = create_splitter(args.chunk_size, args.chunk_overlap)
    index = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(SETTINGS.pinecone_index)
    embeddings = LazyHuggingFaceEmbeddings(model_name=SETTINGS.embedding_model)
    cache = SemanticCache(SETTINGS.database_path, embeddings)

    total = 0
    for pdf_path in pdf_paths:
        if not pdf_path.is_absolute():
            pdf_path = PROJECT_ROOT / pdf_path
        count = ingest_pdf(index, embeddings, pdf_path, splitter)
        total += count
        if count:
            cache.clear()
        print(f"{pdf_path.name}: replaced with {count} recursive chunks")
    print(f"Indexed {total} chunks from {len(pdf_paths)} PDF(s)")


if __name__ == "__main__":
    main()