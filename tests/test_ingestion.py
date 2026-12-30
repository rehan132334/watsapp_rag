from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from conversation_service import ingestion


class FakeEmbeddings:
    def __init__(self):
        self.document_batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(texts)
        return [[float(index), 1.0] for index, _ in enumerate(texts)]


def test_recursive_splitter_limits_chunk_size_and_overlaps() -> None:
    text = " ".join(f"phrase{index:03d}" for index in range(100))
    splitter = ingestion.create_splitter(chunk_size=80, chunk_overlap=20)
    chunks = splitter.split_documents([Document(page_content=text, metadata={"page": 0})])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 80 for chunk in chunks)
    first_end = chunks[0].metadata["start_index"] + len(chunks[0].page_content)
    assert chunks[1].metadata["start_index"] < first_end


def test_real_progression_page_keeps_stage_labels_with_descriptions() -> None:
    documents_dir = Path(__file__).resolve().parents[1] / "documents"
    pdf_path = next(documents_dir.glob("*Part 1*.pdf"))
    page = ingestion.PyPDFLoader(str(pdf_path)).load()[6]
    chunks = ingestion.create_splitter().split_documents([page])
    chunk_text = [chunk.page_content for chunk in chunks]

    assert any("Early Stage" in text and "localized weakness" in text for text in chunk_text)
    assert any("Middle Stage" in text and "Widespread weakness" in text for text in chunk_text)
    assert any("Late & End Stage" in text and "respiratory muscle weakness" in text for text in chunk_text)


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (50, -1), (50, 50)],
)
def test_invalid_chunk_configuration_is_rejected(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        ingestion.create_splitter(chunk_size, overlap)


def test_prepared_vectors_use_one_based_pdf_page_and_stable_ids(tmp_path: Path) -> None:
    pdf_path = tmp_path / "clinical.pdf"
    pages = [Document(page_content="ALS stages and symptoms " * 20, metadata={"page": 0})]
    embeddings = FakeEmbeddings()
    splitter = ingestion.create_splitter(chunk_size=80, chunk_overlap=20)

    first = ingestion.prepare_vectors(pdf_path, pages, embeddings, splitter)
    second = ingestion.prepare_vectors(pdf_path, pages, embeddings, splitter)

    assert first
    assert first[0]["metadata"]["page"] == 1
    assert first[0]["metadata"]["file_name"] == "clinical.pdf"
    assert [item["id"] for item in first] == [item["id"] for item in second]


def test_ingestion_replaces_only_the_current_pdf_and_batches_upserts(
    monkeypatch, tmp_path: Path
) -> None:
    pdf_path = tmp_path / "clinical.pdf"
    pages = [Document(page_content="ALS symptoms " * 15, metadata={"page": 0})]
    monkeypatch.setattr(
        ingestion,
        "PyPDFLoader",
        lambda path: SimpleNamespace(load=lambda: pages),
    )
    index = Mock()
    embeddings = FakeEmbeddings()

    count = ingestion.ingest_pdf(
        index,
        embeddings,
        pdf_path,
        ingestion.create_splitter(chunk_size=40, chunk_overlap=10),
        batch_size=1,
    )

    assert count > 1
    index.delete.assert_called_once_with(filter={"file_name": {"$eq": "clinical.pdf"}})
    assert index.upsert.call_count == count
    assert all(call.kwargs["vectors"] for call in index.upsert.call_args_list)


def test_embedding_failure_does_not_delete_existing_source_vectors(
    monkeypatch, tmp_path: Path
) -> None:
    pages = [Document(page_content="ALS symptoms " * 15, metadata={"page": 0})]
    monkeypatch.setattr(
        ingestion,
        "PyPDFLoader",
        lambda path: SimpleNamespace(load=lambda: pages),
    )
    embeddings = Mock()
    embeddings.embed_documents.side_effect = RuntimeError("embedding failed")
    index = Mock()

    with pytest.raises(RuntimeError, match="embedding failed"):
        ingestion.ingest_pdf(
            index,
            embeddings,
            tmp_path / "clinical.pdf",
            ingestion.create_splitter(),
        )

    index.delete.assert_not_called()


def test_empty_pdf_does_not_delete_existing_vectors(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        ingestion,
        "PyPDFLoader",
        lambda path: SimpleNamespace(
            load=lambda: [Document(page_content="  ", metadata={"page": 0})]
        ),
    )
    index = Mock()
    count = ingestion.ingest_pdf(
        index,
        FakeEmbeddings(),
        tmp_path / "empty.pdf",
        ingestion.create_splitter(),
    )
    assert count == 0
    index.delete.assert_not_called()