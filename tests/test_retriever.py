"""Unit tests for Phase 4 two-stage retrieval and re-ranking."""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.embedder import Embedder, get_embedder
from backend.retriever import Retriever
from backend.schemas import Chunk
from backend.vectorstore import VectorStore


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """Load real embedder once for the test module."""
    return get_embedder()


@pytest.fixture()
def store(tmp_path: Path) -> VectorStore:
    """Create an isolated VectorStore in a temporary directory."""
    return VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_retriever",
    )


def _make_chunks(filename: str, count: int) -> list[Chunk]:
    """Helper to generate dummy chunks for testing."""
    chunks = []
    for i in range(count):
        chunks.append(
            Chunk(
                chunk_id=str(uuid4()),
                text=f"Chunk {i} from {filename}: discussing retrieval, indexing, and neural search.",
                filename=filename,
                page=i + 1,
                char_start=i * 20,
                char_end=(i + 1) * 20,
                chunk_index=i,
            )
        )
    return chunks


class FakeCrossEncoder:
    """Mock CrossEncoder for fast, deterministic testing."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def predict(self, pairs: list[list[str]]) -> list[float]:
        # Return varying scores so sorting is tested deterministically
        return [float(i * 1.5) for i in range(len(pairs))]


@pytest.fixture()
def mock_cross_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace sentence_transformers.CrossEncoder with FakeCrossEncoder."""
    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)


def test_retrieve_returns_top_k_rerank(
    store: VectorStore, embedder: Embedder, mock_cross_encoder: None
) -> None:
    """Verify that retrieval limits output to top_k_rerank."""
    chunks = _make_chunks("doc.pdf", 10)
    store.add_chunks(chunks, embedder)

    retriever = Retriever(embedder=embedder, vectorstore=store, top_k_retrieve=5, top_k_rerank=3)
    hits = retriever.retrieve("neural search")
    assert len(hits) == 3


def test_retrieve_empty_store(
    store: VectorStore, embedder: Embedder, mock_cross_encoder: None
) -> None:
    """Verify empty list is returned if store has no chunks."""
    retriever = Retriever(embedder=embedder, vectorstore=store, top_k_retrieve=5, top_k_rerank=3)
    hits = retriever.retrieve("anything")
    assert hits == []


def test_retrieve_rerank_score_present(
    store: VectorStore, embedder: Embedder, mock_cross_encoder: None
) -> None:
    """Verify each returned hit includes a float rerank_score."""
    chunks = _make_chunks("doc.pdf", 5)
    store.add_chunks(chunks, embedder)

    retriever = Retriever(embedder=embedder, vectorstore=store, top_k_retrieve=5, top_k_rerank=3)
    hits = retriever.retrieve("discussing retrieval")
    assert len(hits) > 0
    for hit in hits:
        assert "rerank_score" in hit
        assert isinstance(hit["rerank_score"], float)


def test_retrieve_sorted_by_rerank_score(
    store: VectorStore, embedder: Embedder, mock_cross_encoder: None
) -> None:
    """Verify hits are ordered by rerank_score in descending order."""
    chunks = _make_chunks("doc.pdf", 5)
    store.add_chunks(chunks, embedder)

    retriever = Retriever(embedder=embedder, vectorstore=store, top_k_retrieve=5, top_k_rerank=3)
    hits = retriever.retrieve("discussing retrieval")
    assert len(hits) >= 2
    scores = [hit["rerank_score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_where_filter(
    store: VectorStore, embedder: Embedder, mock_cross_encoder: None
) -> None:
    """Verify where filter restricts results to the specified document."""
    chunks_a = _make_chunks("doc_a.pdf", 3)
    chunks_b = _make_chunks("doc_b.pdf", 3)
    store.add_chunks(chunks_a + chunks_b, embedder)

    retriever = Retriever(embedder=embedder, vectorstore=store, top_k_retrieve=5, top_k_rerank=3)
    hits = retriever.retrieve("discussing", where={"filename": "doc_a.pdf"})
    assert len(hits) > 0
    for hit in hits:
        assert hit["filename"] == "doc_a.pdf"


def test_retrieve_no_reranker_on_empty(
    store: VectorStore, embedder: Embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that reranker is never loaded if initial vector search yields no candidates."""
    retriever = Retriever(embedder=embedder, vectorstore=store, top_k_retrieve=5, top_k_rerank=3)
    assert retriever._reranker is None

    hits = retriever.retrieve("query against empty store")
    assert hits == []
    assert retriever._reranker is None
