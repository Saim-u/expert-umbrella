"""Unit tests for Phase 3 embeddings and ChromaDB storage."""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.embedder import Embedder, get_embedder
from backend.schemas import Chunk
from backend.vectorstore import VectorStore

REQUIRED_QUERY_KEYS = {
    "chunk_id",
    "text",
    "filename",
    "page",
    "char_start",
    "char_end",
    "chunk_index",
    "distance",
}


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """Load the real embedding model once for the whole module."""
    return get_embedder()


@pytest.fixture()
def store(tmp_path: Path) -> VectorStore:
    """Create an isolated persistent store inside pytest's temp directory."""
    return VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_documents",
    )


def _make_chunks(filename: str, count: int) -> list[Chunk]:
    """Build ``count`` fake chunks for a filename."""
    chunks: list[Chunk] = []
    for index in range(count):
        text = (
            f"{filename} section {index} explains DocuChat retrieval, "
            "embeddings, vector storage, and grounded citations."
        )
        char_start = index * 10
        chunks.append(
            Chunk(
                chunk_id=str(uuid4()),
                text=text,
                filename=filename,
                page=1,
                char_start=char_start,
                char_end=char_start + len(text),
                chunk_index=index,
            )
        )
    return chunks


def test_embedder_dimension() -> None:
    """The configured MiniLM model produces 384-dimensional vectors."""
    assert get_embedder().dimension == 384


def test_embed_texts_shape(embedder: Embedder) -> None:
    """A batch of three texts produces three correctly sized vectors."""
    vectors = embedder.embed_texts(["alpha", "beta", "gamma"])

    assert len(vectors) == 3
    assert all(isinstance(vector, list) for vector in vectors)
    assert all(len(vector) == embedder.dimension for vector in vectors)
    assert all(isinstance(value, float) for value in vectors[0])


def test_embed_query_single(embedder: Embedder) -> None:
    """A query embedding is one normalized list of floats."""
    vector = embedder.embed_query("What is DocuChat?")

    assert isinstance(vector, list)
    assert len(vector) == embedder.dimension
    assert all(isinstance(value, float) for value in vector)


def test_add_chunks(store: VectorStore, embedder: Embedder) -> None:
    """Adding five chunks stores exactly five chunks."""
    chunks = _make_chunks("alpha.txt", 5)

    added = store.add_chunks(chunks, embedder)

    assert added == 5
    assert store.stats()["total_chunks"] == 5


def test_add_chunks_idempotent(store: VectorStore, embedder: Embedder) -> None:
    """Upserting the same chunk IDs twice does not duplicate chunks."""
    chunks = _make_chunks("alpha.txt", 5)

    store.add_chunks(chunks, embedder)
    store.add_chunks(chunks, embedder)

    assert store.stats()["total_chunks"] == 5


def test_query_returns_metadata(store: VectorStore, embedder: Embedder) -> None:
    """Query results are flat dictionaries containing all citation fields."""
    store.add_chunks(_make_chunks("query.txt", 5), embedder)

    hits = store.query(embedder.embed_query("DocuChat vector storage"), top_k=3)

    assert hits
    for hit in hits:
        assert set(hit) == REQUIRED_QUERY_KEYS
        assert isinstance(hit["chunk_id"], str)
        assert isinstance(hit["text"], str)
        assert isinstance(hit["filename"], str)
        assert isinstance(hit["page"], int)
        assert isinstance(hit["char_start"], int)
        assert isinstance(hit["char_end"], int)
        assert isinstance(hit["chunk_index"], int)
        assert isinstance(hit["distance"], float)


def test_query_top_k(store: VectorStore, embedder: Embedder) -> None:
    """top_k limits the number of returned hits."""
    store.add_chunks(_make_chunks("topk.txt", 5), embedder)

    hits = store.query(embedder.embed_query("key details"), top_k=2)

    assert len(hits) == 2


def test_delete_by_filename(store: VectorStore, embedder: Embedder) -> None:
    """Deleting one filename leaves chunks from other files untouched."""
    store.add_chunks(_make_chunks("alpha.txt", 3), embedder)
    store.add_chunks(_make_chunks("beta.txt", 2), embedder)

    deleted = store.delete_by_filename("alpha.txt")

    assert deleted == 3
    assert store.stats()["total_chunks"] == 2
    assert store.list_filenames() == ["beta.txt"]


def test_list_filenames(store: VectorStore, embedder: Embedder) -> None:
    """Both stored filenames are listed once, sorted alphabetically."""
    store.add_chunks(_make_chunks("beta.txt", 1), embedder)
    store.add_chunks(_make_chunks("alpha.txt", 1), embedder)

    assert store.list_filenames() == ["alpha.txt", "beta.txt"]


def test_reset(store: VectorStore, embedder: Embedder) -> None:
    """reset() removes every stored chunk."""
    store.add_chunks(_make_chunks("alpha.txt", 3), embedder)
    assert store.stats()["total_chunks"] == 3

    store.reset()

    assert store.stats()["total_chunks"] == 0
