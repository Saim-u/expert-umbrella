"""ChromaDB persistent vector store wrapper for DocuChat."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb

from backend.config import settings
from backend.embedder import Embedder, get_embedder
from backend.schemas import Chunk

logger = logging.getLogger(__name__)

COLLECTION_METADATA: dict[str, str] = {"hnsw:space": "cosine"}


def _as_int(value: Any, default: int = 0) -> int:
    """Convert a Chroma metadata value to int, falling back to a default."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class VectorStore:
    """Persistent ChromaDB collection configured for cosine similarity."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str = settings.chroma_collection,
    ) -> None:
        """Open or create a persistent collection at ``persist_dir``.

        When no directory is given, the configured path is resolved against the
        project root, so the store is the same no matter which directory the
        process was started from.
        """
        persist_path = (
            settings.chroma_path
            if persist_dir is None
            else Path(persist_dir).expanduser().resolve()
        )
        persist_path.mkdir(parents=True, exist_ok=True)

        self.persist_dir = str(persist_path)
        self.collection_name = collection_name
        self._client: Any = chromadb.PersistentClient(path=self.persist_dir)
        self._collection: Any = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Any:
        """Return the collection, creating it with cosine distance if needed."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata=dict(COLLECTION_METADATA),
            embedding_function=None,
        )

    def add_chunks(self, chunks: list[Chunk], embedder: Embedder) -> int:
        """Embed and upsert chunks, overwriting entries with the same chunk_id."""
        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = embedder.embed_texts(texts)
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embedder returned {len(embeddings)} vectors for {len(chunks)} chunks."
            )

        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [
            {
                "filename": chunk.filename,
                "page": chunk.page,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in chunks
        ]

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info("Upserted %d chunks into collection '%s'", len(chunks), self.collection_name)
        return len(chunks)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the nearest chunks as a flattened list of plain dictionaries."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )

        ids = (result.get("ids") or [[]])[0]
        if not ids:
            return []

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for index, chunk_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) else {}
            metadata = metadata or {}
            document = documents[index] if index < len(documents) else ""
            distance = distances[index] if index < len(distances) else 0.0

            hits.append(
                {
                    "chunk_id": str(chunk_id),
                    "text": str(document) if document is not None else "",
                    "filename": str(metadata.get("filename", "")),
                    "page": _as_int(metadata.get("page")),
                    "char_start": _as_int(metadata.get("char_start")),
                    "char_end": _as_int(metadata.get("char_end")),
                    "chunk_index": _as_int(metadata.get("chunk_index")),
                    "distance": float(distance),
                }
            )
        return hits

    def delete_by_filename(self, filename: str) -> int:
        """Delete all chunks belonging to ``filename`` and return the count."""
        existing = self._collection.get(where={"filename": filename})
        ids = existing.get("ids") or []
        if not ids:
            return 0

        self._collection.delete(where={"filename": filename})
        logger.info("Deleted %d chunks for '%s'", len(ids), filename)
        return len(ids)

    def count_by_filename(self, filename: str) -> int:
        """Return the number of chunks stored for a specific filename."""
        result = self._collection.get(where={"filename": filename}, include=[])
        ids = result.get("ids") or []
        return len(ids)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return filename, chunk count and page count for every document."""
        result = self._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        stats: dict[str, dict[str, int]] = {}
        for metadata in metadatas:
            if not metadata:
                continue
            filename = str(metadata.get("filename") or "")
            if not filename:
                continue
            entry = stats.setdefault(filename, {"chunk_count": 0, "page_count": 0})
            entry["chunk_count"] += 1
            entry["page_count"] = max(entry["page_count"], _as_int(metadata.get("page"), 1))

        return [
            {
                "filename": filename,
                "chunk_count": values["chunk_count"],
                "page_count": max(values["page_count"], 1),
            }
            for filename, values in sorted(stats.items())
        ]

    def get_chunks(self, filename: str) -> list[dict[str, Any]]:
        """Return the stored chunks of one document, in document order."""
        result = self._collection.get(
            where={"filename": filename}, include=["documents", "metadatas"]
        )
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []

        chunks: list[dict[str, Any]] = []
        for index, metadata in enumerate(metadatas):
            metadata = metadata or {}
            text = documents[index] if index < len(documents) else ""
            chunks.append(
                {
                    "text": str(text or ""),
                    "page": max(_as_int(metadata.get("page"), 1), 1),
                    "chunk_index": _as_int(metadata.get("chunk_index")),
                }
            )

        chunks.sort(key=lambda chunk: (chunk["page"], chunk["chunk_index"]))
        return chunks

    def list_filenames(self) -> list[str]:
        """Return the unique filenames currently stored, sorted alphabetically."""
        result = self._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        filenames = {
            str(metadata["filename"])
            for metadata in metadatas
            if metadata and "filename" in metadata
        }
        return sorted(filenames)

    def stats(self) -> dict[str, Any]:
        """Return collection name, total chunk count, and persistence path."""
        return {
            "collection": self.collection_name,
            "total_chunks": self._collection.count(),
            "persist_dir": self.persist_dir,
        }

    def reset(self) -> None:
        """Delete and recreate the collection, removing all stored chunks."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            logger.debug("Collection '%s' did not exist during reset", self.collection_name)
        self._collection = self._get_or_create_collection()


_vs: VectorStore | None = None


def get_vectorstore() -> VectorStore:
    """Return the process-wide lazy vector store singleton."""
    global _vs
    if _vs is None:
        _vs = VectorStore()
    return _vs


def ingest_and_store(path: Path) -> dict[str, Any]:
    """Ingest a document and upsert its chunks into the default vector store.

    Existing chunks for the same filename are removed first because Phase 2
    generates fresh UUIDs on every run; this keeps re-ingestion idempotent and
    prevents stale chunks when a file changes.
    """
    from backend.ingest import ingest_file

    result = ingest_file(path)
    if not result.chunks:
        return {
            "filename": result.filename,
            "chunks_added": 0,
            "warnings": result.warnings,
        }

    store = get_vectorstore()
    store.delete_by_filename(result.filename)
    chunks_added = store.add_chunks(result.chunks, get_embedder())
    return {
        "filename": result.filename,
        "chunks_added": chunks_added,
        "warnings": result.warnings,
    }
