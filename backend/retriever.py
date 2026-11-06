"""Two-stage retrieval with cross-encoder re-ranking for DocuChat."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from backend.config import settings
from backend.embedder import Embedder, get_embedder
from backend.vectorstore import VectorStore, get_vectorstore

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Retriever:
    """Retrieves candidates via vector search and re-ranks with a CrossEncoder."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        vectorstore: VectorStore | None = None,
        reranker_model: str = settings.reranker_model,
        top_k_retrieve: int = settings.top_k_retrieve,
        top_k_rerank: int = settings.top_k_rerank,
    ) -> None:
        """Initialize the retriever, caching embedder and vectorstore instances."""
        self.embedder = embedder if embedder is not None else get_embedder()
        self.vectorstore = vectorstore if vectorstore is not None else get_vectorstore()
        self.reranker_model = reranker_model
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank
        self._reranker: Any = None
        logger.info(
            "Initialized Retriever with reranker_model='%s', top_k_retrieve=%d, top_k_rerank=%d",
            self.reranker_model,
            self.top_k_retrieve,
            self.top_k_rerank,
        )

    def _load_reranker(self) -> Any:
        """Lazy-load the CrossEncoder model; raises RuntimeError on failure."""
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run 'pip install -r requirements.txt'."
                ) from exc

            try:
                self._reranker = CrossEncoder(self.reranker_model)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load reranker model '{self.reranker_model}'. "
                    "Check your internet connection or pre-download the model."
                ) from exc

            logger.info("Loaded CrossEncoder reranker model '%s'", self.reranker_model)
        return self._reranker

    def retrieve(self, query: str, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Retrieve candidates from vector store and re-rank with CrossEncoder."""
        if not query or not query.strip():
            return []

        query_embedding = self.embedder.embed_query(query)
        candidates = self.vectorstore.query(
            query_embedding,
            top_k=self.top_k_retrieve,
            where=where,
        )

        if not candidates:
            return []

        reranker = self._load_reranker()
        pairs = [(query, hit["text"]) for hit in candidates]
        scores = reranker.predict(pairs)

        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        if isinstance(scores, (int, float)):
            scores = [scores]

        reranked_hits: list[dict[str, Any]] = []
        for hit, score in zip(candidates, scores):
            hit_copy = dict(hit)
            hit_copy["rerank_score"] = float(score)
            reranked_hits.append(hit_copy)

        reranked_hits.sort(key=lambda item: item["rerank_score"], reverse=True)
        return reranked_hits[: self.top_k_rerank]

    def warmup(self) -> None:
        """Force-load embedder and reranker models so the first query is fast."""
        _ = self.embedder.dimension
        self._load_reranker()


_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    """Return the process-wide lazy retriever singleton."""
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever
