"""Sentence-transformers embedding wrapper for DocuChat."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from backend.config import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    """Lazy-loaded sentence-transformers embedding model."""

    def __init__(self, model_name: str = settings.embedding_model) -> None:
        """Load the embedding model once for this instance.

        Raises RuntimeError with an actionable message when the package is
        missing or the model cannot be downloaded or loaded.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run 'pip install -r requirements.txt'."
            ) from exc

        try:
            self._model: SentenceTransformer = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}'. The first run downloads "
                "about 90 MB; check your internet connection or pre-download the model."
            ) from exc

        self._model_name = model_name
        logger.info("Loaded embedding model '%s' on device '%s'", model_name, self._model.device)

    @property
    def model_name(self) -> str:
        """Name of the underlying sentence-transformers model."""
        return self._model_name

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed a batch of texts into normalized float vectors."""
        if not texts:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string into a normalized float vector."""
        return self.embed_texts([query])[0]

    @property
    def dimension(self) -> int:
        """Embedding dimension reported by the model."""
        get_dimension = getattr(self._model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = getattr(self._model, "get_sentence_embedding_dimension", None)
        if get_dimension is None:
            raise RuntimeError("The embedding model does not expose its dimension.")

        dimension = get_dimension()
        if dimension is None:
            raise RuntimeError("The embedding model returned an unknown dimension.")
        return int(dimension)


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """Return the process-wide lazy embedding singleton."""
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
