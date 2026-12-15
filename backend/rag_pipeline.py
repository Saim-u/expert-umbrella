"""End-to-end RAG pipeline coordinating retrieval, prompting, and LLM generation."""

from __future__ import annotations

import logging
from typing import Any, Generator

from backend.llm import LLMClient, get_llm_client, reset_llm_client
from backend.offline_answer import build_offline_answer, stream_offline_answer
from backend.retriever import Retriever, get_retriever

logger = logging.getLogger(__name__)

IDK_RESPONSE = "I don't know based on the provided documents."


class RAGPipeline:
    """Orchestrates retrieve -> prompt -> generate -> cite workflow."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        """Initialize the pipeline with retriever and LLM instances."""
        self.retriever = retriever if retriever is not None else get_retriever()
        self.llm = llm if llm is not None else get_llm_client()

    @staticmethod
    def _sources(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Turn retrieved chunks into the citation records the UI shows."""
        return [
            {
                "filename": h["filename"],
                "page": h["page"],
                "snippet": h["text"][:300],
                "rerank_score": h.get("rerank_score"),
            }
            for h in hits
        ]

    @staticmethod
    def _base_prompt(context: str, question: str) -> str:
        """Build the grounded answering prompt."""
        return (
            f"You are a factual assistant. Answer ONLY using the context below.\n"
            f"If the answer isn't in the context, say 'I don't know based on the provided documents.'\n"
            f"Always cite the source filename and page number in the format [filename, p.X].\n"
            f"Never invent sources. If you cite, use ONLY filenames and page numbers that appear in the context.\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

    def answer(self, question: str, where: dict[str, Any] | None = None) -> dict[str, Any]:
        """Answer a question grounded in retrieved document chunks."""
        hits = self.retriever.retrieve(question, where=where)
        if not hits:
            return {
                "answer": IDK_RESPONSE,
                "sources": [],
                "provider": self.llm.provider,
                "model": self.llm.model_name,
            }

        sources = self._sources(hits)

        # No key and no local model: quote the documents instead of generating.
        if getattr(self.llm, "offline", False) is True:
            return {
                "answer": build_offline_answer(question, hits),
                "sources": sources,
                "provider": self.llm.provider,
                "model": self.llm.model_name,
            }

        context_blocks = [
            f"[{i}] ({hit['filename']}, page {hit['page']})\n{hit['text']}"
            for i, hit in enumerate(hits, 1)
        ]
        context = "\n\n".join(context_blocks)

        resp = self.llm.generate(
            self._base_prompt(context, question),
            system="You are a careful, factual assistant.",
            temperature=0.0,
        )
        return {
            "answer": resp.text,
            "sources": sources,
            "provider": resp.provider,
            "model": resp.model,
        }

    def stream_answer(
        self, question: str, where: dict[str, Any] | None = None
    ) -> Generator[dict[str, Any], None, None]:
        """Stream an answer as structured events (sources -> tokens -> done)."""
        hits = self.retriever.retrieve(question, where=where)
        if not hits:
            yield {"type": "sources", "sources": []}
            yield {"type": "token", "token": IDK_RESPONSE}
            yield {
                "type": "done",
                "provider": self.llm.provider,
                "model": self.llm.model_name,
            }
            return

        yield {"type": "sources", "sources": self._sources(hits)}

        if getattr(self.llm, "offline", False) is True:
            for piece in stream_offline_answer(build_offline_answer(question, hits)):
                yield {"type": "token", "token": piece}
            yield {
                "type": "done",
                "provider": self.llm.provider,
                "model": self.llm.model_name,
            }
            return

        context_blocks = [
            f"[{i}] ({hit['filename']}, page {hit['page']})\n{hit['text']}"
            for i, hit in enumerate(hits, 1)
        ]
        context = "\n\n".join(context_blocks)

        for token in self.llm.stream(
            self._base_prompt(context, question),
            system="You are a careful, factual assistant.",
            temperature=0.0,
        ):
            yield {"type": "token", "token": token}

        yield {
            "type": "done",
            "provider": self.llm.provider,
            "model": self.llm.model_name,
        }


_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    """Return the process-wide lazy RAG pipeline singleton."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


def reset_llm_state() -> None:
    """Drop cached LLM client and pipeline so new settings take effect."""
    global _pipeline
    _pipeline = None
    reset_llm_client()
