"""End-to-end RAG pipeline coordinating retrieval, prompting, and LLM generation."""

from __future__ import annotations

import logging
from typing import Any, Generator

from backend.llm import LLMClient, get_llm_client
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

        context_blocks = [
            f"[{i}] ({hit['filename']}, page {hit['page']})\n{hit['text']}"
            for i, hit in enumerate(hits, 1)
        ]
        context = "\n\n".join(context_blocks)

        prompt = (
            f"You are a factual assistant. Answer ONLY using the context below.\n"
            f"If the answer isn't in the context, say 'I don't know based on the provided documents.'\n"
            f"Always cite the source filename and page number in the format [filename, p.X].\n"
            f"Never invent sources. If you cite, use ONLY filenames and page numbers that appear in the context.\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

        resp = self.llm.generate(
            prompt,
            system="You are a careful, factual assistant.",
            temperature=0.0,
        )
        sources = [
            {
                "filename": h["filename"],
                "page": h["page"],
                "snippet": h["text"][:300],
                "rerank_score": h.get("rerank_score"),
            }
            for h in hits
        ]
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

        sources = [
            {
                "filename": h["filename"],
                "page": h["page"],
                "snippet": h["text"][:300],
                "rerank_score": h.get("rerank_score"),
            }
            for h in hits
        ]
        yield {"type": "sources", "sources": sources}

        context_blocks = [
            f"[{i}] ({hit['filename']}, page {hit['page']})\n{hit['text']}"
            for i, hit in enumerate(hits, 1)
        ]
        context = "\n\n".join(context_blocks)

        prompt = (
            f"You are a factual assistant. Answer ONLY using the context below.\n"
            f"If the answer isn't in the context, say 'I don't know based on the provided documents.'\n"
            f"Always cite the source filename and page number in the format [filename, p.X].\n"
            f"Never invent sources. If you cite, use ONLY filenames and page numbers that appear in the context.\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

        for token in self.llm.stream(
            prompt,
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
