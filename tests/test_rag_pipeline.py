"""Unit tests for Phase 4 RAG pipeline with mocked retriever and LLM."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.llm import LLMResponse
from backend.rag_pipeline import RAGPipeline


@pytest.fixture()
def mock_retriever() -> MagicMock:
    """Mock retriever instance."""
    return MagicMock()


@pytest.fixture()
def mock_llm() -> MagicMock:
    """Mock LLMClient instance."""
    client = MagicMock()
    client.provider = "groq"
    client.model_name = "llama-3.3-70b-versatile"
    return client


def test_answer_no_hits_returns_i_dont_know(
    mock_retriever: MagicMock, mock_llm: MagicMock
) -> None:
    """Verify empty retrieval returns fallback response and skips LLM call."""
    mock_retriever.retrieve.return_value = []
    pipeline = RAGPipeline(retriever=mock_retriever, llm=mock_llm)

    result = pipeline.answer("Where is Atlantis?")
    assert "i don't know" in result["answer"].lower()
    assert result["sources"] == []
    mock_llm.generate.assert_not_called()


def test_answer_builds_prompt_with_context(
    mock_retriever: MagicMock, mock_llm: MagicMock
) -> None:
    """Verify prompt formatting contains filenames and exact instruction phrasing."""
    mock_retriever.retrieve.return_value = [
        {"filename": "a.pdf", "page": 1, "text": "DocuChat is open source.", "rerank_score": 0.95},
        {"filename": "b.pdf", "page": 2, "text": "It supports cross-encoders.", "rerank_score": 0.85},
    ]
    mock_llm.generate.return_value = LLMResponse(
        text="DocuChat is open source [a.pdf, p.1].",
        provider="groq",
        model="llama-3.3-70b-versatile",
        usage=None,
    )

    pipeline = RAGPipeline(retriever=mock_retriever, llm=mock_llm)
    result = pipeline.answer("Tell me about DocuChat.")

    assert mock_llm.generate.call_count == 1
    call_args, call_kwargs = mock_llm.generate.call_args
    prompt = call_args[0]
    assert "a.pdf" in prompt
    assert "b.pdf" in prompt
    assert "I don't know based on the provided documents." in prompt
    assert result["answer"] == "DocuChat is open source [a.pdf, p.1]."


def test_answer_returns_sources(mock_retriever: MagicMock, mock_llm: MagicMock) -> None:
    """Verify returned source citations contain filename, page, snippet, and score."""
    mock_retriever.retrieve.return_value = [
        {"filename": "report.pdf", "page": 4, "text": "Key findings: sales grew 20% in Q3.", "rerank_score": 0.91}
    ]
    mock_llm.generate.return_value = LLMResponse(
        text="Sales grew 20% [report.pdf, p.4].",
        provider="groq",
        model="llama-3.3-70b-versatile",
        usage=None,
    )

    pipeline = RAGPipeline(retriever=mock_retriever, llm=mock_llm)
    result = pipeline.answer("What were the sales?")

    assert len(result["sources"]) == 1
    src = result["sources"][0]
    assert src["filename"] == "report.pdf"
    assert src["page"] == 4
    assert "sales grew 20%" in src["snippet"]
    assert src["rerank_score"] == 0.91


def test_stream_answer_emits_sources_first(
    mock_retriever: MagicMock, mock_llm: MagicMock
) -> None:
    """Verify stream_answer emits sources first and done last."""
    mock_retriever.retrieve.return_value = [
        {"filename": "guide.pdf", "page": 2, "text": "Instructions here.", "rerank_score": 0.88}
    ]
    mock_llm.stream.return_value = iter(["Token1", " Token2"])

    pipeline = RAGPipeline(retriever=mock_retriever, llm=mock_llm)
    events = list(pipeline.stream_answer("How does it work?"))

    assert len(events) >= 2
    assert events[0]["type"] == "sources"
    assert len(events[0]["sources"]) == 1
    assert events[-1]["type"] == "done"
    assert events[-1]["provider"] == "groq"


def test_offline_mode_quotes_documents(mock_retriever: MagicMock) -> None:
    """Verify that offline mode answers with a cited quote and no LLM call."""
    offline_llm = MagicMock()
    offline_llm.offline = True
    offline_llm.provider = "offline"
    offline_llm.model_name = "extractive-search"
    mock_retriever.retrieve.return_value = [
        {
            "filename": "policy.pdf",
            "page": 3,
            "text": "Refunds are paid within 7 days. Late fees apply after that.",
            "rerank_score": 0.8,
        }
    ]

    pipeline = RAGPipeline(retriever=mock_retriever, llm=offline_llm)
    result = pipeline.answer("When are refunds paid?")

    offline_llm.generate.assert_not_called()
    assert result["provider"] == "offline"
    assert "policy.pdf" in result["answer"]
    assert "p.3" in result["answer"]
    assert "refunds" in result["answer"].lower()
    assert result["sources"][0]["filename"] == "policy.pdf"


def test_stream_answer_yields_tokens(
    mock_retriever: MagicMock, mock_llm: MagicMock
) -> None:
    """Verify streamed tokens appear in order between sources and done."""
    mock_retriever.retrieve.return_value = [
        {"filename": "guide.pdf", "page": 1, "text": "Content", "rerank_score": 0.9}
    ]
    mock_llm.stream.return_value = iter(["Hello", " world"])

    pipeline = RAGPipeline(retriever=mock_retriever, llm=mock_llm)
    events = list(pipeline.stream_answer("Greet me"))

    types = [e["type"] for e in events]
    assert types == ["sources", "token", "token", "done"]
    tokens = [e["token"] for e in events if e["type"] == "token"]
    assert tokens == ["Hello", " world"]
