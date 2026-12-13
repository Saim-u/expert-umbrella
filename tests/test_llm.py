"""Unit tests for Phase 4 unified LLM client with mocked backends."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.llm import LLMClient, LLMResponse


def test_missing_key_falls_back_to_offline() -> None:
    """Verify that an empty GROQ_API_KEY gives offline mode, not a crash."""
    client = LLMClient(use_ollama=False, groq_api_key="")
    assert client.offline is True
    assert client.provider == "offline"
    assert client.model_name == "extractive-search"

    with pytest.raises(RuntimeError, match="Offline mode has no LLM"):
        client.generate("Test prompt")


def test_provider_property() -> None:
    """Verify provider and model_name properties for Groq and Ollama configurations."""
    client_groq = LLMClient(use_ollama=False, groq_api_key="gsk_mock_key")
    assert client_groq.offline is False
    assert client_groq.provider == "groq"
    assert client_groq.model_name == settings.llm_model

    client_ollama = LLMClient(use_ollama=True)
    assert client_ollama.provider == "ollama"
    assert client_ollama.model_name == settings.ollama_model


def test_generate_returns_llm_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify generate() produces an LLMResponse with expected text, model, and usage."""
    client = LLMClient(use_ollama=False, groq_api_key="gsk_mock_key")

    mock_choice = MagicMock()
    mock_choice.message.content = "Paris is the capital of France."
    mock_usage = MagicMock()
    mock_usage.prompt_tokens = 15
    mock_usage.completion_tokens = 7

    mock_chat_completion = MagicMock()
    mock_chat_completion.choices = [mock_choice]
    mock_chat_completion.usage = mock_usage

    mock_groq_client = MagicMock()
    mock_groq_client.chat.completions.create.return_value = mock_chat_completion

    monkeypatch.setattr(client, "_get_client", lambda: mock_groq_client)

    response = client.generate("What is the capital of France?")
    assert isinstance(response, LLMResponse)
    assert response.text == "Paris is the capital of France."
    assert response.provider == "groq"
    assert response.model == settings.llm_model
    assert response.usage == {"prompt_tokens": 15, "completion_tokens": 7}


def test_stream_yields_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify stream() yields token strings and filters out empty chunks."""
    client = LLMClient(use_ollama=False, groq_api_key="gsk_mock_key")

    chunk1 = MagicMock()
    chunk1.choices = [MagicMock(delta=MagicMock(content="Hel"))]
    chunk2 = MagicMock()
    chunk2.choices = [MagicMock(delta=MagicMock(content="lo"))]
    chunk3 = MagicMock()
    chunk3.choices = [MagicMock(delta=MagicMock(content=None))]  # Should be skipped

    mock_groq_client = MagicMock()
    mock_groq_client.chat.completions.create.return_value = [chunk1, chunk2, chunk3]

    monkeypatch.setattr(client, "_get_client", lambda: mock_groq_client)

    tokens = list(client.stream("Say hello"))
    assert tokens == ["Hel", "lo"]


def test_groq_rate_limit_raises() -> None:
    """Verify 429 rate limit triggers actionable RuntimeError message."""
    client = LLMClient(use_ollama=False, groq_api_key="gsk_mock_key")

    mock_groq_client = MagicMock()
    mock_groq_client.chat.completions.create.side_effect = Exception("429 rate_limit_exceeded")
    client._client = mock_groq_client

    with pytest.raises(RuntimeError, match="Groq rate limit reached — wait 60s or set USE_OLLAMA=true"):
        client.generate("Test prompt")
