"""Tests for the secrets bridge and safe Groq model handling."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import llm as llm_module
from backend.llm import (
    LLMClient,
    LLMError,
    ensure_valid_groq_model,
    normalize_model,
)
from backend.secrets_bridge import bridge_secrets, mask_secret


class FakeResponse:
    """Minimal stand-in for a `requests` response."""

    def __init__(self, status_code: int = 200, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def json(self):
        return self._payload


def test_bridge_copies_flat_secrets_without_overwriting() -> None:
    """Flat secrets become env vars; existing env values are kept."""
    env = {"GROQ_API_KEY": "from-env"}
    written = bridge_secrets(
        {
            "GROQ_API_KEY": "gsk_secret",
            "USE_OLLAMA": "false",
            "LLM_MODEL": "llama-3.3-70b-versatile",
            "OLLAMA_MODEL": "llama3.2",
            "nested": {"key": "ignored"},
            "items": ["ignored"],
        },
        env,
    )

    assert env["GROQ_API_KEY"] == "from-env"
    assert env["USE_OLLAMA"] == "false"
    assert env["LLM_MODEL"] == "llama-3.3-70b-versatile"
    assert "nested" not in env
    assert "items" not in env
    assert written == ["USE_OLLAMA", "LLM_MODEL", "OLLAMA_MODEL"]


def test_bridge_handles_missing_secrets() -> None:
    """No secrets object means no change and no error."""
    env: dict[str, str] = {}
    assert bridge_secrets(None, env) == []
    assert env == {}


def test_mask_secret_never_shows_the_middle() -> None:
    """Masked output keeps only short prefix and suffix."""
    masked = mask_secret("gsk_1234567890abcdef")
    assert masked.startswith("gsk_")
    assert masked.endswith("cdef")
    assert "1234567890ab" not in masked
    assert mask_secret("") == "(not set)"


def test_missing_groq_key_falls_back_to_offline() -> None:
    """A Groq provider with no key stays usable in offline mode."""
    client = LLMClient(provider="groq", api_key="")
    assert client.offline is True
    assert client.requested_provider == "groq"
    assert client.provider == "offline"
    with pytest.raises(LLMError):
        client.generate("Hi")


def test_unsupported_groq_model_is_replaced() -> None:
    """The old qwen3.8 model id is replaced with a valid Groq default."""
    client = LLMClient(
        provider="groq", api_key="gsk_test", model="qwen/qwen3.8-27b"
    )
    assert client.model_name == "llama-3.3-70b-versatile"
    assert normalize_model("groq", "qwen/qwen3.8-27b") == "llama-3.3-70b-versatile"
    assert normalize_model("groq", "llama-3.1-8b-instant") == "llama-3.1-8b-instant"


def test_groq_model_not_found_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 404 from Groq names the model and lists valid options."""
    client = LLMClient(
        provider="groq", api_key="gsk_test", model="not-a-real-model"
    )
    monkeypatch.setattr(
        llm_module.requests,
        "post",
        lambda *a, **k: FakeResponse(
            status_code=404,
            payload={"error": {"message": "model_not_found"}},
        ),
    )

    with pytest.raises(LLMError, match="not found on Groq"):
        client.generate("Hi")


def test_ensure_valid_groq_model_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid model requested with a key falls back to a listed model."""
    monkeypatch.setattr(
        llm_module.requests,
        "get",
        lambda *a, **k: FakeResponse(
            payload={
                "data": [
                    {"id": "llama-3.1-8b-instant"},
                    {"id": "llama-3.3-70b-versatile"},
                ]
            }
        ),
    )
    chosen, available = ensure_valid_groq_model("gsk_other_key", "not-a-model")
    assert chosen == "llama-3.3-70b-versatile"
    assert available == ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]
