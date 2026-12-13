"""Tests for the multi-provider LLM client, with no network calls."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import llm as llm_module
from backend.llm import LLMClient, LLMError, LLMResponse
from backend.providers import PROVIDER_IDS, PROVIDER_SPECS


class FakeResponse:
    """Minimal stand-in for a `requests` response."""

    def __init__(
        self,
        status_code: int = 200,
        payload: dict | None = None,
        lines: list[str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self._lines = lines or []

    def json(self):
        """Return the decoded body."""
        return self._payload

    def iter_lines(self, decode_unicode: bool = False):
        """Return the streamed lines."""
        return iter(self._lines)

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args) -> bool:
        return False


def test_every_provider_has_a_spec() -> None:
    """All listed providers resolve to a usable spec."""
    for provider_id in PROVIDER_IDS:
        spec = PROVIDER_SPECS[provider_id]
        assert spec.label
        assert spec.default_model in spec.models


def test_offline_is_the_default_mode() -> None:
    """No provider and no key means offline answers, not a crash."""
    client = LLMClient(provider="offline", api_key="")

    assert client.offline is True
    assert client.provider == "offline"
    assert client.model_name == "extractive-search"

    with pytest.raises(LLMError, match="Offline mode has no LLM"):
        client.generate("Test prompt")


def test_provider_without_key_falls_back_to_offline() -> None:
    """A hosted provider with no key keeps the app usable."""
    client = LLMClient(provider="deepseek", api_key="")

    assert client.offline is True
    assert client.requested_provider == "deepseek"
    assert client.provider == "offline"


def test_provider_with_key_uses_its_model() -> None:
    """Each provider reports its own name and default model."""
    client = LLMClient(provider="anthropic", api_key="sk-ant-test")
    assert client.offline is False
    assert client.provider == "anthropic"
    assert client.model_name == "claude-sonnet-4-5"

    other = LLMClient(provider="gemini", api_key="gm-test", model="gemini-2.5-pro")
    assert other.provider == "gemini"
    assert other.model_name == "gemini-2.5-pro"


def test_unknown_provider_raises() -> None:
    """A typo in the provider name gives a clear error."""
    with pytest.raises(LLMError, match="Unknown provider"):
        LLMClient(provider="not-a-provider", api_key="x")


def test_groq_generate_returns_text_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Groq answer is parsed into text, provider, model and usage."""
    client = LLMClient(provider="groq", api_key="gsk_mock_key")
    captured: dict = {}

    def fake_post(url, headers=None, json=None, **kwargs):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResponse(
            payload={
                "choices": [{"message": {"content": "Paris is the capital of France."}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 7},
            }
        )

    monkeypatch.setattr(llm_module.requests, "post", fake_post)

    response = client.generate("What is the capital of France?")

    assert isinstance(response, LLMResponse)
    assert response.text == "Paris is the capital of France."
    assert response.provider == "groq"
    assert response.model == PROVIDER_SPECS["groq"].default_model
    assert response.usage == {"prompt_tokens": 15, "completion_tokens": 7}
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer gsk_mock_key"
    assert captured["json"]["messages"][-1]["content"] == "What is the capital of France?"


def test_deepseek_uses_its_own_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepSeek uses the OpenAI-compatible path on its own host."""
    client = LLMClient(provider="deepseek", api_key="sk-deepseek")
    seen: dict = {}

    def fake_post(url, headers=None, json=None, **kwargs):
        seen["url"] = url
        seen["model"] = (json or {}).get("model")
        return FakeResponse(payload={"choices": [{"message": {"content": "Hi"}}]})

    monkeypatch.setattr(llm_module.requests, "post", fake_post)

    assert client.generate("Hello").text == "Hi"
    assert seen["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert seen["model"] == "deepseek-chat"


def test_stream_yields_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Server-sent events become plain token strings."""
    client = LLMClient(provider="groq", api_key="gsk_mock_key")
    lines = [
        'data: {"choices":[{"delta":{"content":"Hel"}}]}',
        'data: {"choices":[{"delta":{"content":"lo"}}]}',
        'data: {"choices":[{"delta":{}}]}',
        "data: [DONE]",
    ]
    monkeypatch.setattr(
        llm_module.requests, "post", lambda *a, **k: FakeResponse(lines=lines)
    )

    assert list(client.stream("Say hello")) == ["Hel", "lo"]


def test_anthropic_request_and_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude uses the Messages API and joins its text blocks."""
    client = LLMClient(provider="anthropic", api_key="sk-ant-test")
    seen: dict = {}

    def fake_post(url, headers=None, json=None, **kwargs):
        seen["url"] = url
        seen["headers"] = headers
        return FakeResponse(
            payload={
                "content": [
                    {"type": "text", "text": "First."},
                    {"type": "text", "text": " Second."},
                ],
                "usage": {"input_tokens": 9, "output_tokens": 4},
            }
        )

    monkeypatch.setattr(llm_module.requests, "post", fake_post)

    response = client.generate("Hi", system="Be brief.")

    assert seen["url"].endswith("/v1/messages")
    assert seen["headers"]["x-api-key"] == "sk-ant-test"
    assert response.text == "First. Second."
    assert response.usage == {"prompt_tokens": 9, "completion_tokens": 4}


def test_gemini_request_and_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini sends its key in the URL and reads candidates."""
    client = LLMClient(provider="gemini", api_key="gm-test")
    seen: dict = {}

    def fake_post(url, headers=None, json=None, **kwargs):
        seen["url"] = url
        return FakeResponse(
            payload={"candidates": [{"content": {"parts": [{"text": "Hello there"}]}}]}
        )

    monkeypatch.setattr(llm_module.requests, "post", fake_post)

    response = client.generate("Hi")

    assert ":generateContent?key=gm-test" in seen["url"]
    assert response.text == "Hello there"


def test_rejected_key_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 401 names the provider and points to Settings."""
    client = LLMClient(provider="openai", api_key="sk-bad")
    monkeypatch.setattr(
        llm_module.requests,
        "post",
        lambda *a, **k: FakeResponse(
            status_code=401, payload={"error": {"message": "Incorrect API key"}}
        ),
    )

    with pytest.raises(LLMError, match="OpenAI rejected the API key"):
        client.generate("Test prompt")


def test_rate_limit_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 429 explains the rate limit without a stack trace."""
    client = LLMClient(provider="groq", api_key="gsk_mock_key")
    monkeypatch.setattr(
        llm_module.requests,
        "post",
        lambda *a, **k: FakeResponse(status_code=429, payload={"error": "slow down"}),
    )

    with pytest.raises(LLMError, match="rate limit reached"):
        client.generate("Test prompt")


def test_unreachable_provider_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """A network failure becomes one clear sentence."""
    client = LLMClient(provider="groq", api_key="gsk_mock_key")

    def fake_post(*args, **kwargs):
        raise llm_module.requests.RequestException("connection refused")

    monkeypatch.setattr(llm_module.requests, "post", fake_post)

    with pytest.raises(LLMError, match="Could not reach Groq"):
        client.generate("Test prompt")
