"""Unified LLM client.

DocuChat is offline by default: no key, no model, answers quote the
documents. The user can pick a provider and paste a key in Settings, and
answers then come from that provider. Ollama runs locally with no key.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from typing import Any, Generator

import requests

from backend.config import settings
from backend.providers import OFFLINE_SPEC, PROVIDER_SPECS, ProviderSpec

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = (10, 120)
OFFLINE_MESSAGE = (
    "Offline mode has no LLM. Open Settings and add your own API key to get "
    "written answers."
)


@dataclass
class LLMResponse:
    """Non-streaming response from an LLM call."""

    text: str
    provider: str
    model: str
    usage: dict[str, int] | None


class LLMError(RuntimeError):
    """An LLM failure with a message that is safe to show to the user."""


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    """Build an OpenAI-style message list."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


class LLMClient:
    """Calls one provider: offline, Ollama, or a hosted API with a user key."""

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        ollama_base_url: str | None = None,
    ) -> None:
        """Resolve the provider, key and model, falling back to offline.

        ``api_key=None`` reads the key from the environment or `.env`.
        ``api_key=""`` means "no key", which forces offline mode.
        """
        requested = (provider or settings.llm_provider or OFFLINE_SPEC.id).strip().lower()
        if requested not in PROVIDER_SPECS:
            allowed = ", ".join(PROVIDER_SPECS)
            raise LLMError(f"Unknown provider '{requested}'. Use one of: {allowed}.")

        spec: ProviderSpec = PROVIDER_SPECS[requested]
        self.requested_provider = requested
        self.api_key = (settings.key_for(requested) if api_key is None else api_key).strip()
        chosen_model = (model or settings.model_for(requested) or spec.default_model).strip()

        # A hosted provider without a key falls back to offline, so the app
        # still answers with quoted text instead of an error page.
        if spec.needs_key and not self.api_key:
            spec = OFFLINE_SPEC
        # Offline mode has no model. An LLM_MODEL value must not leak into it.
        if spec.kind == "offline":
            chosen_model = spec.default_model

        self.spec = spec
        self.provider = spec.id
        self.model = chosen_model or spec.default_model
        self.ollama_base_url = (
            ollama_base_url or settings.ollama_base_url
        ).rstrip("/")

        if self.provider != requested:
            logger.info(
                "Provider '%s' has no API key; using offline mode.", requested
            )

    @property
    def offline(self) -> bool:
        """True when DocuChat quotes documents instead of calling a model."""
        return self.spec.kind == "offline"

    @property
    def model_name(self) -> str:
        """Active model identifier."""
        return self.model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Generate a complete text response synchronously."""
        if self.offline:
            raise LLMError(OFFLINE_MESSAGE)

        kind = self.spec.kind
        if kind == "ollama":
            text, usage = self._ollama_generate(prompt, system, temperature, max_tokens)
        elif kind == "openai":
            text, usage = self._openai_generate(prompt, system, temperature, max_tokens)
        elif kind == "anthropic":
            text, usage = self._anthropic_generate(prompt, system, temperature, max_tokens)
        elif kind == "gemini":
            text, usage = self._gemini_generate(prompt, system, temperature, max_tokens)
        else:
            raise LLMError(f"{self.spec.label} is not supported.")

        logger.info(
            "Generated response with provider=%s model=%s usage=%s",
            self.provider,
            self.model_name,
            usage,
        )
        return LLMResponse(
            text=text, provider=self.provider, model=self.model_name, usage=usage
        )

    def stream(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 768,
    ) -> Generator[str, None, None]:
        """Stream response tokens as they arrive."""
        if self.offline:
            raise LLMError(OFFLINE_MESSAGE)

        kind = self.spec.kind
        if kind == "ollama":
            yield from self._ollama_stream(prompt, system, temperature, max_tokens)
        elif kind == "openai":
            yield from self._openai_stream(prompt, system, temperature, max_tokens)
        elif kind == "anthropic":
            yield from self._anthropic_stream(prompt, system, temperature, max_tokens)
        elif kind == "gemini":
            yield from self._gemini_stream(prompt, system, temperature, max_tokens)
        else:
            raise LLMError(f"{self.spec.label} is not supported.")

    # ------------------------------------------------------------------
    # OpenAI-compatible providers (Groq, DeepSeek, OpenAI)
    # ------------------------------------------------------------------

    def _openai_headers(self) -> dict[str, str]:
        """Auth headers for a Bearer-token API."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _openai_payload(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        """Request body for `POST /chat/completions`."""
        return {
            "model": self.model,
            "messages": _messages(prompt, system),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }

    def _openai_generate(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, int] | None]:
        """One complete answer from an OpenAI-compatible endpoint."""
        url = f"{self.spec.base_url}/chat/completions"
        data = self._post_json(
            url,
            self._openai_headers(),
            self._openai_payload(prompt, system, temperature, max_tokens, False),
        )
        choices = data.get("choices") or []
        text = ""
        if choices:
            message = choices[0].get("message") or {}
            text = (message.get("content") or "").strip()
        return text, _openai_usage(data.get("usage"))

    def _openai_stream(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> Generator[str, None, None]:
        """Server-sent events from an OpenAI-compatible endpoint."""
        url = f"{self.spec.base_url}/chat/completions"
        payload = self._openai_payload(prompt, system, temperature, max_tokens, True)
        for event in self._stream_sse(url, self._openai_headers(), payload):
            for choice in event.get("choices") or []:
                content = (choice.get("delta") or {}).get("content")
                if content:
                    yield content

    # ------------------------------------------------------------------
    # Anthropic Claude
    # ------------------------------------------------------------------

    def _anthropic_headers(self) -> dict[str, str]:
        """Auth headers for the Anthropic Messages API."""
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    def _anthropic_payload(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        """Request body for `POST /v1/messages`."""
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
        }
        if system:
            payload["system"] = system
        return payload

    def _anthropic_generate(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, int] | None]:
        """One complete answer from Claude."""
        data = self._post_json(
            f"{self.spec.base_url}/v1/messages",
            self._anthropic_headers(),
            self._anthropic_payload(prompt, system, temperature, max_tokens, False),
        )
        text = "".join(
            str(block.get("text") or "")
            for block in data.get("content") or []
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
        usage = None
        raw_usage = data.get("usage") or {}
        if raw_usage:
            usage = {
                "prompt_tokens": int(raw_usage.get("input_tokens") or 0),
                "completion_tokens": int(raw_usage.get("output_tokens") or 0),
            }
        return text, usage

    def _anthropic_stream(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> Generator[str, None, None]:
        """Stream Claude text deltas."""
        payload = self._anthropic_payload(prompt, system, temperature, max_tokens, True)
        for event in self._stream_sse(
            f"{self.spec.base_url}/v1/messages", self._anthropic_headers(), payload
        ):
            if event.get("type") == "content_block_delta":
                text = (event.get("delta") or {}).get("text")
                if text:
                    yield text

    # ------------------------------------------------------------------
    # Google Gemini
    # ------------------------------------------------------------------

    def _gemini_payload(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """Request body for `models/{model}:generateContent`."""
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        return payload

    def _gemini_generate(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, int] | None]:
        """One complete answer from Gemini."""
        url = (
            f"{self.spec.base_url}/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        data = self._post_json(
            url,
            {"Content-Type": "application/json"},
            self._gemini_payload(prompt, system, temperature, max_tokens),
        )
        text = _gemini_text(data)
        usage = None
        raw_usage = data.get("usageMetadata") or {}
        if raw_usage:
            usage = {
                "prompt_tokens": int(raw_usage.get("promptTokenCount") or 0),
                "completion_tokens": int(raw_usage.get("candidatesTokenCount") or 0),
            }
        return text, usage

    def _gemini_stream(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> Generator[str, None, None]:
        """Stream Gemini text pieces."""
        url = (
            f"{self.spec.base_url}/models/{self.model}:streamGenerateContent"
            f"?alt=sse&key={self.api_key}"
        )
        payload = self._gemini_payload(prompt, system, temperature, max_tokens)
        for event in self._stream_sse(url, {"Content-Type": "application/json"}, payload):
            text = _gemini_text(event)
            if text:
                yield text

    # ------------------------------------------------------------------
    # Ollama (local)
    # ------------------------------------------------------------------

    def _ollama_payload(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        """Request body for `POST /api/chat`."""
        return {
            "model": self.model,
            "messages": _messages(prompt, system),
            "stream": stream,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }

    def _ollama_generate(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, int] | None]:
        """One complete answer from a local Ollama server."""
        data = self._post_json(
            f"{self.ollama_base_url}/api/chat",
            {},
            self._ollama_payload(prompt, system, temperature, max_tokens, False),
        )
        text = str((data.get("message") or {}).get("content") or "").strip()
        usage = None
        if data.get("prompt_eval_count") is not None or data.get("eval_count") is not None:
            usage = {
                "prompt_tokens": int(data.get("prompt_eval_count") or 0),
                "completion_tokens": int(data.get("eval_count") or 0),
            }
        return text, usage

    def _ollama_stream(
        self,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> Generator[str, None, None]:
        """Stream newline-delimited JSON objects from Ollama."""
        url = f"{self.ollama_base_url}/api/chat"
        payload = self._ollama_payload(prompt, system, temperature, max_tokens, True)
        try:
            response = requests.post(
                url, json=payload, timeout=REQUEST_TIMEOUT, stream=True
            )
        except requests.RequestException as exc:
            raise LLMError(self._unreachable_message()) from exc

        with response:
            if response.status_code >= 400:
                self._raise_http_error(response)
            for raw in response.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                content = (event.get("message") or {}).get("content")
                if content:
                    yield content

    # ------------------------------------------------------------------
    # Shared HTTP helpers
    # ------------------------------------------------------------------

    def _unreachable_message(self) -> str:
        """Explain a network failure in one sentence."""
        if self.spec.kind == "ollama":
            return (
                f"Could not reach Ollama at {self.ollama_base_url}. "
                "Start it with 'ollama serve' and try again."
            )
        return (
            f"Could not reach {self.spec.label}. "
            "Check your internet connection and try again."
        )

    def _post_json(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        """POST JSON and return the decoded object, or raise LLMError."""
        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT
            )
        except requests.RequestException as exc:
            raise LLMError(self._unreachable_message()) from exc

        if response.status_code >= 400:
            self._raise_http_error(response)

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(
                f"{self.spec.label} sent a reply DocuChat could not read."
            ) from exc

        if not isinstance(data, dict):
            raise LLMError(
                f"{self.spec.label} sent a reply DocuChat could not read."
            )
        return data

    def _stream_sse(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> Generator[dict[str, Any], None, None]:
        """Yield decoded `data:` objects from a server-sent event stream."""
        stream_headers = dict(headers)
        stream_headers["Accept"] = "text/event-stream"
        try:
            response = requests.post(
                url, headers=stream_headers, json=payload, timeout=REQUEST_TIMEOUT, stream=True
            )
        except requests.RequestException as exc:
            raise LLMError(self._unreachable_message()) from exc

        with response:
            if response.status_code >= 400:
                self._raise_http_error(response)
            for raw in response.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    return
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    yield event

    def _raise_http_error(self, response: Any) -> None:
        """Turn a provider HTTP error into one clear sentence."""
        status = int(getattr(response, "status_code", 0) or 0)
        detail = ""
        try:
            body = response.json()
        except Exception:
            body = None
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
            elif isinstance(error, str):
                detail = error
            elif body.get("message"):
                detail = str(body["message"])

        label = self.spec.label
        low = detail.lower()
        if status in (401, 403):
            raise LLMError(
                f"{label} rejected the API key. Open Settings and paste a valid key."
            )
        if status == 429:
            raise LLMError(
                f"{label} rate limit reached. Wait a minute, or switch provider in Settings."
            )
        if status == 404 or (status == 400 and "model" in low):
            raise LLMError(
                f"{label} does not accept the model '{self.model}'. "
                "Choose another model in Settings."
            )
        message = f"{label} returned HTTP {status}."
        if detail:
            message = f"{message} {detail[:200]}"
        raise LLMError(message)


def _openai_usage(raw: Any) -> dict[str, int] | None:
    """Normalize an OpenAI-style usage object."""
    if not isinstance(raw, dict):
        return None
    return {
        "prompt_tokens": int(raw.get("prompt_tokens") or 0),
        "completion_tokens": int(raw.get("completion_tokens") or 0),
    }


def _gemini_text(data: dict[str, Any]) -> str:
    """Join the text parts of a Gemini candidate."""
    parts: list[str] = []
    for candidate in data.get("candidates") or []:
        content = (candidate or {}).get("content") or {}
        for part in content.get("parts") or []:
            text = (part or {}).get("text")
            if text:
                parts.append(str(text))
    return "".join(parts).strip()


_client: LLMClient | None = None


def build_llm_client(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> LLMClient:
    """Create a client for one provider, key and model."""
    return LLMClient(provider=provider, api_key=api_key, model=model)


def get_llm_client() -> LLMClient:
    """Return the process-wide lazy LLM client singleton."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def reset_llm_client() -> None:
    """Drop the cached client so changed settings take effect."""
    global _client
    _client = None
