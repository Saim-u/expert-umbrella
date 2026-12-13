"""Unified LLM client for Groq and Ollama backends."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Generator

from backend.config import settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Non-streaming response from an LLM call."""

    text: str
    provider: str  # "groq" or "ollama"
    model: str
    usage: dict[str, int] | None  # {"prompt_tokens": n, "completion_tokens": m}


class LLMClient:
    """Unified client supporting Groq (default) and Ollama (local fallback)."""

    def __init__(
        self,
        use_ollama: bool = settings.use_ollama,
        groq_api_key: str = settings.groq_api_key,
        groq_model: str = settings.llm_model,
        ollama_model: str = settings.ollama_model,
        ollama_base_url: str = settings.ollama_base_url,
    ) -> None:
        """Initialize LLM configuration and validate credentials."""
        self.use_ollama = use_ollama
        self.groq_api_key = groq_api_key.strip() if groq_api_key else ""
        self.groq_model = groq_model
        self.ollama_model = ollama_model
        self.ollama_base_url = ollama_base_url

        # No key and no local model: DocuChat still works, in offline mode.
        # The RAG pipeline then quotes the documents instead of generating.
        self.offline = not self.use_ollama and not self.groq_api_key

        self._client: Any = None

    @property
    def provider(self) -> str:
        """Return 'ollama', 'groq' or 'offline'."""
        if self.offline:
            return "offline"
        return "ollama" if self.use_ollama else "groq"

    @property
    def model_name(self) -> str:
        """Active model identifier."""
        if self.offline:
            return "extractive-search"
        return self.ollama_model if self.use_ollama else self.groq_model

    def _get_client(self) -> Any:
        """Lazy-import and instantiate the underlying backend client."""
        if self.offline:
            raise RuntimeError(
                "Offline mode has no LLM. Set GROQ_API_KEY or USE_OLLAMA=true "
                "to generate new text."
            )
        if self._client is not None:
            return self._client

        if self.use_ollama:
            try:
                import ollama
            except ImportError as exc:
                raise RuntimeError(
                    "ollama package is not installed. Run 'pip install -r requirements.txt'."
                ) from exc
            self._client = ollama.Client(host=self.ollama_base_url)
        else:
            try:
                from groq import Groq
            except ImportError as exc:
                raise RuntimeError(
                    "groq package is not installed. Run 'pip install -r requirements.txt'."
                ) from exc
            self._client = Groq(api_key=self.groq_api_key)

        return self._client

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Generate a complete text response synchronously."""
        client = self._get_client()  # raises in offline mode
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            if self.use_ollama:
                response = client.chat(
                    model=self.ollama_model,
                    messages=messages,
                    options={"temperature": temperature, "num_predict": max_tokens},
                )
                text = response.get("message", {}).get("content", "")
                prompt_eval = response.get("prompt_eval_count")
                eval_count = response.get("eval_count")
                usage = None
                if prompt_eval is not None or eval_count is not None:
                    usage = {
                        "prompt_tokens": prompt_eval or 0,
                        "completion_tokens": eval_count or 0,
                    }
                result = LLMResponse(
                    text=text,
                    provider=self.provider,
                    model=self.model_name,
                    usage=usage,
                )
            else:
                chat_completion = client.chat.completions.create(
                    model=self.groq_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                text = (
                    chat_completion.choices[0].message.content
                    if chat_completion.choices and chat_completion.choices[0].message
                    else ""
                )
                usage = None
                if getattr(chat_completion, "usage", None):
                    usage = {
                        "prompt_tokens": getattr(chat_completion.usage, "prompt_tokens", 0),
                        "completion_tokens": getattr(chat_completion.usage, "completion_tokens", 0),
                    }
                result = LLMResponse(
                    text=text or "",
                    provider=self.provider,
                    model=self.model_name,
                    usage=usage,
                )
        except Exception as exc:
            self._handle_api_error(exc)

        logger.info(
            "Generated response with provider=%s model=%s usage=%s",
            result.provider,
            result.model,
            result.usage,
        )
        return result

    def stream(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 768,
    ) -> Generator[str, None, None]:
        """Stream response tokens as they arrive."""
        client = self._get_client()  # raises in offline mode
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            if self.use_ollama:
                stream_response = client.chat(
                    model=self.ollama_model,
                    messages=messages,
                    options={"temperature": temperature, "num_predict": max_tokens},
                    stream=True,
                )
                for chunk in stream_response:
                    content = chunk.get("message", {}).get("content")
                    if content:
                        yield content
            else:
                stream_response = client.chat.completions.create(
                    model=self.groq_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
                for chunk in stream_response:
                    if chunk.choices and chunk.choices[0].delta:
                        content = chunk.choices[0].delta.content
                        if content:
                            yield content
        except Exception as exc:
            self._handle_api_error(exc)

    def _handle_api_error(self, exc: Exception) -> None:
        """Convert rate limits and provider errors into actionable exceptions."""
        status_code = getattr(exc, "status_code", None)
        exc_str = str(exc).lower()
        if status_code == 429 or "429" in exc_str or "rate limit" in exc_str:
            raise RuntimeError(
                "Groq rate limit reached — wait 60s or set USE_OLLAMA=true"
            ) from exc
        raise exc


_client: LLMClient | None = None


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
