"""Registry of the LLM providers DocuChat can use.

DocuChat runs offline by default. The user can pick one of these providers
in Settings and paste their own API key, or run a local Ollama model.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    """Static description of one LLM provider."""

    id: str
    label: str
    kind: str  # "offline", "ollama", "openai", "anthropic" or "gemini"
    base_url: str
    models: tuple[str, ...]
    default_model: str
    key_env: str
    key_url: str
    tagline: str

    @property
    def needs_key(self) -> bool:
        """Return True when the provider needs an API key from the user."""
        return self.kind in {"openai", "anthropic", "gemini"}

    @property
    def is_online(self) -> bool:
        """Return True when answers come from a model, not from quoted text."""
        return self.kind != "offline"


OFFLINE_SPEC = ProviderSpec(
    id="offline",
    label="Offline (built in)",
    kind="offline",
    base_url="",
    models=("extractive-search",),
    default_model="extractive-search",
    key_env="",
    key_url="",
    tagline="No key needed. Answers quote your documents, with page citations.",
)

PROVIDER_SPECS: dict[str, ProviderSpec] = {
    OFFLINE_SPEC.id: OFFLINE_SPEC,
    "groq": ProviderSpec(
        id="groq",
        label="Groq",
        kind="openai",
        base_url="https://api.groq.com/openai/v1",
        models=(
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-120b",
            "qwen/qwen3-32b",
        ),
        default_model="llama-3.3-70b-versatile",
        key_env="GROQ_API_KEY",
        key_url="https://console.groq.com/keys",
        tagline="Fast and free tier. Copy a key from console.groq.com.",
    ),
    "deepseek": ProviderSpec(
        id="deepseek",
        label="DeepSeek",
        kind="openai",
        base_url="https://api.deepseek.com/v1",
        models=("deepseek-chat", "deepseek-reasoner"),
        default_model="deepseek-chat",
        key_env="DEEPSEEK_API_KEY",
        key_url="https://platform.deepseek.com/api_keys",
        tagline="Low cost. Copy a key from platform.deepseek.com.",
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI",
        kind="openai",
        base_url="https://api.openai.com/v1",
        models=("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"),
        default_model="gpt-4o-mini",
        key_env="OPENAI_API_KEY",
        key_url="https://platform.openai.com/api-keys",
        tagline="Copy a key from platform.openai.com.",
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Anthropic Claude",
        kind="anthropic",
        base_url="https://api.anthropic.com",
        models=("claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-1"),
        default_model="claude-sonnet-4-5",
        key_env="ANTHROPIC_API_KEY",
        key_url="https://console.anthropic.com/settings/keys",
        tagline="Copy a key from console.anthropic.com.",
    ),
    "gemini": ProviderSpec(
        id="gemini",
        label="Google Gemini",
        kind="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        models=("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"),
        default_model="gemini-2.5-flash",
        key_env="GEMINI_API_KEY",
        key_url="https://aistudio.google.com/apikey",
        tagline="Free tier. Copy a key from aistudio.google.com.",
    ),
    "ollama": ProviderSpec(
        id="ollama",
        label="Ollama (local)",
        kind="ollama",
        base_url="http://localhost:11434",
        models=("llama3.2", "qwen2.5", "mistral"),
        default_model="llama3.2",
        key_env="",
        key_url="https://ollama.com/download",
        tagline="Runs on your machine. Install Ollama, then run 'ollama pull llama3.2'.",
    ),
}

# Order used by the Settings screen.
PROVIDER_IDS: tuple[str, ...] = (
    "offline",
    "groq",
    "deepseek",
    "openai",
    "anthropic",
    "gemini",
    "ollama",
)

DEFAULT_PROVIDER = OFFLINE_SPEC.id


def get_spec(provider_id: str | None) -> ProviderSpec:
    """Return the spec for ``provider_id``, or the offline spec when unknown."""
    key = (provider_id or "").strip().lower()
    return PROVIDER_SPECS.get(key, OFFLINE_SPEC)


def provider_label(provider_id: str | None) -> str:
    """Return the human-readable label for a provider id."""
    return get_spec(provider_id).label
