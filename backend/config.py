"""Typed application settings loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.providers import PROVIDER_SPECS

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime configuration for the DocuChat backend."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM. DocuChat is offline by default; a provider needs a key or a
    # local Ollama server. The app Settings screen can override these.
    llm_provider: str = "offline"
    llm_api_key: str = ""
    llm_model: str = ""
    groq_api_key: str = ""
    use_ollama: bool = False
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Chunking
    chunk_size: int = Field(default=512, gt=0)
    chunk_overlap: int = Field(default=64, ge=0)

    # Retrieval
    top_k_retrieve: int = Field(default=5, ge=1)
    top_k_rerank: int = Field(default=3, ge=1)

    # Chroma
    chroma_persist_dir: str = "./vectorstore"
    chroma_collection: str = "documents"

    # API
    max_upload_mb: int = 25
    api_title: str = "DocuChat API"
    api_version: str = "1.0.0"
    cors_origins: str = "*"

    # Paths
    upload_dir: str = "./data/uploads"

    @model_validator(mode="after")
    def _validate_settings(self) -> Settings:
        """Reject chunking and retrieval combinations that cannot work."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.top_k_rerank > self.top_k_retrieve:
            raise ValueError("top_k_rerank must be less than or equal to top_k_retrieve")
        return self

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse the CORS origins string into a list of origins."""
        return (
            ["*"]
            if self.cors_origins.strip() == "*"
            else [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        )

    def key_for(self, provider_id: str) -> str:
        """Return the API key for a provider from settings or the environment."""
        spec = PROVIDER_SPECS.get((provider_id or "").strip().lower())
        if spec is None or not spec.key_env:
            return ""
        if self.llm_api_key.strip():
            return self.llm_api_key.strip()
        if spec.id == "groq" and self.groq_api_key.strip():
            return self.groq_api_key.strip()
        return (os.environ.get(spec.key_env) or "").strip()

    def model_for(self, provider_id: str) -> str:
        """Return the configured model, using it only for the chosen provider."""
        if (provider_id or "").strip().lower() != self.llm_provider.strip().lower():
            return ""
        return self.llm_model.strip()

    @property
    def groq_key_configured(self) -> bool:
        """Whether a non-empty Groq API key is configured."""
        return bool(self.groq_api_key.strip())

    @property
    def chroma_path(self) -> Path:
        """Absolute path to the persistent ChromaDB directory."""
        return self._resolve_path(self.chroma_persist_dir)

    @property
    def upload_path(self) -> Path:
        """Absolute path to the uploads directory."""
        return self._resolve_path(self.upload_dir)

    @staticmethod
    def _resolve_path(raw: str) -> Path:
        """Resolve a configured path against the project root when relative."""
        path = Path(raw).expanduser()
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


settings = Settings()
