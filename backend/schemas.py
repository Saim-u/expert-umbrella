"""Pydantic request and response schemas for the DocuChat API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Result of ingesting an uploaded document."""

    filename: str = Field(..., description="Original filename of the uploaded document.")
    chunks_added: int = Field(..., ge=0, description="Number of chunks added to the vector store.")
    status: str = Field(default="success", description="Outcome of the ingestion request.")


class QuestionRequest(BaseModel):
    """Payload for asking a question about the ingested documents."""

    question: str = Field(..., min_length=1, description="Natural-language question (must not be empty).")


class SourceCitation(BaseModel):
    """A single grounding source used to support an answer."""

    filename: str = Field(..., description="Document the evidence came from.")
    page: int = Field(..., ge=1, description="1-based page number of the evidence.")
    snippet: str = Field(..., description="Short excerpt from the source document.")


class AnswerResponse(BaseModel):
    """Grounded answer plus the sources it was derived from."""

    answer: str = Field(..., description="Answer generated from retrieved document context.")
    sources: list[SourceCitation] = Field(
        default_factory=list,
        description="Citations that support the answer.",
    )


class HealthResponse(BaseModel):
    """Basic service health and index statistics."""

    status: str = Field(default="ok", description="Service status, e.g. 'ok'.")
    total_chunks: int = Field(..., ge=0, description="Number of chunks currently stored.")
    llm_provider: str = Field(..., description="Active LLM provider: 'groq' or 'ollama'.")
