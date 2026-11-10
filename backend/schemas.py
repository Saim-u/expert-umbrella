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


class DocumentInfo(BaseModel):
    """Metadata and statistics for an ingested document."""

    filename: str = Field(..., description="Source document filename.")
    chunk_count: int = Field(..., ge=0, description="Number of chunks stored for this document.")


class DocumentsResponse(BaseModel):
    """List of all ingested documents."""

    documents: list[DocumentInfo] = Field(default_factory=list, description="List of document metadata.")
    total_chunks: int = Field(..., ge=0, description="Total number of chunks across all documents.")


class DeleteResponse(BaseModel):
    """Outcome of deleting a document."""

    filename: str = Field(..., description="Filename of the deleted document.")
    deleted_chunks: int = Field(..., ge=0, description="Number of chunks removed.")
    status: str = Field(default="deleted", description="Outcome status.")


class ErrorResponse(BaseModel):
    """Standard error payload."""

    detail: str = Field(..., description="Human-readable error message.")
    code: str | None = Field(default=None, description="Optional internal error code.")


class Chunk(BaseModel):
    """A text chunk with source metadata, ready for embedding."""

    chunk_id: str = Field(..., description="Unique identifier (UUID4) for this chunk.")
    text: str = Field(..., min_length=1, description="Chunk text with surrounding whitespace removed.")
    filename: str = Field(..., description="Source document filename.")
    page: int = Field(..., ge=1, description="1-based page number within the source document.")
    char_start: int = Field(..., ge=0, description="Start character offset within the page text.")
    char_end: int = Field(..., ge=0, description="End character offset within the page text.")
    chunk_index: int = Field(..., ge=0, description="Sequential chunk index across the whole document.")


class IngestionResult(BaseModel):
    """Outcome of ingesting a single document."""

    filename: str = Field(..., description="Source document filename.")
    num_pages: int = Field(..., ge=0, description="Number of pages read from the document.")
    num_chunks: int = Field(..., ge=0, description="Number of chunks produced.")
    chunks: list[Chunk] = Field(default_factory=list, description="Chunks ready for embedding.")
    warnings: list[str] = Field(default_factory=list, description="Non-fatal ingestion warnings.")
