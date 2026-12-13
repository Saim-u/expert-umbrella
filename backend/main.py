"""DocuChat FastAPI backend implementation."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from backend.config import settings
from backend.ingest import SUPPORTED_EXTENSIONS
from backend.llm import get_llm_client
from backend.rag_pipeline import get_pipeline
from backend.schemas import (
    AnswerResponse,
    DeleteResponse,
    DocumentInfo,
    DocumentsResponse,
    HealthResponse,
    QuestionRequest,
    SourceCitation,
    UploadResponse,
)
from backend.vectorstore import get_vectorstore, ingest_and_store

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle events for the FastAPI application."""
    vs = get_vectorstore()
    stats = vs.stats()
    try:
        llm = get_llm_client()
        provider = llm.provider
        model = llm.model_name
    except Exception:
        provider = "unconfigured"
        model = "none"

    logger.info(
        "DocuChat API starting: provider=%s, model=%s, chunks=%d",
        provider,
        model,
        stats["total_chunks"],
    )
    yield
    logger.info("DocuChat API shutting down")


app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    lifespan=lifespan,
)

# CORS configuration. Browsers reject a wildcard origin together with
# credentials, so credentials are only enabled for explicit origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=settings.cors_origins.strip() != "*",
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Structured request logging with duration and unique ID."""
    request_id = str(uuid.uuid4())[:8]
    start_time = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # Re-raise to be caught by global exception handler
        raise

    duration_ms = (time.perf_counter() - start_time) * 1000
    logger.info(
        "rid=%s %s %s status=%d %.1fms",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/", tags=["General"])
async def root():
    """Welcome endpoint with basic API info."""
    return {
        "name": settings.api_title,
        "version": settings.api_version,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health():
    """Service health and statistics."""
    vs = get_vectorstore()
    try:
        llm = get_llm_client()
        provider = llm.provider
    except Exception:
        provider = "unconfigured"

    return HealthResponse(
        status="ok",
        total_chunks=vs.stats()["total_chunks"],
        llm_provider=provider,
    )


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """Upload and ingest a document (.pdf, .docx, or .txt)."""
    # Validate extension
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {allowed}",
        )

    # Read and check size
    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {settings.max_upload_mb} MB)",
        )

    # Sanitize and save
    safe_name = Path(file.filename or "uploaded_file").name
    upload_path = settings.upload_path
    upload_path.mkdir(parents=True, exist_ok=True)
    dest_path = upload_path / safe_name

    try:
        dest_path.write_bytes(content)
    except OSError as e:
        logger.error("Failed to write uploaded file: %s", e)
        raise HTTPException(status_code=500, detail="Could not save uploaded file")

    # Run ingestion in a thread
    try:
        result = await asyncio.to_thread(ingest_and_store, dest_path)
    except Exception as e:
        logger.exception("Ingestion failed for %s", safe_name)
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")

    if result.get("chunks_added", 0) == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Ingestion produced no chunks. The file might be empty or unreadable.",
        )

    return UploadResponse(
        filename=safe_name,
        chunks_added=result["chunks_added"],
        status="success",
    )


@app.get("/documents", response_model=DocumentsResponse, tags=["Documents"])
async def list_documents():
    """Return all ingested documents and their chunk counts."""
    vs = get_vectorstore()
    docs = await asyncio.to_thread(vs.list_documents)
    return DocumentsResponse(
        documents=[DocumentInfo(**d) for d in docs],
        total_chunks=vs.stats()["total_chunks"],
    )


@app.delete("/documents/{filename}", response_model=DeleteResponse, tags=["Documents"])
async def delete_document(filename: str):
    """Remove all chunks associated with a filename."""
    safe_name = Path(filename).name
    vs = get_vectorstore()
    deleted_chunks = await asyncio.to_thread(vs.delete_by_filename, safe_name)

    if deleted_chunks == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{safe_name}' not found in the vector store.",
        )

    # Optional best-effort file removal
    try:
        file_path = settings.upload_path / safe_name
        if file_path.exists():
            file_path.unlink()
    except Exception:
        logger.warning("Could not delete physical file for '%s'", safe_name)

    return DeleteResponse(
        filename=safe_name,
        deleted_chunks=deleted_chunks,
        status="deleted",
    )


@app.post("/ask", response_model=AnswerResponse, tags=["RAG"])
async def ask_question(body: QuestionRequest):
    """Non-streaming question-answering."""
    pipeline = get_pipeline()
    try:
        result = await asyncio.to_thread(pipeline.answer, body.question)
    except RuntimeError as e:
        # Specifically handle rate limits or configuration errors from the LLM
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("RAG pipeline error")
        raise HTTPException(status_code=500, detail="Internal error while processing question")

    return AnswerResponse(
        answer=result["answer"],
        sources=[SourceCitation(**s) for s in result["sources"]],
    )


@app.post("/ask/stream", tags=["RAG"])
async def ask_question_stream(body: QuestionRequest):
    """Streaming question-answering via Server-Sent Events (SSE)."""

    async def event_generator() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[Any] = asyncio.Queue()
        sentinel = object()
        loop = asyncio.get_running_loop()

        def run_pipeline():
            try:
                pipeline = get_pipeline()
                for event in pipeline.stream_answer(body.question):
                    asyncio.run_coroutine_threadsafe(queue.put(event), loop)
            except Exception as e:
                logger.exception("Pipeline streaming thread failed")
                asyncio.run_coroutine_threadsafe(
                    queue.put({"type": "error", "detail": str(e)}), loop
                )
            finally:
                asyncio.run_coroutine_threadsafe(queue.put(sentinel), loop)

        # Run the blocking generator in a thread
        loop.run_in_executor(None, run_pipeline)

        try:
            while True:
                event = await queue.get()
                if event is sentinel:
                    break
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.exception("SSE event generation failed")
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle FastAPI HTTP exceptions with a clean JSON response."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Generic error handler to prevent stack trace leakage."""
    logger.exception("Unhandled server error")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )
