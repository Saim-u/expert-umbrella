"""Mocked unit tests for the DocuChat FastAPI backend."""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.config import settings
from backend.schemas import QuestionRequest


@pytest.fixture
def mock_pipeline():
    """Mock the RAG pipeline to avoid API calls."""
    with patch("backend.main.get_pipeline") as mock:
        pipeline = MagicMock()
        # Mock non-streaming answer
        pipeline.answer.return_value = {
            "answer": "This is a mocked answer.",
            "sources": [
                {
                    "filename": "test.pdf",
                    "page": 1,
                    "snippet": "mocked snippet",
                    "rerank_score": 0.95,
                }
            ],
            "provider": "mock",
            "model": "test-model",
        }
        # Mock streaming answer
        pipeline.stream_answer.return_value = iter(
            [
                {"type": "sources", "sources": []},
                {"type": "token", "token": "Hello"},
                {"type": "token", "token": " world"},
                {"type": "done", "provider": "mock", "model": "test-model"},
            ]
        )
        mock.return_value = pipeline
        yield pipeline


@pytest.fixture
def mock_vs(tmp_path):
    """Mock the vector store using a temporary directory."""
    from backend.vectorstore import VectorStore

    # Point settings to temp path
    test_persist = tmp_path / "chroma"
    test_uploads = tmp_path / "uploads"
    test_persist.mkdir(exist_ok=True)
    test_uploads.mkdir(exist_ok=True)

    vs = VectorStore(persist_dir=str(test_persist), collection_name="test_api_docs")

    with patch("backend.main.get_vectorstore", return_value=vs), \
         patch("backend.vectorstore.get_vectorstore", return_value=vs), \
         patch.object(settings, "chroma_persist_dir", str(test_persist)), \
         patch.object(settings, "upload_dir", str(test_uploads)):
        yield vs


@pytest.fixture
def client(mock_vs):
    """Test client with mocked vector store."""
    return TestClient(app)


def test_root(client):
    """GET / returns welcome message."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == settings.api_title


def test_health(client):
    """GET /health returns status and stats."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "total_chunks" in data
    assert "llm_provider" in data


def test_upload_unsupported_type(client):
    """POST /upload with invalid extension returns 400."""
    response = client.post(
        "/upload",
        files={"file": ("test.exe", b"fake binary", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_upload_too_large(client):
    """POST /upload exceeding size limit returns 413."""
    with patch.object(settings, "max_upload_mb", 0):  # 0 MB limit
        response = client.post(
            "/upload",
            files={"file": ("test.txt", b"some content", "text/plain")},
        )
        assert response.status_code == 413
        assert "File too large" in response.json()["detail"]


def test_upload_success(client):
    """POST /upload with valid text file returns 200."""
    response = client.post(
        "/upload",
        files={"file": ("test.txt", b"This is a test file content.", "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "test.txt"
    assert data["chunks_added"] >= 1


def test_upload_idempotent(client):
    """Uploading the same file twice replaces chunks (idempotent)."""
    # First upload
    client.post(
        "/upload",
        files={"file": ("idempotent.txt", b"First version", "text/plain")},
    )
    initial_chunks = client.get("/health").json()["total_chunks"]

    # Second upload (same name)
    client.post(
        "/upload",
        files={"file": ("idempotent.txt", b"Second version", "text/plain")},
    )
    final_chunks = client.get("/health").json()["total_chunks"]

    assert final_chunks == initial_chunks


def test_documents_list(client):
    """GET /documents returns uploaded files."""
    client.post(
        "/upload",
        files={"file": ("doc1.txt", b"This is sufficient document content for ingestion.", "text/plain")},
    )
    response = client.get("/documents")
    assert response.status_code == 200
    docs = [d["filename"] for d in response.json()["documents"]]
    assert "doc1.txt" in docs


def test_delete_document(client):
    """DELETE /documents/{filename} removes chunks."""
    client.post(
        "/upload",
        files={"file": ("delete_me.txt", b"This is sufficient document content for ingestion.", "text/plain")},
    )
    response = client.delete("/documents/delete_me.txt")
    assert response.status_code == 200
    assert response.json()["deleted_chunks"] > 0

    # Verify gone
    docs_resp = client.get("/documents")
    docs = [d["filename"] for d in docs_resp.json()["documents"]]
    assert "delete_me.txt" not in docs


def test_delete_nonexistent(client):
    """DELETE nonexistent document returns 404."""
    response = client.delete("/documents/ghost.txt")
    assert response.status_code == 404


def test_ask_success(client, mock_pipeline):
    """POST /ask returns a mocked answer."""
    response = client.post("/ask", json={"question": "What is the meaning of life?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "This is a mocked answer."
    assert len(data["sources"]) == 1


def test_ask_validation(client):
    """POST /ask with empty question returns 422 (Pydantic validation)."""
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_stream(client, mock_pipeline):
    """POST /ask/stream returns SSE events."""
    response = client.post("/ask/stream", json={"question": "Tell me a story."})
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    
    lines = [line for line in response.iter_lines() if line]
    assert len(lines) >= 3
    assert 'data: {"type": "sources"' in lines[0]
    assert 'data: {"type": "token", "token": "Hello"}' in lines[1]
    assert 'data: {"type": "done"' in lines[-1]
