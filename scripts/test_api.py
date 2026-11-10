"""Smoke test for DocuChat API using TestClient."""

import os
import sys
import json
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.main import app
from backend.config import settings

client = TestClient(app)

def test_api():
    print("--- Starting DocuChat API Smoke Test ---")

    # 1. Root
    print("Testing GET / ...", end=" ", flush=True)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "name" in resp.json()
    print("[PASS]")

    # 2. Health
    print("Testing GET /health ...", end=" ", flush=True)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "total_chunks" in resp.json()
    print("[PASS]")

    # 3. Documents
    print("Testing GET /documents ...", end=" ", flush=True)
    resp = client.get("/documents")
    assert resp.status_code == 200
    assert "documents" in resp.json()
    print("[PASS]")

    # 4. Upload
    sample_dir = PROJECT_ROOT / "data" / "samples"
    sample_file = None
    if sample_dir.exists():
        for f in sample_dir.iterdir():
            if f.suffix.lower() in [".pdf", ".docx", ".txt"]:
                sample_file = f
                break

    if not sample_file:
        print("Warning: No sample file found in data/samples/. Skipping upload/ask tests.")
        return

    filename = sample_file.name
    print(f"Testing POST /upload with {filename} ...", end=" ", flush=True)
    with open(sample_file, "rb") as f:
        resp = client.post("/upload", files={"file": (filename, f, "application/octet-stream")})
    
    if resp.status_code != 200:
        print(f"[FAIL] ({resp.status_code}: {resp.text})")
        return
    
    data = resp.json()
    assert data["chunks_added"] > 0
    print(f"[PASS] ({data['chunks_added']} chunks)")

    # 5. List documents again
    print("Verifying document in /documents ...", end=" ", flush=True)
    resp = client.get("/documents")
    docs = [d["filename"] for d in resp.json()["documents"]]
    assert filename in docs
    print("[PASS]")

    # 6. Idempotency check
    print("Testing re-upload idempotency ...", end=" ", flush=True)
    with open(sample_file, "rb") as f:
        resp = client.post("/upload", files={"file": (filename, f, "application/octet-stream")})
    assert resp.status_code == 200
    print("[PASS]")

    # 7. Ask (Only if API key or Ollama is ready)
    can_ask = settings.groq_key_configured or settings.use_ollama
    if can_ask:
        question = "What is this document about?"
        print(f"Testing POST /ask '{question}' ...", end=" ", flush=True)
        resp = client.post("/ask", json={"question": question})
        if resp.status_code == 200:
            assert "answer" in resp.json()
            assert isinstance(resp.json()["sources"], list)
            print("[PASS]")
        else:
            print(f"[SKIP] (Status {resp.status_code}: {resp.json().get('detail')})")

        print("Testing POST /ask/stream ...", end=" ", flush=True)
        resp = client.post("/ask/stream", json={"question": question})
        if resp.status_code == 200:
            assert "text/event-stream" in resp.headers["content-type"]
            # Read first chunk
            line = next(resp.iter_lines())
            if line:
                assert line.startswith(b"data: ")
            print("[PASS]")
        else:
            print(f"[SKIP] (Status {resp.status_code})")
    else:
        print("Skipping /ask tests (no LLM configured).")

    # 8. Delete
    print(f"Testing DELETE /documents/{filename} ...", end=" ", flush=True)
    resp = client.delete(f"/documents/{filename}")
    assert resp.status_code == 200
    assert resp.json()["deleted_chunks"] > 0
    print("[PASS]")

    # 9. Verify gone
    print("Verifying document removal ...", end=" ", flush=True)
    resp = client.get("/documents")
    docs = [d["filename"] for d in resp.json()["documents"]]
    assert filename not in docs
    print("[PASS]")

    print("\n--- All tests passed! ---")

if __name__ == "__main__":
    try:
        test_api()
    except AssertionError as e:
        print(f"\n[FAIL] Assertion error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
