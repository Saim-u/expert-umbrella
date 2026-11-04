# DocuChat — RAG Chatbot on Your Documents

> **Status:** Phase 1 of 7 — project scaffold and configuration complete. Ingestion, embeddings, retrieval, and the UI arrive in later phases.

Upload PDFs, DOCX, or TXT files and ask questions in plain English. Every answer is grounded in your documents and cites the filename and page it came from.

## 🚀 Live Demo (coming soon)

- Backend on Render: _placeholder_
- Frontend on Hugging Face Spaces: _placeholder_

## ✨ Features

- 📄 **Multi-format ingestion** — PDF, DOCX, and TXT support (Phase 2)
- ✂️ **Configurable chunking** — chunk size and overlap from `.env` (Phase 2)
- 🧠 **Local embeddings** — `all-MiniLM-L6-v2` via sentence-transformers (Phase 3)
- 🗂️ **Persistent vector store** — local ChromaDB collection (Phase 3)
- 🔍 **Retrieval + reranking** — top-k search refined by a cross-encoder (Phase 4)
- 💬 **Grounded answers** — Groq `llama-3.3-70b-versatile` with Ollama fallback (Phase 4)
- 📌 **Citations** — every answer references filename and page (Phase 4)
- 🖥️ **Streamlit chat UI** — upload documents and inspect sources (Phase 6)
- 📊 **RAG evaluation** — Ragas metrics on a small QA dataset (Phase 7)

## 🏗️ Architecture (diagram placeholder)

```text
┌─────────────┐     HTTP      ┌─────────────┐     ┌────────────────────────────┐
│ Streamlit   │ ────────────> │ FastAPI     │ ──> │ RAG pipeline               │
│ frontend    │ <──────────── │ backend     │     │ retrieve → rerank → prompt │
└─────────────┘     JSON      └─────────────┘     └───────────┬────────────────┘
                                                              │
                                    ┌─────────────────────────┼──────────────────┐
                                    ▼                         ▼                  ▼
                              ChromaDB (local)        Groq / Ollama      Uploaded files
```

_Diagram will be finalized in Phase 7._

## 🧰 Tech Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Backend API | FastAPI + Uvicorn | REST endpoints for upload and chat |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) | Free, local text embeddings |
| Vector DB | ChromaDB (persistent, local) | Chunk storage and similarity search |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Refine retrieved candidates |
| LLM | Groq `llama-3.3-70b-versatile` | Fast free-tier grounded generation |
| LLM fallback | Ollama `llama3.2` | Offline/local generation |
| Frontend | Streamlit | Upload and chat interface |
| Evaluation | Ragas | Faithfulness and relevance metrics |
| Testing | pytest + httpx | Unit and API tests |
| Deployment | Render + Hugging Face Spaces | Hosting without Docker |

## 📦 Installation

**Prerequisites:** Python 3.11+, `pip`, and a free [Groq API key](https://console.groq.com). Ollama is optional.

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

## 🔑 Environment Variables

Copy `.env.example` to `.env` and fill in the values you need.

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | — | Yes (unless using Ollama) | Free API key from console.groq.com |
| `USE_OLLAMA` | `false` | No | Use a local Ollama server instead of Groq |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | No | Groq model name |
| `OLLAMA_MODEL` | `llama3.2` | No | Local Ollama model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | No | Ollama server URL |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | No | Embedding model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | No | Reranker model |
| `CHUNK_SIZE` | `512` | No | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | No | Overlap between adjacent chunks |
| `TOP_K_RETRIEVE` | `5` | No | Candidates pulled from ChromaDB |
| `TOP_K_RERANK` | `3` | No | Candidates kept after reranking |
| `CHROMA_PERSIST_DIR` | `./vectorstore` | No | Persistent ChromaDB directory |
| `CHROMA_COLLECTION` | `documents` | No | ChromaDB collection name |
| `UPLOAD_DIR` | `./data/uploads` | No | Uploaded file storage |

## 🏃 Running Locally

### Phase 1 verification (current)

Run these exact commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate.bat     # Windows
pip install -r requirements.txt
cp .env.example .env             # then fill GROQ_API_KEY
python scripts/verify_setup.py
```

On Windows, use `Copy-Item .env.example .env` in place of `cp`. Expected output ends with `[OK] Phase 1 setup looks good.`

> **Note:** `backend/main.py` is a placeholder until Phase 5. Once the API exists, start it with `uvicorn backend.main:app --reload`; the UI will run with `streamlit run frontend/app.py`.

## 📊 Evaluation Results (coming soon)

Phase 7 will evaluate retrieval and answer quality with Ragas:

- Faithfulness
- Answer relevancy
- Context precision
- Context recall

Results will be written to `evaluation/report.json`.

## 🧪 Testing

The `tests/` folder and `scripts/test_*.py` smoke tests are scaffolded and will be filled in as features land.

```bash
pytest
python scripts/verify_setup.py
```

## ⚠️ Known Limitations

- Ingestion, embeddings, retrieval, and the UI are **not implemented yet** (Phases 2–6).
- Scanned/image-only PDFs would require OCR, which is not planned for the initial release.
- Answer quality depends on document quality and the configured chunk size.
- Groq free-tier rate limits apply; Ollama is a slower local fallback.
- Single-user, local-first design — no authentication or multi-tenancy.

## 📄 License

MIT License.
