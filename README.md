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

## 🌐 API Reference

| Method | Path | Body | Returns | Notes |
| --- | --- | --- | --- | --- |
| GET | `/` | — | JSON | Welcome/info |
| GET | `/health` | — | HealthResponse | Status + chunks + provider |
| POST | `/upload` | multipart file | UploadResponse | .pdf/.docx/.txt, <=25MB |
| GET | `/documents` | — | DocumentsResponse | All ingested files + chunk counts |
| DELETE | `/documents/{filename}` | — | DeleteResponse | Remove file's chunks |
| POST | `/ask` | `QuestionRequest` | AnswerResponse | Non-streaming |
| POST | `/ask/stream` | `QuestionRequest` | SSE `text/event-stream` | Streaming |

### Running the API

```bash
uvicorn backend.main:app --reload --port 8000
# open http://127.0.0.1:8000/docs
```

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

## 📥 Ingestion Pipeline

Phase 2 provides a text-only ingestion pipeline. It performs no embedding, vector-store, or LLM work.

### Supported formats

| Format | Loader | Page behavior |
| --- | --- | --- |
| PDF | `pypdf` | One page per PDF page (1-indexed). Pages with fewer than 20 extractable characters are skipped and reported as warnings. |
| DOCX | `python-docx` | The whole document is treated as page 1, with paragraph breaks preserved. |
| TXT | built-in | The whole file is treated as page 1; UTF-8 with a Latin-1 fallback. |

### Chunking strategy

- `RecursiveCharacterTextSplitter` from `langchain-text-splitters`
- Chunk size: `512` characters (configurable via `CHUNK_SIZE`)
- Chunk overlap: `64` characters (configurable via `CHUNK_OVERLAP`)
- Separators: paragraph, line, sentence, word, then character
- Empty chunks are dropped and each chunk's text is stripped

### Chunk metadata

Every chunk preserves:

- `chunk_id` — UUID4
- `filename`
- `page` — 1-indexed
- `char_start` / `char_end` — character offsets within the page text
- `chunk_index` — sequential index across the whole document

### Testing ingestion

```bash
python scripts/test_chunking.py
pytest tests/test_ingest.py -v
```

The smoke test uses the first supported file placed in `data/samples/`.

## 🧠 Embeddings & Vector Store

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding size: 384 dimensions, normalized for cosine similarity
- Vector store: ChromaDB `PersistentClient` writing to `./vectorstore/`
- Collection: `documents` (configurable via `CHROMA_COLLECTION`)
- Idempotent re-ingestion: existing chunks for a filename are replaced, then written with `upsert()`, so re-ingesting a file does not duplicate its data

### Testing embeddings and storage

```bash
python scripts/test_vectorstore.py
pytest tests/test_vectorstore.py -v
```

The smoke test resets the store (interactive prompt or `--force`), ingests the first supported file in `data/samples/`, runs sample similarity queries, verifies idempotency, and tests deletion.

## 🔍 Retrieval & RAG Core

- Two-stage retrieval: embed → Chroma top-5 → cross-encoder re-rank → top-3
- LLM: Groq llama-3.3-70b-versatile (default) or Ollama llama3.2 (fallback)
- Strict RAG prompt + "I don't know" fallback for missing info
- Citations: filename + page returned per source
- Streaming: emits sources → tokens → done events

### Testing retrieval & RAG

```bash
python scripts/test_rag.py
pytest tests/test_retriever.py tests/test_llm.py tests/test_rag_pipeline.py -v
```

## 💬 Frontend (Streamlit)

The Streamlit UI communicates with the FastAPI backend over HTTP, supporting real-time chat streaming via Server-Sent Events (SSE), document uploading, document management, and collapsible source citations.

### Running the Frontend & Backend

Open two terminal windows:

```bash
# Terminal 1: Start FastAPI backend
uvicorn backend.main:app --reload --port 8000
```

```bash
# Terminal 2: Start Streamlit frontend
streamlit run frontend/app.py
```

- Default backend URL: `http://127.0.0.1:8000` (can be overridden via `API_BASE_URL` environment variable).
- Open browser at `http://localhost:8501`.

![DocuChat UI](docs/screenshot.png)
*(Add screenshot after first successful run)*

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

- Ingestion, embeddings, retrieval, and UI are fully implemented (Phases 1–6). Evaluation (Phase 7) remains.
- Scanned/image-only PDFs would require OCR, which is not planned for the initial release.
- Answer quality depends on document quality and the configured chunk size.
- Groq free-tier rate limits apply; Ollama is a slower local fallback.
- Single-user, local-first design — no authentication or multi-tenancy.

## 📄 License

MIT License.
