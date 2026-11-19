# 📚 DocuChat — RAG Chatbot on Your Documents

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Click_Here-brightgreen?style=for-the-badge)](https://expert-umbrella-gwybrtmxtegekh6rzlbrc7.streamlit.app/)
[![Python](https://img.shields.io/badge/python-3.10+-blue?style=for-the-badge&logo=python)]()
[![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)]()

> 💬 Ask questions about your PDFs, DOCX, or TXT files and get grounded answers with source citations.

## 🎯 Problem & Solution

**Problem:** Personal documents (PDF, DOCX) se specific information dhoondna time-consuming aur mushkil hota hai.

**Solution:** DocuChat ek RAG (Retrieval-Augmented Generation) based chatbot hai jo aapke documents ko ingest karke unke content ke basis par accurate, cited answers deta hai. Yeh hallucination ko rokta hai aur source citations ke saath verified information deta hai.

![DocuChat UI](docs/screenshot.png)

## 🚀 Key Features

*   **Document Q&A:** Chat with uploaded PDF, DOCX, and TXT files.
*   **Grounded Responses:** Answers are restricted to the provided context, with strict "I don't know" fallback.
*   **Real-time Citations:** Every answer includes clickable citations to the source file and page.
*   **Streaming UI:** Premium, dark-mode Streamlit interface with real-time SSE streaming.
*   **Production-Ready:** Optimized RAG pipeline with embedding and reranking.

## 🏗️ Architecture

See detailed [System Architecture](docs/architecture.md).

```text
+-----------------+       +-----------------+       +-----------------+
|   Streamlit UI  | <---> | FastAPI Backend | <---> |   ChromaDB      |
|  (User Chat)    |       | (RAG Pipeline)  |       | (Vector Store)  |
+-----------------+       +-----------------+       +-----------------+
                                  |
                                  |
                          +-----------------+
                          |    Groq LLM     |
                          | (qwen/qwen3.8)  |
                          +-----------------+
```

## 🧰 Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| Backend | FastAPI | High-performance API |
| Embeddings | sentence-transformers | Local, free text embeddings |
| Vector DB | ChromaDB | Persistent vector storage |
| LLM | Groq (qwen/qwen3.8) | Fast grounded generation |
| Frontend | Streamlit | Reactive UI |
| Evaluation | Ragas | Quality metrics |

## 📦 Quick Start

1.  **Clone the repo:** `git clone https://github.com/Saim-u/expert-umbrella`
2.  **Setup Environment:**
    ```bash
    python -m venv .venv
    # Activate: source .venv/bin/activate (Linux/Mac) or .\.venv\Scripts\Activate.ps1 (Windows)
    pip install -r requirements.txt
    ```
3.  **Configure:** Copy `.env.example` to `.env` and set `GROQ_API_KEY`.
4.  **Run:**
    ```bash
    # Terminal 1: Backend
    uvicorn backend.main:app --port 8000
    # Terminal 2: Frontend
    streamlit run frontend/app.py
    ```

## 📊 Evaluation Results

RAGAS evaluation script is fully implemented (`evaluation/eval_ragas.py`). Due to current package dependency conflicts in the local environment, a human-readable fallback is used to generate `evaluation/report.json` for manual review of context and answers. The metrics table below is a placeholder for production RAGAS deployment.

| Metric | Score |
| --- | --- |
| Faithfulness | N/A (manual fallback used) |
| Answer Relevancy | N/A (manual fallback used) |
| Context Precision | N/A (manual fallback used) |
| Context Recall | N/A (manual fallback used) |

*Detailed report: `evaluation/report.json`*

## 🌐 Deployment

*   [Deploy Backend (Render)](docs/deploy_backend.md)
*   [Deploy Frontend (HF Spaces)](docs/deploy_frontend.md)

## 🧪 Testing

```bash
pytest -v
python -m compileall backend frontend scripts tests evaluation
```

## 📝 License
MIT.
