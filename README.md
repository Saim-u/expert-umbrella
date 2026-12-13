# 📚 DocuChat — RAG Chatbot on Your Documents

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Click_Here-brightgreen?style=for-the-badge)](https://saim-doccu.streamlit.app/)
[![Python](https://img.shields.io/badge/python-3.10+-blue?style=for-the-badge&logo=python)]()
[![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)]()

> 💬 Ask questions about your PDFs, DOCX, or TXT files and get grounded answers with source citations.

## 🌐 Live Demo

Try the app here: **https://saim-doccu.streamlit.app/**

You can upload a PDF, DOCX, or TXT file and ask questions about it.

## 🔑 Offline by Default, Your Own Key on Request

DocuChat starts in **offline mode**. No key is needed, and nothing is sent to a
server. Retrieval, embeddings and the reranker run on your machine.

| Mode | Setup | Answer |
| :--- | :--- | :--- |
| **Offline** (default) | Do nothing | DocuChat quotes the closest passages and cites page numbers |
| **Your model** | Open ⚙ Settings, pick a provider, paste your key | The model writes a cited answer |
| **Ollama** | Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, pick Ollama in Settings | The local model writes a cited answer |

Providers in the Settings screen:

*   **Groq** — `GROQ_API_KEY`, key from [console.groq.com](https://console.groq.com/keys)
*   **DeepSeek** — `DEEPSEEK_API_KEY`, key from [platform.deepseek.com](https://platform.deepseek.com/api_keys)
*   **OpenAI** — `OPENAI_API_KEY`, key from [platform.openai.com](https://platform.openai.com/api-keys)
*   **Anthropic Claude** — `ANTHROPIC_API_KEY`, key from [console.anthropic.com](https://console.anthropic.com/settings/keys)
*   **Google Gemini** — `GEMINI_API_KEY`, key from [aistudio.google.com](https://aistudio.google.com/apikey)
*   **Ollama** — local, no key

Each provider has a model list. You can also type another model name. Keys
pasted in Settings stay in the browser session and are not written to disk. To
keep a key across restarts, put it in `.env` or in the Streamlit app secrets as
`LLM_PROVIDER` plus the key name above.

## 🎯 Problem & Solution

**Problem:** It takes a long time to find one detail inside personal documents such as PDF and DOCX files.

**Solution:** DocuChat is a RAG (retrieval-augmented generation) chatbot. It reads your documents and answers from their content. The answer comes with source citations, so you can check it. This reduces hallucination.

![DocuChat UI](docs/screenshot.png)

## 🚀 Key Features

*   **Document Q&A:** Chat with uploaded PDF, DOCX, and TXT files.
*   **Grounded Responses:** Answers are restricted to the provided context, with strict "I don't know" fallback.
*   **Source Citations:** Every answer lists the source file, page, and text snippet it came from.
*   **Streaming UI:** Three-pane workspace (documents, chat, document preview and citations) with token-by-token answers. The backend also exposes an SSE endpoint (`/ask/stream`).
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
                          |  Your model or  |
                          |  offline quotes |
                          +-----------------+
```

## 🧰 Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| Backend | FastAPI | High-performance API |
| Embeddings | sentence-transformers | Local, free text embeddings |
| Vector DB | ChromaDB | Persistent vector storage |
| LLM | Groq, DeepSeek, OpenAI, Claude, Gemini, Ollama | Grounded generation with your key |
| Offline | Keyword ranking | Cited quotes with no key |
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
3.  **Configure (optional):** Copy `.env.example` to `.env`. Leave it empty for offline mode, or set a provider key. You can also add a key at runtime in the app's ⚙ Settings screen.
4.  **Run:**
    ```bash
    # The Streamlit UI runs the RAG pipeline in-process, so this one command is enough:
    streamlit run frontend/app.py

    # Optional: the FastAPI backend for HTTP clients
    uvicorn backend.main:app --port 8000
    ```
5.  **(Optional) Load the demo documents:**
    ```bash
    python scripts/setup_demo_vectorstore.py
    ```
    This resets the vector store and ingests the files in `data/samples/` (6 chunks), so the app has data to answer from.

## 📊 Evaluation Results

`evaluation/eval_ragas.py` runs the real pipeline over `evaluation/sample_qa.json` and writes `evaluation/report.json` for manual review of answers and sources. It does not compute RAGAS metrics; the table below is a placeholder for a full RAGAS run. Install the optional evaluation packages first with `pip install -r requirements-eval.txt`.

| Metric | Score |
| --- | --- |
| Faithfulness | N/A (manual fallback used) |
| Answer Relevancy | N/A (manual fallback used) |
| Context Precision | N/A (manual fallback used) |
| Context Recall | N/A (manual fallback used) |

*Detailed report: `evaluation/report.json`*

## 🌐 Deployment

*   Live frontend: [saim-doccu.streamlit.app](https://saim-doccu.streamlit.app/) on Streamlit Community Cloud. The app runs offline by default. Each visitor can paste their own key in ⚙ Settings, or the owner can set `LLM_PROVIDER` and a provider key in the app secrets.
*   [Deploy Backend (Render)](docs/deploy_backend.md)
*   [Deploy Frontend (HF Spaces)](docs/deploy_frontend.md)

## 🧪 Testing

```bash
pytest -v
python -m compileall backend frontend scripts tests evaluation
```

`tests/` holds the test suite. The files in `scripts/` are manual check scripts, not pytest tests.

## 📝 License
MIT.
