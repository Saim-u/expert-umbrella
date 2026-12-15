# Backend Deployment (Render)

DocuChat backend is a FastAPI application.

1.  **Create a new Web Service** on Render.
2.  **Connect** your GitHub repository.
3.  **Environment Variables**:
    *   `GROQ_API_KEY`: Your Groq API key.
    *   `LLM_PROVIDER`: `groq`
    *   `USE_OLLAMA`: `false`
    *   `LLM_MODEL`: `llama-3.3-70b-versatile`
4.  **Build Command**: `pip install -r requirements.txt`
5.  **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port 8000`

Use a current Groq model such as `llama-3.3-70b-versatile`,
`llama-3.1-8b-instant`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, or
`qwen/qwen3-32b`. Old names such as `qwen/qwen3.8-27b` are not valid on Groq
and are replaced with the default model.

*Note: Free tier Render instances spin down after inactivity and do not persist ChromaDB data. For persistent storage, consider using a managed vector database like Pinecone or MongoDB.*
