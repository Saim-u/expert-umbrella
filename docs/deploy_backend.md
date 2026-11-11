# Backend Deployment (Render)

DocuChat backend is a FastAPI application.

1.  **Create a new Web Service** on Render.
2.  **Connect** your GitHub repository.
3.  **Environment Variables**:
    *   `GROQ_API_KEY`: Your Groq API key.
    *   `USE_OLLAMA`: `false`
    *   `LLM_MODEL`: `qwen/qwen3.8-27b`
4.  **Build Command**: `pip install -r requirements.txt`
5.  **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port 8000`

*Note: Free tier Render instances spin down after inactivity and do not persist ChromaDB data. For persistent storage, consider using a managed vector database like Pinecone or MongoDB.*
