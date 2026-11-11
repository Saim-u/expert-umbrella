# Frontend Deployment (HuggingFace Spaces)

DocuChat frontend is a Streamlit application.

1.  **Create a new Space** on HuggingFace.
2.  **Select Streamlit** as the SDK.
3.  **Upload** your repository files.
4.  **Set Secrets**:
    *   `API_BASE_URL`: The URL of your deployed FastAPI backend (e.g., `https://your-backend-app.onrender.com`).
5.  **Run**: HuggingFace will automatically install dependencies from `requirements.txt` and start the app.
