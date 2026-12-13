from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.config import settings
from backend.llm import reset_llm_client
from backend.rag_pipeline import get_pipeline
from backend.vectorstore import get_vectorstore, ingest_and_store

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="DocuChat | AI Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PREMIUM GLASSMORPHISM CSS
# ==========================================
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #09090B;
        --primary: #F97316;
        --text: #F8FAFC;
        --muted: #94A3B8;
        --glass: rgba(255, 255, 255, 0.03);
        --glass-border: rgba(255, 255, 255, 0.08);
    }

    /* Force Global Font & Background */
    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif !important;
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }

    /* Background Glowing Orbs */
    .stApp::before {
        content: "";
        position: absolute;
        width: 600px; height: 600px;
        background: radial-gradient(circle, rgba(249,115,22,0.15) 0%, rgba(0,0,0,0) 70%);
        top: 20%; left: 30%;
        z-index: -1; pointer-events: none;
    }
    .stApp::after {
        content: "";
        position: absolute;
        width: 500px; height: 500px;
        background: radial-gradient(circle, rgba(14,165,233,0.1) 0%, rgba(0,0,0,0) 70%);
        bottom: 10%; right: 10%;
        z-index: -1; pointer-events: none;
    }

    /* Hide default Streamlit elements but KEEP Sidebar Toggle */
    #MainMenu, footer { visibility: hidden !important; }
    header { background: transparent !important; }
    [data-testid="collapsedControl"] { display: flex !important; color: white !important; }

    /* Sidebar Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(15, 17, 26, 0.6) !important;
        backdrop-filter: blur(20px) !important;
        border-right: 1px solid var(--glass-border) !important;
    }
    [data-testid="stSidebar"] * { color: var(--text) !important; }

    /* Hide Avatars */
    [data-testid="stChatMessageAvatarUser"], 
    [data-testid="stChatMessageAvatarAssistant"] { display: none !important; }

    /* Chat Bubbles */
    [data-testid="stChatMessage"] {
        background: transparent !important;
        padding: 0 !important;
        border: none !important;
    }
    [data-testid="stChatMessageAssistant"] [data-testid="stChatMessageContent"] {
        background: var(--glass) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2) !important;
    }
    [data-testid="stChatMessageUser"] [data-testid="stChatMessageContent"] {
        background: linear-gradient(135deg, rgba(249,115,22,0.1), rgba(249,115,22,0.02)) !important;
        border: 1px solid rgba(249,115,22,0.2) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
    }

    /* Suggest Buttons */
    .stButton > button {
        background: var(--glass) !important;
        border: 1px solid var(--glass-border) !important;
        color: var(--text) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        font-weight: 500 !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        border-color: var(--primary) !important;
        box-shadow: 0 0 20px rgba(249,115,22,0.2) !important;
        transform: translateY(-2px) !important;
    }

    /* Chat Input Pill Shape */
    [data-testid="stChatInput"] {
        background: rgba(20, 20, 25, 0.8) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 30px !important;
        padding: 0.5rem 1rem !important;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5) !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 2px rgba(249,115,22,0.2) !important;
    }

    /* Gradient Heading */
    .gradient-text {
        background: linear-gradient(to right, #F97316, #FCD34D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    </style>
    """, unsafe_allow_html=True)

inject_css()

# ==========================================
# 2b. API KEY FROM APP SECRETS (Streamlit Cloud)
# ==========================================
def _secret_groq_key() -> str:
    """Read GROQ_API_KEY from the app secrets when the .env file has none."""
    try:
        return str(st.secrets.get("GROQ_API_KEY", "") or "").strip()
    except Exception:
        return ""

if not settings.groq_key_configured and not settings.use_ollama:
    _secret_value = _secret_groq_key()
    if _secret_value:
        settings.groq_api_key = _secret_value
        reset_llm_client()

# ==========================================
# 3. STATE & HELPERS
# ==========================================
if "messages" not in st.session_state: st.session_state.messages = []
if "uploader_nonce" not in st.session_state: st.session_state.uploader_nonce = 0

def list_documents():
    try: return get_vectorstore().list_documents()
    except Exception: return []

def friendly_error(exc: Exception) -> str:
    """Turn a low-level failure into one clear sentence for the user."""
    text = str(exc)
    low = text.lower()
    if "offline mode has no llm" in low:
        return "No LLM key is set. DocuChat quoted your documents instead. Add GROQ_API_KEY or run Ollama for written answers."
    if "invalid api key" in low or "401" in low or "unauthorized" in low:
        return "The Groq API key was rejected. Set a new GROQ_API_KEY and restart the app."
    if "groq_api_key" in low:
        return "No Groq API key found. Add GROQ_API_KEY to the .env file and restart the app."
    if "rate limit" in low or "429" in low:
        return "The Groq rate limit was reached. Wait 60 seconds and try again."
    if "connect" in low or "timeout" in low or "network" in low:
        return "Could not reach the LLM service. Check your internet connection and try again."
    return f"The answer failed: {text}"

def render_sources(sources: list[dict[str, Any]]) -> None:
    """Show the document pages an answer was built from."""
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for src in sources:
            name = src.get("filename") or "unknown file"
            page = src.get("page", "?")
            st.markdown(f"**{name}** — page {page}")
            snippet = str(src.get("snippet") or "").strip()
            if snippet:
                st.caption(snippet)

def ingest_upload(uploaded_file):
    filename = Path(getattr(uploaded_file, "name", "document")).name
    data = uploaded_file.getvalue()
    if len(data) > settings.max_upload_bytes:
        return False, f"File too large (max {settings.max_upload_mb} MB)."
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / filename
            tmp_path.write_bytes(data)
            result = ingest_and_store(tmp_path)
        if not result.get("chunks_added"):
            return False, f"No readable text found in {filename}."
        return True, f"Ingested {filename} ({result.get('chunks_added')} chunks)."
    except Exception as e: return False, friendly_error(e)

documents = list_documents()
total_chunks = sum(int(doc.get("chunk_count", 0)) for doc in documents)

# ==========================================
# 4. SIDEBAR (Matches Image)
# ==========================================
with st.sidebar:
    st.markdown("<h2 style='font-weight:800; margin-bottom:0;'>DocuChat</h2>", unsafe_allow_html=True)
    st.caption("AI Document Assistant")
    if settings.use_ollama:
        st.caption(f"Local model: {settings.ollama_model}")
    elif settings.groq_key_configured:
        st.caption(f"Model: {settings.llm_model}")
    else:
        st.caption("Offline mode: no API key. Answers quote your documents.")
    st.divider()

    if st.button("+ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.write("**Recent Documents**")
    if not documents:
        st.caption("No files uploaded yet.")
    else:
        for doc in documents:
            st.markdown(f"📄 {doc['filename']}")
            st.caption(f"{doc['chunk_count']} chunks")

    st.divider()
    uploaded = st.file_uploader("Upload", type=["pdf", "docx", "txt"], label_visibility="collapsed", key=f"up_{st.session_state.uploader_nonce}")
    if uploaded and st.button("Process File", type="primary", use_container_width=True):
        with st.spinner("Processing..."):
            success, msg = ingest_upload(uploaded)
        if success: 
            st.session_state.uploader_nonce += 1
            st.rerun()
        else: st.error(msg)

# ==========================================
# 5. MAIN AREA (Matches Image)
# ==========================================
if not st.session_state.messages:
    # Top Right Pill Badge
    st.markdown(f"""
    <div style='display:flex; justify-content:flex-end; margin-bottom: 2rem;'>
        <div style='background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.9rem; color: #94A3B8;'>
            Connected Sources: {len(documents)} files uploaded 📄
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.write("")
    
    # Hero Text
    st.markdown("<h1 style='text-align: center; font-size: 3rem; font-weight: 800; margin-bottom: 0;'>Ask anything about your <span class='gradient-text'>documents</span> 🔗</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94A3B8; font-size: 1.1rem;'>Upload a PDF, DOCX, or TXT file and get grounded answers with clear citations</p>", unsafe_allow_html=True)
    
    st.write("")
    st.write("")
    
    # Suggestion Buttons
    col1, col2, col3 = st.columns(3)
    prompt = None
    if col1.button("📄 Summarize", use_container_width=True): prompt = "Summarize document"
    if col2.button("💡 Key Takeaways", use_container_width=True): prompt = "Key takeaways"
    if col3.button("📅 Important Dates", use_container_width=True): prompt = "Important dates"
    
    st.write("")
    st.write("")
    st.write("")

else:
    prompt = None
    # Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg.get("content", ""))
            render_sources(msg.get("sources") or [])

# Chat Input
chat_val = st.chat_input("Ask a question about your documents...")
if chat_val: prompt = chat_val

# Handle Prompt
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        ans_slot = st.empty()
        answer = ""
        sources: list[dict[str, Any]] = []
        if not documents:
            answer = "⚠️ Please upload a document first."
            st.markdown(answer)
        else:
            try:
                for event in get_pipeline().stream_answer(prompt):
                    kind = event.get("type")
                    if kind == "sources":
                        sources = event.get("sources") or []
                    elif kind == "token":
                        answer += event.get("token", "")
                        ans_slot.markdown(f"{answer}▌")
                    elif kind == "error":
                        raise RuntimeError(event.get("detail") or "Unknown pipeline error")
                    elif kind == "done":
                        ans_slot.markdown(answer)
            except Exception as exc:
                message = friendly_error(exc)
                answer = (answer + "\n\n" if answer else "") + f"⚠️ {message}"
                ans_slot.markdown(answer)
                sources = []
            render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    st.rerun()
