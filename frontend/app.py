from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator

import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.config import settings
from backend.rag_pipeline import get_pipeline
from backend.vectorstore import get_vectorstore, ingest_and_store

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="DocuChat | Premium AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. MASSIVE PREMIUM CSS (Obsidian & Amber Theme)
# ==========================================
def inject_massive_css():
    st.markdown("""
    <style>
    /* --- GOOGLE FONTS --- */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    :root {
        --bg-main: #0B0F19;
        --bg-surface: #121826;
        --bg-glass: rgba(18, 24, 38, 0.7);
        --primary: #F97316;
        --primary-hover: #EA580C;
        --text-main: #F8FAFC;
        --text-muted: #94A3B8;
        --border-color: #1F2937;
        --user-bubble: #1E293B;
        --ai-bubble: rgba(18, 24, 38, 0.8);
    }

    /* --- GLOBAL RESET & TYPOGRAPHY --- */
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        background-color: var(--bg-main) !important;
        color: var(--text-main) !important;
    }

    /* --- FLOATING BACKGROUND ORBS (Animation) --- */
    body::before, body::after {
        content: "";
        position: fixed;
        border-radius: 50%;
        filter: blur(120px);
        z-index: -1;
        opacity: 0.15;
        animation: floatOrb 10s infinite alternate ease-in-out;
    }
    body::before {
        width: 400px; height: 400px;
        background: var(--primary);
        top: -100px; left: -100px;
    }
    body::after {
        width: 500px; height: 500px;
        background: #0EA5E9;
        bottom: -150px; right: -100px;
        animation-delay: -5s;
    }

    @keyframes floatOrb {
        0% { transform: translate(0, 0) scale(1); }
        100% { transform: translate(50px, 50px) scale(1.1); }
    }

    /* --- HIDE STREAMLIT CHROME --- */
    #MainMenu, footer, header { visibility: hidden !important; }
    .block-container { padding-top: 2rem !important; max-width: 1000px !important; }

    /* --- GLASSMORPHISM SIDEBAR --- */
    [data-testid="stSidebar"] {
        background-color: var(--bg-glass) !important;
        backdrop-filter: blur(16px) !important;
        border-right: 1px solid var(--border-color) !important;
    }
    [data-testid="stSidebar"] * { color: var(--text-main) !important; }

    /* --- HIDE UGLY AVATARS --- */
    [data-testid="stChatMessageAvatarUser"], 
    [data-testid="stChatMessageAvatarAssistant"] { display: none !important; }

    /* --- CHAT BUBBLES WITH ANIMATIONS --- */
    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        padding: 0 !important;
        border: none !important;
        animation: slideUpFade 0.4s ease-out forwards;
    }

    @keyframes slideUpFade {
        from { opacity: 0; transform: translateY(15px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* AI Message */
    [data-testid="stChatMessageAssistant"] [data-testid="stChatMessageContent"] {
        background-color: var(--ai-bubble) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 16px !important;
        border-top-left-radius: 4px !important;
        padding: 1.5rem !important;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5) !important;
        line-height: 1.7 !important;
    }

    /* User Message */
    [data-testid="stChatMessageUser"] [data-testid="stChatMessageContent"] {
        background: linear-gradient(135deg, #2D3748, #1A202C) !important;
        border: 1px solid #4A5568 !important;
        border-radius: 16px !important;
        border-top-right-radius: 4px !important;
        padding: 1.5rem !important;
        color: #FFF !important;
    }

    /* --- BUTTONS (Neon Hover Effect) --- */
    .stButton > button {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-color) !important;
        color: var(--text-main) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
    }
    .stButton > button:hover {
        border-color: var(--primary) !important;
        color: var(--primary) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 0 15px rgba(249, 115, 22, 0.3) !important;
    }
    
    /* Primary Button (Submit) */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, var(--primary), var(--primary-hover)) !important;
        border: none !important;
        color: #FFF !important;
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 0 20px rgba(249, 115, 22, 0.5) !important;
    }

    /* --- CHAT INPUT (Floating Glass Bar) --- */
    [data-testid="stChatInput"] {
        background-color: var(--bg-glass) !important;
        backdrop-filter: blur(16px) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 16px !important;
        padding: 0.5rem !important;
        box-shadow: 0 20px 40px -10px rgba(0, 0, 0, 0.7) !important;
        transition: border-color 0.3s ease !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 2px rgba(249, 115, 22, 0.2) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--text-main) !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    /* --- EXPANDER (Sources) --- */
    .streamlit-expanderHeader {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        color: var(--text-main) !important;
    }
    .streamlit-expanderContent {
        background-color: var(--bg-main) !important;
        border: 1px solid var(--border-color) !important;
    }

    /* --- CUSTOM FLOATING ACTION BUTTON (FAB) --- */
    .fab-container {
        position: fixed;
        bottom: 90px;
        right: 30px;
        z-index: 999;
    }
    .fab-btn {
        width: 60px;
        height: 60px;
        border-radius: 50%;
        background: linear-gradient(135deg, var(--primary), var(--primary-hover));
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        box-shadow: 0 10px 20px rgba(249, 115, 22, 0.4);
        cursor: pointer;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        text-decoration: none;
    }
    .fab-btn:hover {
        transform: scale(1.1) rotate(90deg);
        box-shadow: 0 15px 25px rgba(249, 115, 22, 0.6);
    }

    /* --- GLOWING TEXT --- */
    .glow-text {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(to right, #F97316, #FCD34D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

inject_massive_css()

# ==========================================
# 3. SESSION STATE & HELPERS
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 0

def provider_label(): return "Ollama" if settings.use_ollama else "Groq"
def set_flash(kind, msg): st.session_state.flash = {"kind": kind, "message": msg}
def render_flash():
    flash = st.session_state.pop("flash", None)
    if flash:
        if flash["kind"] == "success": st.success(flash["message"])
        else: st.error(flash["message"])

def list_documents():
    try: return get_vectorstore().list_documents()
    except Exception: return []

def ingest_upload(uploaded_file):
    filename = Path(getattr(uploaded_file, "name", "document")).name
    try:
        with tempfile.TemporaryDirectory(prefix="docuchat-") as tmp_dir:
            tmp_path = Path(tmp_dir) / filename
            tmp_path.write_bytes(uploaded_file.getvalue())
            result = ingest_and_store(tmp_path)
        chunks = int(result.get("chunks_added", 0))
        if chunks == 0: return False, "No extractable text found."
        return True, f"Ingested {filename} — {chunks} chunks."
    except Exception as e: return False, f"Upload failed: {e}"

def delete_document(filename):
    try:
        removed = get_vectorstore().delete_by_filename(filename)
        set_flash("success", f"Removed {filename}.")
        return True
    except Exception as e:
        set_flash("error", f"Error: {e}")
        return False

def render_sources(sources):
    with st.expander("📎 View Sources", expanded=False):
        for idx, source in enumerate(sources, 1):
            st.markdown(f"**{idx}. {source.get('filename', 'Doc')}** · Page {source.get('page', '—')}")
            st.caption(" ".join(str(source.get("snippet", "")).split()))

documents = list_documents()
total_chunks = sum(int(doc.get("chunk_count", 0)) for doc in documents)
llm_ready = settings.use_ollama or settings.groq_key_configured

# ==========================================
# 4. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("<h1 style='color: #F97316; font-size: 2rem; margin-bottom: 0;'>⚡ DocuChat</h1>", unsafe_allow_html=True)
    st.caption("Enterprise RAG Assistant")
    
    if llm_ready: st.success(f"Connected · {provider_label()}")
    else: st.warning("API Key Missing")

    render_flash()

    st.divider()
    st.write("**Knowledge Base**")
    st.caption("PDF, DOCX, TXT · Max 25 MB")
    
    uploaded = st.file_uploader("Upload", type=["pdf", "docx", "txt"], label_visibility="collapsed", key=f"upl-{st.session_state.uploader_nonce}")
    if uploaded and st.button("Process Document", type="primary", use_container_width=True):
        with st.spinner("Processing..."):
            success, msg = ingest_upload(uploaded)
        set_flash("success" if success else "error", msg)
        if success: st.session_state.uploader_nonce += 1
        st.rerun()

    st.divider()
    st.write(f"**Indexed Files ({len(documents)})**")
    if not documents:
        st.caption("No files yet. Upload to begin.")
    else:
        for idx, doc in enumerate(documents):
            filename = doc.get("filename", "Doc")
            col1, col2 = st.columns([4, 1])
            col1.write(f"📄 {filename}")
            col1.caption(f"{doc.get('chunk_count')} chunks")
            if col2.button("🗑️", key=f"del-{idx}-{filename}"):
                delete_document(filename)
                st.rerun()

# ==========================================
# 5. MAIN CHAT AREA
# ==========================================
prompt = None

if not st.session_state.messages:
    # Landing State
    st.markdown("<div style='text-align: center; margin-top: 5rem;'>", unsafe_allow_html=True)
    st.markdown("<h1 class='glow-text'>Ask anything about your documents</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94A3B8; font-size: 1.1rem;'>Upload a PDF, DOCX, or TXT file and get grounded answers with clear citations.</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.write("")
    st.write("")
    
    c1, c2, c3 = st.columns(3)
    if c1.button("📄 Summarize", use_container_width=True): prompt = "Summarize document"
    if c2.button("💡 Key Takeaways", use_container_width=True): prompt = "Key takeaways"
    if c3.button("📅 Important Dates", use_container_width=True): prompt = "Important dates"

else:
    # Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg.get("content", ""))
            if msg.get("sources"): render_sources(msg["sources"])

# Chat Input
chat_val = st.chat_input("Ask a question about your documents...", max_chars=2000)
if chat_val: prompt = chat_val

# Handle Prompt
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources, answer = [], ""
        if not documents:
            answer = "⚠️ Please upload a document in the sidebar first."
            st.markdown(answer)
        else:
            ans_slot = st.empty()
            try:
                for event in get_pipeline().stream_answer(prompt):
                    if event.get("type") == "sources":
                        sources = event.get("sources", [])
                    elif event.get("type") == "token":
                        answer += event.get("token", "")
                        ans_slot.markdown(f"{answer}▌")
                    elif event.get("type") == "done":
                        ans_slot.markdown(answer)
            except Exception as e:
                st.error(f"Error: {e}")
                answer = f"Generation failed."
            if answer: ans_slot.markdown(answer)
            if sources: render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
    st.rerun()

# ==========================================
# 6. CUSTOM FLOATING ACTION BUTTON (HTML Overlay)
# ==========================================
st.markdown("""
<div class="fab-container">
    <a href="/" class="fab-btn" title="New Chat">+</a>
</div>
""", unsafe_allow_html=True)
