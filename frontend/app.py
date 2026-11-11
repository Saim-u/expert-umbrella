"""Premium Streamlit frontend for DocuChat RAG system."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator

import requests
import streamlit as st

# Configuration
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

# --- CSS Injection (Design Tokens) ---
def inject_custom_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
        
        :root {
            --primary: #6366F1;
            --bg: #0E1117;
            --sidebar-bg: #161921;
            --text: #FFFFFF;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg);
        }

        /* Hide Streamlit Chrome */
        #MainMenu, footer { visibility: hidden; }
        header { visibility: hidden; }
        .block-container { padding-top: 1rem; }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: var(--sidebar-bg);
            border-right: 1px solid #2D3748;
        }

        /* Chat Bubbles */
        .stChatMessage {
            padding: 1rem;
            border-radius: 12px;
            margin-bottom: 0.5rem;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        [data-testid="stChatMessageUser"] {
            background-color: #1E293B;
            color: white;
        }
        [data-testid="stChatMessageAssistant"] {
            background-color: #FFFFFF;
            color: #111827;
        }

        /* Modern Buttons */
        .stButton button {
            border-radius: 8px;
            border: none;
            background-color: var(--primary);
            color: white;
            font-weight: 500;
        }
        .stButton button:hover {
            background-color: #4F46E5;
        }
    </style>
    """, unsafe_allow_html=True)

# Page configuration
st.set_page_config(
    page_title="DocuChat",
    page_icon="📚",
    layout="wide",
)
inject_custom_css()

# Session state initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- API Functions ---
def api_health() -> dict[str, Any] | None:
    try:
        response = requests.get(f"{API_BASE}/health", timeout=3)
        return response.json() if response.status_code == 200 else None
    except requests.RequestException:
        return None

def list_documents() -> list[dict[str, Any]]:
    try:
        response = requests.get(f"{API_BASE}/documents", timeout=5)
        return response.json().get("documents", []) if response.status_code == 200 else []
    except requests.RequestException:
        return []

def upload_file(uploaded_file: Any) -> dict[str, Any] | None:
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")}
        response = requests.post(f"{API_BASE}/upload", files=files, timeout=60)
        return response.json() if response.status_code == 200 else None
    except requests.RequestException:
        return None

def delete_document(filename: str) -> bool:
    try:
        response = requests.delete(f"{API_BASE}/documents/{filename}", timeout=10)
        return response.status_code == 200
    except requests.RequestException:
        return False

def stream_answer(question: str) -> Iterator[dict[str, Any]]:
    try:
        with requests.post(f"{API_BASE}/ask/stream", json={"question": question}, stream=True, timeout=(5, 120)) as response:
            if response.status_code != 200:
                yield {"type": "error", "detail": f"Backend status {response.status_code}"}
                return
            for line in response.iter_lines(decode_unicode=True):
                if line and line.startswith("data: "):
                    try: yield json.loads(line[6:].strip())
                    except: continue
    except requests.exceptions.ConnectionError:
        yield {"type": "error", "detail": "Backend unreachable."}

# --- SIDEBAR ---
with st.sidebar:
    st.title("📚 DocuChat")
    
    health = api_health()
    if health:
        st.success(f"🟢 {health['llm_provider']} | {health['total_chunks']} chunks")
    else:
        st.error("🔴 Backend Offline")
        if st.button("🔄 Retry Connection"):
            st.rerun()
        st.stop()
    
    st.divider()
    
    # Upload
    uploaded = st.file_uploader("Upload Document", type=["pdf", "docx", "txt"], label_visibility="collapsed")
    if uploaded and st.button("Ingest File", type="primary", use_container_width=True):
        with st.spinner("Ingesting..."):
            if upload_file(uploaded): st.rerun()
            else: st.error("Upload failed")
            
    st.divider()
    
    # Documents
    st.subheader("🗂️ Documents")
    for doc in list_documents():
        col1, col2 = st.columns([4, 1])
        col1.markdown(f"**{doc['filename']}**  \n`{doc['chunk_count']} chunks`")
        if col2.button("🗑️", key=f"del_{doc['filename']}"):
            if delete_document(doc["filename"]): st.rerun()

    st.divider()
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- MAIN CHAT AREA ---
if not st.session_state.messages:
    col1, col2 = st.columns([1, 4])
    st.markdown("<h1 style='text-align: center;'>How can I help you today?</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Ask questions about your uploaded documents.</p>", unsafe_allow_html=True)
    
    cols = st.columns(3)
    suggestions = ["Summarize the document", "What are the key takeaways?", "List all dates"]
    for i, s in enumerate(suggestions):
        if cols[i].button(s, use_container_width=True):
            st.session_state.temp_prompt = s
            st.rerun()
    
    if "temp_prompt" in st.session_state:
        prompt = st.session_state.pop("temp_prompt")
    else:
        prompt = None
else:
    prompt = None

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source(s)"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['filename']} — page {s['page']}**")
                    st.caption(s["snippet"])

# New prompt
if not prompt:
    prompt = st.chat_input("Ask a question...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"): st.markdown(prompt)
    
    with st.chat_message("assistant"):
        sources_placeholder = st.empty()
        answer_placeholder = st.empty()
        full_answer = ""
        sources = []
        
        for event in stream_answer(prompt):
            if event.get("type") == "sources":
                sources = event.get("sources", [])
                if sources:
                    with sources_placeholder.expander(f"📎 {len(sources)} source(s)"):
                        for s in sources:
                            st.markdown(f"**{s['filename']} — page {s['page']}**")
                            st.caption(s["snippet"])
            elif event.get("type") == "token":
                full_answer += event.get("token", "")
                answer_placeholder.markdown(full_answer + "▌")
            elif event.get("type") == "done":
                answer_placeholder.markdown(full_answer)
                
    st.session_state.messages.append({"role": "assistant", "content": full_answer, "sources": sources})
    st.rerun()
