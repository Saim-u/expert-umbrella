from __future__ import annotations
import os
import sys
import tempfile
from typing import Any, Iterator
import streamlit as st

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.rag_pipeline import get_pipeline
from backend.vectorstore import get_vectorstore, ingest_and_store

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
        .block-container { padding-top: 2rem; }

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

# --- Backend Functions ---
def list_documents() -> list[dict[str, Any]]:
    return get_vectorstore().list_documents()

def upload_file(uploaded_file: Any) -> bool:
    try:
        # Get extension
        ext = os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        
        ingest_and_store(tmp_path)
        os.remove(tmp_path)
        return True
    except Exception as e:
        st.error(f"Upload failed: {e}")
        return False

def delete_document(filename: str) -> bool:
    try:
        get_vectorstore().delete_by_filename(filename)
        return True
    except Exception:
        return False

def stream_answer(question: str) -> Iterator[dict[str, Any]]:
    for event in get_pipeline().stream_answer(question):
        yield event

# --- SIDEBAR ---
with st.sidebar:
    st.title("📚 DocuChat")
    st.success("🟢 Ready")

    st.divider()

    # Upload
    uploaded = st.file_uploader("Upload Document", type=["pdf", "docx", "txt"], label_visibility="collapsed")
    if uploaded and st.button("Ingest File", type="primary", use_container_width=True):
        with st.spinner("Ingesting..."):
            if upload_file(uploaded): 
                st.rerun()
            else: 
                st.error("Upload failed")
            
    st.divider()

    # Documents
    st.subheader("🗂️ Documents")
    for doc in list_documents():
        col1, col2 = st.columns([4, 1])
        col1.markdown(f"**{doc['filename']}**  \n`{doc['chunk_count']} chunks`")
        if col2.button("🗑️", key=f"del_{doc['filename']}"):
            if delete_document(doc["filename"]): 
                st.rerun()

    st.divider()
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- MAIN CHAT AREA ---
prompt = None

if not st.session_state.messages:
    st.markdown("<h1 style='text-align: center;'>How can I help you today?</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Ask questions about your uploaded documents.</p>", unsafe_allow_html=True)
    st.write("")
    
    cols = st.columns(3)
    suggestions = ["Summarize the document", "What are the key takeaways?", "List all dates"]
    for i, s in enumerate(suggestions):
        if cols[i].button(s, use_container_width=True):
            prompt = s

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source(s)"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['filename']} — page {s['page']}**")
                    st.caption(s["snippet"])

# New prompt via chat input
chat_input = st.chat_input("Ask a question...")
if chat_input:
    prompt = chat_input

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"): 
        st.markdown(prompt)
    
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
