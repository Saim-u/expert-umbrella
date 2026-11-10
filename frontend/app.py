"""Streamlit frontend for DocuChat RAG system."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# Page configuration
st.set_page_config(
    page_title="DocuChat — RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Session state initialization (must happen before any UI rendering)
if "messages" not in st.session_state:
    st.session_state.messages = []


def api_health() -> dict[str, Any] | None:
    """Check backend health status."""
    try:
        response = requests.get(f"{API_BASE}/health", timeout=3)
        if response.status_code == 200:
            return response.json()
    except requests.RequestException:
        pass
    return None


def list_documents() -> list[dict[str, Any]]:
    """Retrieve list of ingested documents from backend."""
    try:
        response = requests.get(f"{API_BASE}/documents", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data.get("documents", [])
    except requests.RequestException:
        pass
    return []


def upload_file(uploaded_file: Any) -> dict[str, Any] | None:
    """Upload a file to the backend for ingestion."""
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")}
        response = requests.post(f"{API_BASE}/upload", files=files, timeout=60)
        if response.status_code == 200:
            return response.json()
    except requests.RequestException:
        pass
    return None


def delete_document(filename: str) -> bool:
    """Delete a document and its chunks from the backend."""
    try:
        response = requests.delete(f"{API_BASE}/documents/{filename}", timeout=10)
        return response.status_code == 200
    except requests.RequestException:
        return False


def stream_answer(question: str) -> Iterator[dict[str, Any]]:
    """Stream answer events from the backend via Server-Sent Events (SSE)."""
    try:
        with requests.post(
            f"{API_BASE}/ask/stream",
            json={"question": question},
            stream=True,
            timeout=(5, 120),
        ) as response:
            if response.status_code != 200:
                yield {"type": "error", "detail": f"Backend returned status {response.status_code}"}
                return

            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("data: "):
                    payload = line[6:].strip()
                    try:
                        event = json.loads(payload)
                        yield event
                    except json.JSONDecodeError:
                        continue
    except requests.exceptions.ConnectionError:
        yield {"type": "error", "detail": "Backend unreachable. Please verify server is running."}
    except requests.RequestException as e:
        yield {"type": "error", "detail": f"Request error: {str(e)}"}


# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("📚 DocuChat")

health = api_health()
if health:
    st.sidebar.success(f"🟢 {health['llm_provider']} | {health['total_chunks']} chunks indexed")
else:
    st.sidebar.error("🔴 Backend offline. Start: `uvicorn backend.main:app --port 8000`")
    st.stop()

st.sidebar.divider()
st.sidebar.subheader("📄 Upload Documents")
uploaded = st.sidebar.file_uploader("Choose a file", type=["pdf", "docx", "txt"])
if uploaded is not None:
    if st.sidebar.button("Ingest File", type="primary"):
        with st.spinner("Ingesting document..."):
            result = upload_file(uploaded)
            if result:
                st.sidebar.success(f"✅ {result['filename']}: {result['chunks_added']} chunks added")
                st.rerun()
            else:
                st.sidebar.error("❌ Upload failed. Please check file type and size.")

st.sidebar.divider()
st.sidebar.subheader("🗂️ Ingested Documents")
docs = list_documents()
if not docs:
    st.sidebar.info("No documents yet. Upload one above.")
else:
    for doc in docs:
        col1, col2 = st.sidebar.columns([4, 1])
        col1.markdown(f"**{doc['filename']}**  \n`{doc['chunk_count']} chunks`")
        if col2.button("🗑️", key=f"del_{doc['filename']}"):
            if delete_document(doc["filename"]):
                st.rerun()
            else:
                st.sidebar.error(f"Failed to delete {doc['filename']}")

st.sidebar.divider()
if st.sidebar.button("🔄 Clear Chat History"):
    st.session_state.messages = []
    st.rerun()


# ==========================================
# MAIN CHAT AREA
# ==========================================
st.title("💬 Chat with your documents")
st.caption("Ask questions about your uploaded PDFs, DOCX, or TXT files, backed by secure grounding and source citations.")

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source(s)"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['filename']} — page {s['page']}**")
                    st.caption(s["snippet"])

# Handle new user input
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources_placeholder = st.empty()
        answer_placeholder = st.empty()
        full_answer = ""
        sources = []

        for event in stream_answer(prompt):
            event_type = event.get("type")
            if event_type == "sources":
                sources = event.get("sources", [])
                if sources:
                    with sources_placeholder.expander(f"📎 {len(sources)} source(s)"):
                        for s in sources:
                            st.markdown(f"**{s['filename']} — page {s['page']}**")
                            st.caption(s["snippet"])
            elif event_type == "token":
                full_answer += event.get("token", "")
                answer_placeholder.markdown(full_answer + "▌")
            elif event_type == "done":
                answer_placeholder.markdown(full_answer)
            elif event_type == "error":
                st.error(f"❌ {event.get('detail', 'Unknown error')}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "sources": sources,
    })
