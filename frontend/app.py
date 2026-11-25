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

# --- Page Config ---
st.set_page_config(
    page_title="DocuChat",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Theme & UI Styling ---
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* 1. Global Background and Font */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #F8FAFC !important;
        font-family: 'Inter', sans-serif !important;
        color: #0F172A !important;
    }

    /* 2. Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }

    /* 3. Center the Content */
    .block-container {
        max-width: 900px !important;
        padding-top: 3rem !important;
        padding-bottom: 3rem !important;
        margin: 0 auto !important;
    }

    /* 4. Destroy the Default Avatars */
    [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessageAvatarAssistant"] {
        display: none !important;
    }

    /* 5. Clean Chat Bubbles */
    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        padding: 0 !important;
        border: none !important;
        box-shadow: none !important;
        margin-bottom: 1.5rem !important;
    }

    /* Assistant Bubble */
    [data-testid="stChatMessageAssistant"] [data-testid="stChatMessageContent"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        padding: 1.25rem !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05) !important;
    }

    /* User Bubble */
    [data-testid="stChatMessageUser"] [data-testid="stChatMessageContent"] {
        background-color: #E0F2FE !important;
        border: 1px solid #BAE6FD !important;
        border-radius: 12px !important;
        padding: 1.25rem !important;
        color: #0F172A !important;
    }

    /* 6. Modern Buttons */
    .stButton > button {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
        color: #0F172A !important;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05) !important;
        transition: all 0.2s ease !important;
        font-weight: 500 !important;
    }

    .stButton > button:hover {
        border-color: #0EA5E9 !important;
        color: #0EA5E9 !important;
        box-shadow: 0 4px 6px -1px rgba(14, 165, 233, 0.1) !important;
    }

    .stButton > button[kind="primary"] {
        background-color: #0EA5E9 !important;
        color: #FFFFFF !important;
        border: none !important;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #0284C7 !important;
        color: #FFFFFF !important;
    }

    /* 7. Chat Input */
    [data-testid="stChatInput"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02) !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #0EA5E9 !important;
        box-shadow: 0 0 0 3px rgba(14, 165, 233, 0.2) !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 0


# --- Helper Functions ---
def provider_label() -> str:
    return "Ollama" if settings.use_ollama else "Groq"


def set_flash(kind: str, message: str) -> None:
    st.session_state.flash = {"kind": kind, "message": message}


def render_flash() -> None:
    flash = st.session_state.pop("flash", None)
    if not flash:
        return
    message = str(flash.get("message", ""))
    if flash.get("kind") == "success":
        st.success(message)
    else:
        st.error(message)


def list_documents() -> list[dict[str, Any]]:
    try:
        return get_vectorstore().list_documents()
    except Exception as exc:
        st.session_state.library_error = str(exc)
        return []


def ingest_upload(uploaded_file: Any) -> tuple[bool, str, list[str]]:
    filename = Path(getattr(uploaded_file, "name", "document")).name
    try:
        with tempfile.TemporaryDirectory(prefix="docuchat-") as tmp_dir:
            tmp_path = Path(tmp_dir) / filename
            tmp_path.write_bytes(uploaded_file.getvalue())
            result = ingest_and_store(tmp_path)

        chunks_added = int(result.get("chunks_added", 0))
        warnings = [str(w) for w in result.get("warnings", [])]
        if chunks_added == 0:
            detail = warnings[0] if warnings else "No extractable text was found."
            return False, f"Could not ingest {filename}: {detail}", warnings
        chunk_label = "chunk" if chunks_added == 1 else "chunks"
        message = f"Ingested {filename} — {chunks_added} {chunk_label} indexed."
        if warnings:
            message += f" {len(warnings)} warning(s) reported."
        return True, message, warnings
    except Exception as exc:
        return False, f"Upload failed: {exc}", []


def delete_document(filename: str) -> bool:
    try:
        removed = get_vectorstore().delete_by_filename(filename)
        if removed:
            chunk_label = "chunk" if removed == 1 else "chunks"
            set_flash("success", f"Removed {filename} — {removed} {chunk_label} deleted.")
        else:
            set_flash("success", f"{filename} was already empty.")
        return True
    except Exception as exc:
        set_flash("error", f"Could not delete {filename}: {exc}")
        return False


def stream_answer(question: str) -> Iterator[dict[str, Any]]:
    for event in get_pipeline().stream_answer(question):
        yield event


def render_sources(sources: list[dict[str, Any]]) -> None:
    with st.expander("Sources", icon=":material/attach_file:"):
        for index, source in enumerate(sources, start=1):
            filename = Path(str(source.get("filename", "document"))).name
            page = source.get("page", "—")
            snippet = " ".join(str(source.get("snippet", "")).split())
            st.write(f"**{index}. {filename}** · page {page}")
            st.caption(snippet)


# --- Data Fetching ---
documents = list_documents()
total_chunks = sum(int(doc.get("chunk_count", 0)) for doc in documents)
llm_ready = settings.use_ollama or settings.groq_key_configured

# --- SIDEBAR ---
with st.sidebar:
    st.title("DocuChat", anchor=False)
    st.caption("Document intelligence")

    if llm_ready:
        st.success(f"System ready · {provider_label()}")
    else:
        st.warning(f"LLM key not configured · {provider_label()}")

    library_error = st.session_state.pop("library_error", None)
    if library_error:
        st.error(f"Vector store unavailable: {library_error}")

    render_flash()

    st.divider()
    if st.button("New chat", icon=":material/add:", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.write("**Add knowledge**")
    st.caption(f"PDF, DOCX, or TXT · up to {settings.max_upload_mb} MB")
    uploaded = st.file_uploader(
        "Upload",
        type=["pdf", "docx", "txt"],
        label_visibility="collapsed",
        max_upload_size=settings.max_upload_mb,
        key=f"uploader-{st.session_state.uploader_nonce}",
    )
    if uploaded and st.button("Process", icon=":material/settings:", type="primary", width="stretch"):
        with st.spinner("Chunking and embedding…"):
            success, message, warnings = ingest_upload(uploaded)
        set_flash("success" if success else "error", message)
        if success:
            st.session_state.uploader_nonce += 1
        st.rerun()

    st.divider()
    st.write(f"Library ({len(documents)})")
    if not documents:
        st.caption("No documents yet.")
        st.caption("Upload a file above, then ask questions grounded in its contents.")
    else:
        for index, doc in enumerate(documents):
            filename = str(doc.get("filename", "document"))
            chunk_count = int(doc.get("chunk_count", 0))
            name_col, action_col = st.columns([5, 1])
            with name_col:
                st.write(filename)
                st.caption(f"{chunk_count} chunk{'s' if chunk_count != 1 else ''}")
            with action_col:
                if st.button(
                    "Delete",
                    key=f"delete-{index}-{filename}",
                    icon=":material/delete:",
                    help=f"Delete {filename}",
                ):
                    delete_document(filename)
                    st.rerun()

# --- MAIN AREA ---
prompt: str | None = None

if not st.session_state.messages:
    st.title("Ask anything about your documents", anchor=False)
    st.write(
        "Upload a PDF, DOCX, or TXT file and get grounded answers with clear, page-level citations."
    )
    docs_count = len(documents)
    chunks_count = total_chunks
    st.caption(f"{docs_count} documents · {chunks_count} chunks indexed · Answers with citations")

    st.write("")  # spacer

    col1, col2, col3 = st.columns(3)
    if col1.button("Summarize document", icon=":material/description:", width="stretch"):
        prompt = "Summarize document"
    if col2.button("Key takeaways", icon=":material/lightbulb:", width="stretch"):
        prompt = "Key takeaways"
    if col3.button("Important dates", icon=":material/calendar_today:", width="stretch"):
        prompt = "Important dates"
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message.get("content", ""))
            if message.get("sources"):
                render_sources(message["sources"])

chat_value = st.chat_input("Ask a question about your documents…", max_chars=2000)
if chat_value:
    prompt = chat_value

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources: list[dict[str, Any]] = []
        answer = ""

        if not documents:
            answer = (
                "I don't have any documents to search yet. Upload a PDF, DOCX, or TXT file "
                "in the sidebar, then ask me again."
            )
            st.markdown(answer)
        else:
            answer_slot = st.empty()
            try:
                for event in stream_answer(prompt):
                    event_type = event.get("type")
                    if event_type == "sources":
                        sources = event.get("sources", []) or []
                    elif event_type == "token":
                        answer += str(event.get("token", ""))
                        answer_slot.markdown(f"{answer}▌")
                    elif event_type == "done":
                        answer_slot.markdown(answer)
            except Exception as exc:
                st.error(f"Generation failed: {exc}")
                if not answer:
                    detail = " ".join(str(exc).split())
                    if len(detail) > 320:
                        detail = detail[:317] + "…"
                    answer = f"I couldn't generate an answer. {detail}"
            if answer:
                answer_slot.markdown(answer)
            if sources:
                render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    st.rerun()