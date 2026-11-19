from __future__ import annotations

import html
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

st.set_page_config(
    page_title="DocuChat",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_premium_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        
        :root {
            --primary: #0EA5E9;
            --primary-hover: #0284C7;
            --accent: #F59E0B;
            --bg: #F8FAFC;
            --text-main: #0F172A;
            --sidebar-bg: #F1F5F9;
            --bubble-user: #E0F2FE;
            --bubble-assistant: #FFFFFF;
            --text-muted: #64748B;
            --border: #E2E8F0;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif !important;
            background-color: var(--bg) !important;
            color: var(--text-main) !important;
        }

        /* Chrome & Sidebar Visibility */
        #MainMenu {visibility: hidden;} footer {visibility: hidden;}
        [data-testid="stSidebar"] { display: block !important; visibility: visible !important; }
        [data-testid="collapsedControl"] { display: block !important; visibility: visible !important; }
        .block-container { max-width: 1000px !important; margin: 0 auto !important; padding-top: 2rem !important; }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: var(--sidebar-bg) !important;
            border-right: 1px solid var(--border) !important;
        }
        
        [data-testid="stSidebar"] h1, 
        [data-testid="stSidebar"] p {
            color: var(--text-main) !important;
        }

        /* Chat Bubbles */
        [data-testid="stChatMessage"] {
            padding: 1.2rem 1.5rem !important;
            border-radius: 12px !important;
            margin-bottom: 1rem !important;
            border: 1px solid var(--border) !important;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05) !important;
        }

        [data-testid="stChatMessageUser"] {
            background-color: var(--bubble-user) !important;
        }

        [data-testid="stChatMessageAssistant"] {
            background-color: var(--bubble-assistant) !important;
        }

        /* Buttons */
        .stButton > button {
            background-color: #FFFFFF !important;
            border: 1px solid var(--border) !important;
            color: var(--text-main) !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            transition: all 0.2s ease !important;
        }

        .stButton > button:hover {
            background-color: var(--accent) !important; /* Amber Hover */
            border-color: var(--accent) !important;
            color: #FFFFFF !important;
        }

        button[kind="primary"] {
            background-color: var(--primary) !important; /* Sky Blue */
            border: none !important;
            color: white !important;
        }

        button[kind="primary"]:hover {
            background-color: var(--primary-hover) !important;
        }

        /* Chat Input */
        [data-testid="stChatInput"] {
            background-color: #FFFFFF !important;
            border: 1px solid var(--border) !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 4px rgba(0,0,0,0.02) !important;
        }
        
        [data-testid="stChatInput"]:focus-within {
            border-color: var(--primary) !important;
            box-shadow: 0 0 0 3px rgba(14, 165, 233, 0.2) !important;
        }

        /* File Uploader */
        [data-testid="stFileUploadDropzone"] {
            background-color: #FFFFFF !important;
            border: 1px dashed var(--primary) !important;
            border-radius: 12px !important;
        }

        /* Expander */
        .streamlit-expanderHeader {
            background-color: #FFFFFF !important;
            border: 1px solid var(--border) !important;
            border-radius: 8px !important;
        }
    </style>
    """, unsafe_allow_html=True)


inject_premium_css()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 0


def provider_label() -> str:
    return "Ollama" if settings.use_ollama else "Groq"


def set_flash(kind: str, message: str) -> None:
    st.session_state.flash = {"kind": kind, "message": message}


def render_flash() -> None:
    flash = st.session_state.pop("flash", None)
    if not flash:
        return
    kind = "is-success" if flash.get("kind") == "success" else "is-error"
    message = html.escape(str(flash.get("message", "")))
    st.markdown(f'<div class="dc-flash {kind}">{message}</div>', unsafe_allow_html=True)


def section_label(label: str, trailing: str | None = None) -> None:
    suffix = f'<span class="dc-count-pill">{html.escape(trailing)}</span>' if trailing else ""
    st.markdown(
        f'<div class="dc-section"><span>{html.escape(label)}</span>{suffix}</div>',
        unsafe_allow_html=True,
    )


def sidebar_divider() -> None:
    st.markdown('<div class="dc-sidebar-divider"></div>', unsafe_allow_html=True)


def document_icon_label(filename: str) -> str:
    suffix = Path(filename).suffix.lstrip(".").upper()
    return (suffix or "DOC")[:4]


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
    with st.expander(f"Sources · {len(sources)}", icon=":material/attach_file:"):
        for index, source in enumerate(sources, start=1):
            filename = Path(str(source.get("filename", "document"))).name
            page = source.get("page", "—")
            snippet = " ".join(str(source.get("snippet", "")).split())
            st.markdown(
                f"""
                <div class="dc-source">
                    <div class="dc-source-head">
                        <span class="dc-source-index">{index}</span>
                        <span class="dc-source-name" title="{html.escape(filename)}">{html.escape(filename)}</span>
                        <span class="dc-source-page">page {html.escape(str(page))}</span>
                    </div>
                    <p class="dc-source-snippet">{html.escape(snippet)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


documents = list_documents()
total_chunks = sum(int(doc.get("chunk_count", 0)) for doc in documents)
llm_ready = settings.use_ollama or settings.groq_key_configured

with st.sidebar:
    st.markdown(
        """
        <div class="dc-brand">
            <div class="dc-brand-mark">
                <svg width="21" height="21" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                    <path d="M7 3.75h7.1L18.5 8.1v11.15a1 1 0 0 1-1 1h-10.5a1 1 0 0 1-1-1V4.75a1 1 0 0 1 1-1Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
                    <path d="M13.9 3.9v4.3h4.3" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
                    <path d="M9.5 12.1h5.7M9.5 15.1h4.2" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
                </svg>
            </div>
            <div class="dc-brand-copy">
                <div class="dc-brand-name">DocuChat</div>
                <div class="dc-brand-tagline">Document intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_flash()

    status_class = "" if llm_ready else " is-warn"
    status_text = "System ready" if llm_ready else "LLM key not configured"
    st.markdown(
        f"""
        <div class="dc-status{status_class}">
            <span class="dc-status-dot"></span>
            <span>{status_text}</span>
            <span class="dc-status-meta">{provider_label()}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    library_error = st.session_state.pop("library_error", None)
    if library_error:
        st.error(f"Vector store unavailable: {library_error}")

    with st.container(key="dc-new-chat"):
        if st.button(
            "New chat",
            icon=":material/add_comment:",
            width="stretch",
            disabled=not st.session_state.messages,
        ):
            st.session_state.messages = []
            st.rerun()

    sidebar_divider()

    section_label("Add knowledge")
    st.caption(f"PDF, DOCX, or TXT · up to {settings.max_upload_mb} MB")

    uploaded = st.file_uploader(
        "Upload document",
        type=["pdf", "docx", "txt"],
        label_visibility="collapsed",
        max_upload_size=settings.max_upload_mb,
        key=f"uploader-{st.session_state.uploader_nonce}",
    )

    if uploaded is not None:
        with st.container(key="dc-ingest-action"):
            ingest_clicked = st.button(
                "Ingest document",
                type="primary",
                icon=":material/publish:",
                width="stretch",
            )
        if ingest_clicked:
            with st.spinner("Chunking and embedding…"):
                success, message, warnings = ingest_upload(uploaded)
            set_flash("success" if success else "error", message)
            if success:
                st.session_state.uploader_nonce += 1
            st.rerun()

    sidebar_divider()

    section_label("Library", str(len(documents)))
    if not documents:
        st.markdown(
            """
            <div class="dc-empty-docs">
                <div class="dc-empty-docs-title">No documents yet</div>
                <div class="dc-empty-docs-hint">Upload a file above, then ask questions grounded in its contents.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for index, doc in enumerate(documents):
            filename = str(doc.get("filename", "document"))
            chunk_count = int(doc.get("chunk_count", 0))
            with st.container(key=f"dc-doc-{index}"):
                name_col, action_col = st.columns([5, 1], vertical_alignment="center")
                with name_col:
                    st.markdown(
                        f"""
                        <div class="dc-doc">
                            <div class="dc-doc-icon">{html.escape(document_icon_label(filename))}</div>
                            <div class="dc-doc-copy">
                                <div class="dc-doc-name" title="{html.escape(filename)}">{html.escape(filename)}</div>
                                <div class="dc-doc-meta">{chunk_count} chunk{'s' if chunk_count != 1 else ''}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with action_col:
                    if st.button(
                        f"Delete {filename}",
                        key=f"delete-{index}-{filename}",
                        icon=":material/delete:",
                        help=f"Delete {filename}",
                    ):
                        delete_document(filename)
                        st.rerun()

    st.markdown(
        f'<div class="dc-sidebar-footer"><span class="dc-footer-dot"></span>Local vector store · {provider_label()}</div>',
        unsafe_allow_html=True,
    )


prompt: str | None = None

if not st.session_state.messages:
    meta = (
        f"<strong>{len(documents)}</strong> document{'s' if len(documents) != 1 else ''}"
        f'<span class="dc-hero-meta-sep"></span><strong>{total_chunks}</strong> chunks indexed'
        f'<span class="dc-hero-meta-sep"></span><span>Answers with citations</span>'
    )
    st.markdown(
        f"""
        <section class="dc-hero">
            <div class="dc-eyebrow"><span class="dc-eyebrow-dot"></span>Retrieval-augmented answers</div>
            <h1>Ask anything about <span class="dc-gradient-text">your documents</span></h1>
            <p>Upload a PDF, DOCX, or TXT file and get grounded answers with clear, page-level citations.</p>
            <div class="dc-hero-meta">{meta}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    suggestions = [
        ("Summarize document", "Summarize the document", ":material/summarize:"),
        ("Key takeaways", "What are the key takeaways?", ":material/lightbulb:"),
        ("Important dates", "List all dates mentioned in the documents.", ":material/calendar_month:"),
    ]

    with st.container(key="dc-suggestions"):
        columns = st.columns(3, gap="small")
        for column, (label, suggestion_prompt, icon) in zip(columns, suggestions):
            with column:
                if st.button(
                    label,
                    key=f"suggestion-{label}",
                    icon=icon,
                    width="stretch",
                    disabled=not documents,
                    help=None if documents else "Upload a document to enable quick prompts.",
                ):
                    prompt = suggestion_prompt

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
