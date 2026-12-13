"""DocuChat frontend: three-pane document chat with settings for any model key.

Runs offline by default. The user can add a Groq, DeepSeek, OpenAI, Claude or
Gemini key in Settings, or point the app at a local Ollama server.
"""

from __future__ import annotations

import html
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.config import settings
from backend.llm import LLMError, build_llm_client
from backend.providers import DEFAULT_PROVIDER, PROVIDER_IDS, PROVIDER_SPECS, get_spec
from backend.rag_pipeline import RAGPipeline
from backend.retriever import get_retriever
from backend.vectorstore import get_vectorstore, ingest_and_store

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="DocuChat — AI Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
    "are", "was", "were", "what", "when", "where", "which", "who", "how", "why",
    "does", "do", "did", "can", "could", "should", "would", "about", "from",
    "this", "that", "these", "those", "it", "its", "be", "been", "by", "as",
    "at", "not", "you", "your", "me", "my", "we", "our", "tell", "show", "give",
}

# ==========================================
# 2. OBSIDIAN + EMERALD/AMBER GLASS CSS
# ==========================================
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }

#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"] { display: none !important; }

.stApp {
    background-color: #0B0F14;
    background-image:
        radial-gradient(circle at 36% 12%, rgba(16, 185, 129, 0.14) 0%, rgba(11, 15, 20, 0) 46%),
        radial-gradient(circle at 92% 90%, rgba(245, 158, 11, 0.06) 0%, rgba(11, 15, 20, 0) 40%);
}
.stApp, .stApp p, .stApp span, .stApp label, .stApp div { color: #E5E7EB; }
.stMainBlockContainer, .block-container {
    padding: 1rem 1.4rem 1.2rem 1.4rem !important;
    max-width: 100% !important;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background-color: #11161D !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
    width: 272px !important;
    min-width: 272px !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
[data-testid="stSidebarHeader"] { padding-bottom: 0; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.07); }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #6B7280 !important; }

.brand { display: flex; align-items: center; gap: 10px; margin-bottom: 14px; }
.brand-mark {
    width: 34px; height: 34px; border-radius: 9px;
    background: linear-gradient(135deg, #10B981, #059669);
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; color: #fff; box-shadow: 0 6px 18px rgba(16,185,129,0.28);
}
.brand-title { font-weight: 700; font-size: 1.02rem; color: #F9FAFB; line-height: 1.1; }
.brand-sub { font-size: 0.72rem; color: #9CA3AF; margin-top: 2px; }

.section-label {
    font-size: 0.72rem; color: #9CA3AF; font-weight: 600;
    letter-spacing: 0.04em; text-transform: uppercase; margin: 14px 0 6px 0;
}
.folder-row {
    display: flex; align-items: center; gap: 6px;
    font-size: 0.82rem; color: #D1D5DB; font-weight: 500; margin-bottom: 4px;
}
.model-pill {
    display: flex; align-items: center; gap: 8px;
    background: #161D26; border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px; padding: 8px 10px; font-size: 0.8rem; color: #E5E7EB;
}
.model-pill .dot { width: 7px; height: 7px; border-radius: 50%; background: #10B981; }
.model-pill .dot.off { background: #F59E0B; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] > button {
    background: #151C24; color: #E5E7EB;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 10px; font-weight: 500; font-size: 0.82rem;
    padding: 0.42rem 0.85rem; transition: all 0.18s ease; box-shadow: none;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPopover"] > button:hover {
    border-color: rgba(16, 185, 129, 0.5); background: #18202A; color: #F9FAFB;
}
.stButton > button:focus:not(:active), .stDownloadButton > button:focus:not(:active) {
    color: #F9FAFB; border-color: rgba(16, 185, 129, 0.5); box-shadow: none;
}
.stButton > button p { font-size: 0.82rem; }
.stButton > button[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #10B981, #0D9488);
    border: 1px solid rgba(16, 185, 129, 0.6); color: #04140F; font-weight: 600;
}
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #34D399, #10B981); color: #04140F;
}
.stButton > button[data-testid="stBaseButton-primary"] p { color: #04140F; }

.st-key-newchat .stButton > button {
    width: 100%; background: rgba(245, 158, 11, 0.06);
    border: 1px solid rgba(245, 158, 11, 0.55); color: #F3F4F6;
    padding: 0.55rem 1rem;
}
.st-key-newchat .stButton > button:hover {
    background: rgba(245, 158, 11, 0.15); border-color: #F59E0B;
}

.st-key-doclist .stButton > button {
    width: 100%; text-align: left; justify-content: flex-start;
    background: transparent; border: 1px solid transparent;
    border-radius: 8px; padding: 5px 8px; color: #E5E7EB; font-weight: 500;
}
.st-key-doclist .stButton > button:hover {
    background: rgba(255, 255, 255, 0.04); border-color: rgba(255, 255, 255, 0.08);
}
.st-key-doclist .stButton > button p {
    font-size: 0.82rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.st-key-doclist [data-testid="stVerticalBlock"] { gap: 0.1rem; }
.doc-meta { color: #6B7280; font-size: 0.7rem; margin: -3px 0 4px 34px; line-height: 1.2; }

/* Upload dropzone */
[data-testid="stFileUploaderDropzone"], [data-testid="stFileUploader"] section {
    background: rgba(16, 185, 129, 0.04) !important;
    border: 1px dashed rgba(16, 185, 129, 0.5) !important;
    border-radius: 12px !important;
    padding: 8px !important;
}
[data-testid="stFileUploader"] section button {
    background: rgba(16, 185, 129, 0.12) !important;
    border: 1px solid rgba(16, 185, 129, 0.4) !important;
    color: #34D399 !important;
}
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color: #9CA3AF !important; }

/* ---------- Workspace header ---------- */
.workspace-header {
    display: flex; align-items: center; justify-content: space-between;
    padding-bottom: 0.8rem; border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    margin-bottom: 0.9rem;
}
.breadcrumb { color: #9CA3AF; font-size: 0.85rem; }
.breadcrumb b { color: #F3F4F6; font-weight: 600; }

.connected-box {
    background: rgba(21, 28, 36, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px; padding: 8px 12px; font-size: 0.76rem;
}
.connected-title { color: #10B981; font-weight: 500; margin-bottom: 5px; }
.source-pill {
    display: inline-block; background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.10); border-radius: 6px;
    padding: 2px 8px; font-size: 0.7rem; color: #D1D5DB; margin-right: 4px;
}

/* ---------- Hero + starter cards ---------- */
.hero { text-align: center; padding: 1.6rem 1rem 1.4rem 1rem; }
.hero-title {
    font-size: 2.05rem; font-weight: 700; color: #F9FAFB;
    letter-spacing: -0.02em; margin-bottom: 0.45rem; line-height: 1.2;
}
.hero-title .amber { color: #F59E0B; }
.hero-sub { color: #9CA3AF; font-size: 0.9rem; max-width: 620px; margin: 0 auto; }

.st-key-starters .stButton > button {
    width: 100%; min-height: 74px; text-align: left; align-items: flex-start;
    justify-content: flex-start; padding: 12px 14px; border-radius: 12px;
    background: #141A22; border: 1px solid rgba(255, 255, 255, 0.08);
    white-space: normal; line-height: 1.35; margin-bottom: 2px;
}
.st-key-starters .stButton > button:hover {
    border-color: rgba(16, 185, 129, 0.45); background: #18202A;
    transform: translateY(-1px);
}
.st-key-starters .stButton > button div { width: 100%; justify-content: flex-start; text-align: left; }
.st-key-starters .stButton > button p {
    font-size: 0.82rem; color: #9CA3AF; text-align: left; width: 100%;
}
.st-key-starters .stButton > button strong { color: #F3F4F6; font-size: 0.88rem; }

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] { background: transparent; padding: 0; border: none; }
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] { display: none !important; }
[data-testid="stChatMessageContent"] {
    background: #141A22; border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 12px; padding: 0.85rem 1rem; color: #E5E7EB;
    font-size: 0.88rem; line-height: 1.6;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.10), rgba(245, 158, 11, 0.03));
    border-color: rgba(245, 158, 11, 0.22);
}

/* Chat input dock */
[data-testid="stBottomBlockContainer"] {
    max-width: 100% !important; padding: 0 400px 1.6rem 1.4rem !important;
    background: transparent;
}
[data-testid="stChatInput"] {
    background: #151C24 !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 14px !important;
    padding: 0.3rem 0.45rem !important;
    box-shadow: 0 14px 40px rgba(0, 0, 0, 0.5) !important;
}
[data-testid="stChatInput"], [data-testid="stChatInput"]:focus-within {
    outline: none !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(16, 185, 129, 0.55) !important;
    box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.22), 0 14px 40px rgba(0, 0, 0, 0.5) !important;
}
[data-testid="stChatInput"] textarea:focus, [data-testid="stChatInput"] textarea:focus-visible {
    outline: none !important; box-shadow: none !important;
}
[data-testid="stChatInput"] textarea {
    color: #F3F4F6 !important; font-size: 0.88rem !important;
    background: transparent !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: #6B7280 !important; }
[data-testid="stChatInputSubmitButton"] {
    background: linear-gradient(135deg, #10B981, #0D9488) !important;
    border: none !important; border-radius: 9px !important; color: #04140F !important;
}
[data-testid="stChatInputSubmitButton"] svg { fill: #04140F !important; color: #04140F !important; }

/* ---------- Chips ---------- */
.chip-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 1.1rem; }
.chip-active {
    background: rgba(16, 185, 129, 0.16); border: 1px solid rgba(16, 185, 129, 0.45);
    color: #34D399; font-size: 0.72rem; padding: 3px 10px; border-radius: 999px;
}
.chip-muted {
    background: #151C24; border: 1px solid rgba(255, 255, 255, 0.08);
    color: #9CA3AF; font-size: 0.72rem; padding: 3px 10px; border-radius: 999px;
}
.chip-model {
    background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.28);
    color: #FBBF24; font-size: 0.72rem; padding: 3px 10px; border-radius: 999px;
    margin-left: auto;
}

/* ---------- Preview pane ---------- */
.st-key-previewpane {
    background: #11161D; border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px; padding: 12px 14px 16px 14px;
    max-height: calc(100vh - 120px); overflow-y: auto;
}
.preview-header {
    display: flex; justify-content: space-between; align-items: center;
    font-weight: 600; font-size: 0.86rem; color: #F3F4F6;
    padding-bottom: 9px; border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 9px;
}
.page-bar {
    display: flex; justify-content: space-between; align-items: center;
    background: #161D26; border-radius: 8px; padding: 5px 10px;
    font-size: 0.74rem; color: #9CA3AF; margin-bottom: 10px;
}
.doc-sheet {
    background: #161D26; border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 10px; padding: 14px; font-size: 0.78rem;
    line-height: 1.6; color: #D1D5DB;
}
.doc-sheet h4 { color: #F9FAFB; font-size: 0.84rem; margin: 10px 0 4px 0; }
.doc-sheet .doc-name { font-weight: 700; color: #F9FAFB; margin-bottom: 8px; }
.hl-amber {
    background: rgba(245, 158, 11, 0.22); color: #FDE68A;
    padding: 1px 3px; border-radius: 3px;
}
.cite-tag { font-family: ui-monospace, monospace; font-size: 0.7rem; color: #10B981; }
.preview-empty { color: #6B7280; font-size: 0.78rem; line-height: 1.6; }
</style>
"""

st.markdown(BASE_CSS, unsafe_allow_html=True)

# ==========================================
# 3. STATE
# ==========================================
def init_state() -> None:
    """Create the session keys this app needs."""
    ss = st.session_state
    ss.setdefault("messages", [])
    if ss.get("provider") not in PROVIDER_SPECS:
        initial = settings.llm_provider.strip().lower()
        ss.provider = initial if initial in PROVIDER_SPECS else DEFAULT_PROVIDER
    ss.setdefault("provider_pick", ss.provider)
    ss.setdefault("api_keys", {})
    ss.setdefault("models", {})
    ss.setdefault("uploader_nonce", 0)
    ss.setdefault("processed_uploads", set())
    ss.setdefault("active_doc", None)
    ss.setdefault("preview_page", 1)
    ss.setdefault("preview_zoom", 1.0)
    ss.setdefault("show_preview", True)
    ss.setdefault("focus_mode", False)
    ss.setdefault("pending_prompt", None)
    ss.setdefault("chunk_cache", {})
    ss.setdefault("flash", [])
    ss.setdefault("secrets_loaded", False)


def load_secret_keys() -> None:
    """Copy provider keys from Streamlit secrets into this session, once."""
    if st.session_state.secrets_loaded:
        return
    for provider_id, spec in PROVIDER_SPECS.items():
        if not spec.key_env:
            continue
        try:
            value = st.secrets.get(spec.key_env, "")
        except Exception:
            value = ""
        if value and not st.session_state.api_keys.get(provider_id):
            st.session_state.api_keys[provider_id] = str(value).strip()
    st.session_state.secrets_loaded = True


def refresh_llm() -> None:
    """Drop the cached client so the next question uses the new setting."""
    st.session_state.pop("llm_token", None)
    st.session_state.pop("pipeline", None)


def active_llm():
    """Build or reuse the LLM client for the current provider settings."""
    provider_id = st.session_state.provider if st.session_state.provider in PROVIDER_SPECS else DEFAULT_PROVIDER
    spec = get_spec(provider_id)
    key = st.session_state.api_keys.get(provider_id, "")
    model = st.session_state.models.get(provider_id) or spec.default_model
    token = (provider_id, model, key)
    if st.session_state.get("llm_token") != token:
        st.session_state.llm = build_llm_client(
            provider=provider_id,
            api_key=(key or None),
            model=model,
        )
        st.session_state.pipeline = RAGPipeline(
            retriever=get_retriever(), llm=st.session_state.llm
        )
        st.session_state.llm_token = token
    return st.session_state.llm


def active_pipeline() -> RAGPipeline:
    """Return the pipeline that matches the current provider settings."""
    active_llm()
    return st.session_state.pipeline


init_state()
load_secret_keys()
llm = active_llm()
pipeline = active_pipeline()

# ==========================================
# 4. HELPERS
# ==========================================
def list_documents() -> list[dict[str, Any]]:
    """Return the stored documents with chunk and page counts."""
    try:
        return get_vectorstore().list_documents()
    except Exception:
        return []


def document_chunks(filename: str) -> list[dict[str, Any]]:
    """Return the stored text of one document, cached for this session."""
    cache = st.session_state.chunk_cache
    if filename not in cache:
        try:
            cache[filename] = get_vectorstore().get_chunks(filename)
        except Exception:
            cache[filename] = []
    return cache[filename]


def model_label() -> str:
    """Return the model name to show in the sidebar and the chat bar."""
    if llm.offline:
        return "Extractive search (offline)"
    return llm.model_name


def provider_state_line() -> tuple[str, bool]:
    """Return a short provider status line and whether it is offline."""
    if llm.offline:
        if llm.requested_provider != "offline":
            spec = get_spec(llm.requested_provider)
            return f"{spec.label} needs an API key. Add one in Settings.", True
        return "Offline. Answers quote your documents.", True
    if llm.provider == "ollama":
        return f"Local model: {llm.model_name}", False
    return f"{llm.spec.label} · {llm.model_name}", False


def friendly_error(exc: Exception) -> str:
    """Turn a low-level failure into one clear sentence for the user."""
    if isinstance(exc, LLMError):
        return str(exc)
    text = str(exc)
    low = text.lower()
    if "rate limit" in low or "429" in low:
        return "The provider rate limit was reached. Wait a minute and try again."
    if "connect" in low or "timeout" in low or "network" in low:
        return "Could not reach the model service. Check your internet connection."
    return f"The answer failed: {text}"


def ingest_upload(uploaded_file: Any) -> tuple[bool, str]:
    """Ingest one uploaded file and report the result."""
    filename = Path(getattr(uploaded_file, "name", "document")).name
    data = uploaded_file.getvalue()
    if len(data) > settings.max_upload_bytes:
        return False, f"{filename} is too large (max {settings.max_upload_mb} MB)."
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / filename
            tmp_path.write_bytes(data)
            result = ingest_and_store(tmp_path)
    except Exception as exc:
        return False, f"{filename}: {friendly_error(exc)}"

    if not result.get("chunks_added"):
        return False, f"No readable text found in {filename}."
    st.session_state.chunk_cache.clear()
    return True, f"Added {filename} ({result['chunks_added']} chunks)."


def highlight_sentences(text: str, query: str) -> str:
    """Escape text and mark the sentences that match the question."""
    keywords = [
        word
        for word in re.findall(r"[a-z0-9]+", (query or "").lower())
        if len(word) > 2 and word not in STOPWORDS
    ]
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    parts: list[str] = []
    for sentence in sentences:
        clean = sentence.strip()
        if not clean:
            continue
        escaped = html.escape(clean)
        low = clean.lower()
        matched = sum(1 for word in keywords if word in low)
        if keywords and matched >= max(1, len(keywords) // 2):
            escaped = f'<span class="hl-amber">{escaped}</span>'
        parts.append(escaped)
    return "<br><br>".join(parts) if parts else html.escape(text)


def last_sources() -> list[dict[str, Any]]:
    """Return the sources of the newest answer."""
    for message in reversed(st.session_state.messages):
        if message.get("role") == "assistant" and message.get("sources"):
            return message["sources"]
    return []


def resolve_active_doc(documents: list[dict[str, Any]]) -> str | None:
    """Pick the document shown in the preview pane."""
    names = [doc["filename"] for doc in documents]
    if not names:
        return None
    if st.session_state.active_doc in names:
        return st.session_state.active_doc
    for source in last_sources():
        if source.get("filename") in names:
            return source["filename"]
    return names[0]


def export_markdown() -> str:
    """Render the conversation as Markdown for the Export button."""
    lines = ["# DocuChat conversation", ""]
    for message in st.session_state.messages:
        who = "You" if message["role"] == "user" else "DocuChat"
        lines.append(f"**{who}:** {message.get('content', '')}")
        for source in message.get("sources") or []:
            lines.append(
                f"- Source: {source.get('filename')}, p.{source.get('page')}"
            )
        lines.append("")
    return "\n".join(lines) or "No messages yet."


def render_sources(sources: list[dict[str, Any]], key_prefix: str) -> None:
    """Show the pages an answer was built from."""
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for index, source in enumerate(sources):
            name = source.get("filename") or "unknown file"
            page = source.get("page", 1)
            st.markdown(f"**{name}** — page {page}")
            snippet = str(source.get("snippet") or "").strip()
            if snippet:
                st.caption(snippet[:240])
            if st.button("Open in preview", key=f"{key_prefix}_src_{index}"):
                st.session_state.active_doc = name
                st.session_state.preview_page = int(page or 1)
                st.session_state.show_preview = True
                st.rerun()


def apply_pending_prompt(prompt: str) -> None:
    """Queue a starter prompt for the next run."""
    st.session_state.pending_prompt = prompt


# ==========================================
# 5. SETTINGS DIALOG
# ==========================================
@st.dialog("Model settings", width="large")
def settings_dialog() -> None:
    """Let the user pick a provider, a model and their own API key."""
    st.caption(
        "DocuChat works offline with no key. Add your own key to get written "
        "answers from a model. Keys stay in this browser session and are not saved."
    )
    current = st.session_state.provider if st.session_state.provider in PROVIDER_SPECS else DEFAULT_PROVIDER
    provider_id = st.selectbox(
        "Provider",
        options=list(PROVIDER_IDS),
        index=list(PROVIDER_IDS).index(current),
        format_func=lambda pid: PROVIDER_SPECS[pid].label,
    )
    spec = get_spec(provider_id)
    st.caption(spec.tagline)

    key_value = st.session_state.api_keys.get(provider_id, "")
    if spec.kind == "ollama":
        st.caption(f"Ollama address: {settings.ollama_base_url}")

    models = list(spec.models)
    current_model = st.session_state.models.get(provider_id) or spec.default_model
    if current_model not in models:
        models.insert(0, current_model)

    # A form sends the key and the model together, so a click on Save always
    # saves what the user typed.
    with st.form("model_settings_form"):
        new_key = key_value
        if spec.needs_key:
            new_key = st.text_input(
                "API key",
                value=key_value,
                type="password",
                placeholder="Paste your key here",
                help=f"Name it {spec.key_env} in .env to skip this step.",
            )
            if spec.key_url:
                st.caption(f"Get a key: {spec.key_url}")
        model = st.selectbox(
            "Model",
            options=models,
            index=models.index(current_model),
            accept_new_options=True,
            help="Pick a listed model, or type a model name.",
        )
        saved = st.form_submit_button(
            "Save and use", type="primary", use_container_width=True
        )

    if saved:
        st.session_state.provider = provider_id
        st.session_state.provider_pick = provider_id
        st.session_state.models[provider_id] = (model or spec.default_model).strip()
        if spec.needs_key:
            st.session_state.api_keys[provider_id] = (new_key or "").strip()
        refresh_llm()
        st.rerun(scope="app")

    if st.button("Use offline", use_container_width=True):
        st.session_state.provider = DEFAULT_PROVIDER
        st.session_state.provider_pick = DEFAULT_PROVIDER
        refresh_llm()
        st.rerun(scope="app")

    st.divider()
    st.caption("You can also set a key in the `.env` file or in the app secrets.")


# ==========================================
# 6. INPUT (pinned at the bottom)
# ==========================================
typed = st.chat_input(
    "Ask a question about your documents, analyze trends, or synthesize insights..."
)
pending = st.session_state.pop("pending_prompt", None)
prompt = typed or pending

documents = list_documents()
active_doc = resolve_active_doc(documents)

# ==========================================
# 7. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">📄</div>
            <div>
                <div class="brand-title">DocuChat</div>
                <div class="brand-sub">AI Document Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    picked = st.selectbox(
        "Provider",
        options=list(PROVIDER_IDS),
        index=list(PROVIDER_IDS).index(st.session_state.provider),
        format_func=lambda pid: PROVIDER_SPECS[pid].label,
        key="provider_pick",
        label_visibility="collapsed",
    )
    if picked != st.session_state.provider:
        st.session_state.provider = picked
        refresh_llm()
        st.rerun()

    spec = get_spec(st.session_state.provider)
    if spec.kind == "offline":
        st.markdown(
            '<div class="model-pill"><span class="dot off"></span>'
            "Offline · no API key</div>",
            unsafe_allow_html=True,
        )
    else:
        models = list(spec.models)
        current_model = st.session_state.models.get(spec.id) or spec.default_model
        if current_model not in models:
            models.insert(0, current_model)
        chosen_model = st.selectbox(
            "Model",
            options=models,
            index=models.index(current_model),
            accept_new_options=True,
            key=f"model_pick_{spec.id}",
            label_visibility="collapsed",
        )
        if chosen_model and chosen_model != current_model:
            st.session_state.models[spec.id] = chosen_model.strip()
            refresh_llm()
            st.rerun()

    state_line, is_offline = provider_state_line()
    st.caption(("⚠️ " if is_offline else "") + state_line)

    with st.container(key="newchat"):
        if st.button("+ New Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.active_doc = None
            st.session_state.preview_page = 1
            st.rerun()

    st.markdown('<div class="section-label">Knowledge base</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="folder-row">⌄ 📁 Documents</div>', unsafe_allow_html=True
    )

    if not documents:
        st.caption("No files yet. Upload one below.")
    else:
        with st.container(key="doclist"):
            for doc in documents:
                name = doc["filename"]
                selected = "● " if name == active_doc else ""
                if st.button(
                    f"{selected}📄 {name}",
                    key=f"doc_{name}",
                    use_container_width=True,
                ):
                    st.session_state.active_doc = name
                    st.session_state.preview_page = 1
                    st.session_state.show_preview = True
                    st.rerun()
                pages = int(doc.get("page_count", 1))
                page_word = "page" if pages == 1 else "pages"
                st.markdown(
                    f'<div class="doc-meta">{doc.get("chunk_count", 0)} chunks · '
                    f'{pages} {page_word}</div>',
                    unsafe_allow_html=True,
                )

    st.markdown('<div class="section-label">Add a document</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Upload a document",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"up_{st.session_state.uploader_nonce}",
        help=f"Max {settings.max_upload_mb} MB per file.",
    )
    st.caption("Drop or click to upload · Max 200 MB (PDF, DOCX, TXT)")

    for note in st.session_state.flash:
        st.success(note) if note.startswith("Added") else st.error(note)
    st.session_state.flash = []

    if uploads:
        done = st.session_state.processed_uploads
        fresh = [f for f in uploads if (f.name, getattr(f, "size", 0)) not in done]
        if fresh:
            with st.spinner("Reading files..."):
                for uploaded in fresh:
                    ok, message = ingest_upload(uploaded)
                    st.session_state.flash.append(message)
                    if ok:
                        done.add((uploaded.name, getattr(uploaded, "size", 0)))
            st.session_state.uploader_nonce += 1
            refresh_llm()
            st.rerun()

    st.divider()
    footer_left, footer_right = st.columns([3, 1])
    with footer_left:
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:8px;">
                <div style="width:26px; height:26px; border-radius:50%; background:#1F2937;
                            display:flex; align-items:center; justify-content:center; font-size:0.75rem;">👤</div>
                <span style="font-size:0.8rem; color:#E5E7EB; font-weight:500;">Saim Saeed</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with footer_right:
        if st.button("⚙", help="Model settings", key="gear"):
            settings_dialog()

# ==========================================
# 8. WORKSPACE + PREVIEW PANES
# ==========================================
if st.session_state.focus_mode:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] { display: none !important; }
        .st-key-preview { display: none !important; }
        .stMainBlockContainer { padding-left: 3rem !important; padding-right: 3rem !important; }
        [data-testid="stBottomBlockContainer"] { padding-right: 3rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

if st.session_state.show_preview:
    center_col, right_col = st.columns([2.35, 1.0], gap="medium")
else:
    center_col = st.container()
    right_col = None

# ----- Center: header -----
with center_col:
    head_left, head_share, head_export, head_full, head_split = st.columns(
        [3.2, 0.8, 0.9, 1.15, 1.1]
    )
    with head_left:
        workspace_name = Path(active_doc).stem if active_doc else "New workspace"
        st.markdown(
            f'<div class="breadcrumb">Workspace / <b>{html.escape(workspace_name)}</b></div>',
            unsafe_allow_html=True,
        )
    with head_share:
        with st.popover("Share", use_container_width=True):
            st.caption("Copy this text to share the conversation.")
            st.code(export_markdown()[:2000], language="markdown")
    with head_export:
        st.download_button(
            "Export",
            data=export_markdown(),
            file_name="docuchat-chat.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with head_full:
        label = "Exit" if st.session_state.focus_mode else "Full screen"
        if st.button(label, use_container_width=True):
            st.session_state.focus_mode = not st.session_state.focus_mode
            st.rerun()
    with head_split:
        label = "Hide pane" if st.session_state.show_preview else "Split view"
        if st.button(label, use_container_width=True):
            st.session_state.show_preview = not st.session_state.show_preview
            st.rerun()

    # ----- Connected sources -----
    total_chunks = sum(int(doc.get("chunk_count", 0)) for doc in documents)
    if documents:
        pills = "".join(
            f'<span class="source-pill">📄 {html.escape(Path(doc["filename"]).stem)}</span>'
            for doc in documents[:2]
        )
        extra = (
            f'<span class="source-pill">+{len(documents) - 2} more</span>'
            if len(documents) > 2
            else ""
        )
        st.markdown(
            f"""
            <div style="display:flex; justify-content:flex-end; margin-bottom:1rem;">
                <div class="connected-box">
                    <div class="connected-title">🔗 Connected sources: {len(documents)} files
                        ({total_chunks} chunks)</div>
                    <div>{pills}{extra}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ----- Conversation -----
    if not st.session_state.messages and not prompt:
        st.markdown(
            """
            <div class="hero">
                <div class="hero-title">Chat with your <span class="amber">knowledge base</span> 🔗</div>
                <div class="hero-sub">Upload PDFs, DOCX, or TXT files to get grounded answers
                    with verifiable inline citations.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        starters = [
            ("Executive Summary", "Generate instant overview & takeaways",
             "Give me an executive summary of the documents."),
            ("Extract Key Metrics", "Identify financial & performance data",
             "Extract the key metrics and numbers from the documents."),
            ("Compare Clauses", "Compare terms across active files",
             "Compare the terms and clauses across the documents."),
            ("Action Items & Dates", "Extract deadlines, milestones & events",
             "List the action items and important dates in the documents."),
        ]
        with st.container(key="starters"):
            for row in range(2):
                left, right = st.columns(2)
                for cell, index in ((left, row * 2), (right, row * 2 + 1)):
                    title, desc, starter_prompt = starters[index]
                    with cell:
                        if st.button(
                            f"**{title}**  \n{desc}",
                            key=f"starter_{index}",
                            use_container_width=True,
                        ):
                            apply_pending_prompt(starter_prompt)
                            st.rerun()
    else:
        for index, message in enumerate(st.session_state.messages):
            with st.chat_message(message["role"]):
                st.markdown(message.get("content", ""))
                render_sources(message.get("sources") or [], f"m{index}")

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                slot = st.empty()
                answer = ""
                sources: list[dict[str, Any]] = []
                if not documents:
                    answer = "⚠️ Upload a document first, then ask again."
                    slot.markdown(answer)
                else:
                    try:
                        for event in pipeline.stream_answer(prompt):
                            kind = event.get("type")
                            if kind == "sources":
                                sources = event.get("sources") or []
                            elif kind == "token":
                                answer += event.get("token", "")
                                slot.markdown(f"{answer}▌")
                            elif kind == "error":
                                raise LLMError(event.get("detail") or "Pipeline error")
                            elif kind == "done":
                                slot.markdown(answer)
                    except Exception as exc:
                        message_text = friendly_error(exc)
                        answer = (
                            (answer + "\n\n" if answer.strip() else "")
                            + f"⚠️ {message_text}"
                        )
                        slot.markdown(answer)
                        sources = []

                if sources:
                    first = sources[0]
                    st.session_state.active_doc = first.get("filename")
                    st.session_state.preview_page = int(first.get("page") or 1)
                    st.session_state.show_preview = True
                render_sources(sources, "live")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
            st.rerun()

    # ----- Chip row -----
    st.markdown(
        f"""
        <div class="chip-row">
            <span class="chip-active">🔗 Citation mode</span>
            <span class="chip-muted">Summarize the documents</span>
            <span class="chip-muted">What are the key deadlines?</span>
            <span class="chip-model">✦ {html.escape(model_label())}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----- Right: preview and citations -----
if right_col is not None:
    with right_col:
        with st.container(key="previewpane"):
            st.markdown(
                '<div class="preview-header"><span>📄 Document preview</span>'
                '<span style="color:#9CA3AF;">Citations</span></div>',
                unsafe_allow_html=True,
            )

            if not documents:
                st.markdown(
                    '<div class="preview-empty">Upload a document to see its text here. '
                    "Citations from your answers will open on this page.</div>",
                    unsafe_allow_html=True,
                )
            else:
                doc = next(
                    (d for d in documents if d["filename"] == active_doc), documents[0]
                )
                name = doc["filename"]
                page_count = max(int(doc.get("page_count", 1)), 1)
                page = min(max(int(st.session_state.preview_page), 1), page_count)

                pager_left, pager_mid, pager_right = st.columns([1, 2, 1])
                if pager_left.button(
                    "‹", key="page_prev", use_container_width=True, disabled=page_count <= 1
                ):
                    st.session_state.preview_page = max(1, page - 1)
                    st.rerun()
                with pager_mid:
                    st.markdown(
                        f'<div style="text-align:center; font-size:0.74rem; color:#9CA3AF; '
                        f'padding-top:8px;">Page {page} of {page_count}</div>',
                        unsafe_allow_html=True,
                    )
                if pager_right.button(
                    "›", key="page_next", use_container_width=True, disabled=page_count <= 1
                ):
                    st.session_state.preview_page = min(page_count, page + 1)
                    st.rerun()

                zoom_out, zoom_mid, zoom_in, close_col = st.columns([1, 1, 1, 1])
                if zoom_out.button("−", key="zoom_out", use_container_width=True):
                    st.session_state.preview_zoom = max(0.8, st.session_state.preview_zoom - 0.1)
                    st.rerun()
                with zoom_mid:
                    st.markdown(
                        f'<div style="text-align:center; font-size:0.7rem; color:#6B7280; '
                        f'padding-top:8px;">{int(st.session_state.preview_zoom * 100)}%</div>',
                        unsafe_allow_html=True,
                    )
                if zoom_in.button("+", key="zoom_in", use_container_width=True):
                    st.session_state.preview_zoom = min(1.6, st.session_state.preview_zoom + 0.1)
                    st.rerun()
                if close_col.button("✕", key="close_preview", use_container_width=True):
                    st.session_state.show_preview = False
                    st.rerun()

                chunks = [
                    chunk for chunk in document_chunks(name)
                    if int(chunk.get("page", 1)) == page
                ]
                body = "\n\n".join(chunk["text"] for chunk in chunks)
                query = ""
                for source in last_sources():
                    if source.get("filename") == name and int(source.get("page", 1)) == page:
                        query = str(source.get("snippet") or "")
                        break

                if body:
                    sheet = highlight_sentences(body, query)
                    font = 0.78 * float(st.session_state.preview_zoom)
                    st.markdown(
                        f'<div class="doc-sheet" style="font-size:{font:.2f}rem;">'
                        f'<div class="doc-name">{html.escape(name)}</div>'
                        f"{sheet}"
                        f'<div style="margin-top:10px;"><span class="cite-tag">'
                        f"[{html.escape(name)}, p.{page}]</span></div>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="preview-empty">No stored text on this page.</div>',
                        unsafe_allow_html=True,
                    )

                sources = last_sources()
                if sources:
                    st.markdown(
                        '<div class="section-label" style="margin-top:14px;">Cited in the answer</div>',
                        unsafe_allow_html=True,
                    )
                    for index, source in enumerate(sources):
                        if st.button(
                            f'🔗 {Path(str(source.get("filename"))).stem} · p.{source.get("page")}',
                            key=f"cite_{index}",
                            use_container_width=True,
                        ):
                            st.session_state.active_doc = source.get("filename")
                            st.session_state.preview_page = int(source.get("page") or 1)
                            st.rerun()
