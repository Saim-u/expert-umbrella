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

PREMIUM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;450;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

    :root {
        --dc-bg: #0E1117;
        --dc-bg-deep: #090C12;
        --dc-sidebar: #0B0F17;
        --dc-surface: #141A25;
        --dc-surface-raised: #1A2130;
        --dc-surface-soft: #111722;
        --dc-border: #232C3B;
        --dc-border-strong: #303B4F;
        --dc-text: #F8FAFC;
        --dc-text-muted: #A3B0C2;
        --dc-text-subtle: #6B7A90;
        --dc-primary: #6366F1;
        --dc-primary-strong: #4F46E5;
        --dc-primary-soft: rgba(99, 102, 241, 0.12);
        --dc-primary-border: rgba(99, 102, 241, 0.38);
        --dc-success: #10B981;
        --dc-warning: #F59E0B;
        --dc-danger: #F87171;
        --dc-radius-xs: 8px;
        --dc-radius-sm: 10px;
        --dc-radius-md: 14px;
        --dc-radius-lg: 18px;
        --dc-radius-xl: 24px;
        --dc-font: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        --dc-font-display: "Plus Jakarta Sans", "Inter", sans-serif;
        --dc-shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.22);
        --dc-shadow-md: 0 12px 30px -18px rgba(0, 0, 0, 0.75);
        --dc-shadow-lg: 0 26px 60px -30px rgba(0, 0, 0, 0.85);
        --dc-glow: 0 0 0 1px rgba(99, 102, 241, 0.18), 0 18px 46px -26px rgba(99, 102, 241, 0.55);
    }

    html, body, [data-testid="stApp"] {
        font-family: var(--dc-font) !important;
        color: var(--dc-text) !important;
        background-color: var(--dc-bg) !important;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
        text-rendering: optimizeLegibility;
    }

    [data-testid="stApp"] {
        background:
            radial-gradient(1100px 620px at 78% -12%, rgba(99, 102, 241, 0.12), transparent 62%),
            radial-gradient(900px 520px at 8% 112%, rgba(14, 165, 233, 0.07), transparent 64%),
            linear-gradient(180deg, #0E1117 0%, #0C1016 100%) !important;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: transparent !important;
    }

    ::selection {
        background: rgba(99, 102, 241, 0.38);
        color: #FFFFFF;
    }

    * {
        scrollbar-width: thin;
        scrollbar-color: rgba(148, 163, 184, 0.28) transparent;
    }

    ::-webkit-scrollbar {
        width: 9px;
        height: 9px;
    }

    ::-webkit-scrollbar-track {
        background: transparent;
    }

    ::-webkit-scrollbar-thumb {
        background: rgba(148, 163, 184, 0.24);
        border: 2px solid transparent;
        border-radius: 999px;
        background-clip: content-box;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: rgba(148, 163, 184, 0.4);
        background-clip: content-box;
    }

    #MainMenu,
    [data-testid="stMainMenu"],
    [data-testid="stToolbar"],
    [data-testid="stAppDeployButton"],
    [data-testid="stStatusWidget"],
    .stDeployButton,
    footer {
        display: none !important;
        visibility: hidden !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
        height: 2.25rem !important;
        pointer-events: none;
    }

    [data-testid="stHeader"] * {
        pointer-events: auto;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 940px !important;
        margin: 0 auto !important;
        padding: 1.25rem 1.5rem 9.5rem !important;
    }

    [data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) {
        padding-bottom: 1.5rem !important;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: var(--dc-font-display) !important;
        color: var(--dc-text) !important;
        letter-spacing: -0.025em;
    }

    p, li, span, label, div {
        font-family: var(--dc-font);
    }

    a {
        color: #93C5FD !important;
        text-decoration: none;
        transition: color 0.15s ease;
    }

    a:hover {
        color: #BFDBFE !important;
    }

    hr {
        border: none !important;
        border-top: 1px solid var(--dc-border) !important;
        margin: 1rem 0 !important;
    }

    code {
        font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
        font-size: 0.84em;
        color: #C7D2FE;
        background: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(99, 102, 241, 0.14);
        border-radius: 6px;
        padding: 0.1rem 0.35rem;
    }

    pre {
        background: #090C12 !important;
        border: 1px solid var(--dc-border) !important;
        border-radius: var(--dc-radius-sm) !important;
        padding: 1rem 1.1rem !important;
        overflow-x: auto;
    }

    pre code {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        color: #DDE4F0 !important;
    }

    [data-testid="stSidebar"] {
        background:
            radial-gradient(420px 240px at 0% 0%, rgba(99, 102, 241, 0.1), transparent 72%),
            linear-gradient(180deg, #0B0F17 0%, #090D14 100%) !important;
        border-right: 1px solid rgba(48, 59, 79, 0.6) !important;
        box-shadow: 18px 0 48px -42px rgba(0, 0, 0, 0.9);
    }

    [data-testid="stSidebarContent"] {
        background: transparent !important;
    }

    [data-testid="stSidebarUserContent"] {
        padding: 0.35rem 1.15rem 1.5rem !important;
    }

    [data-testid="stSidebarHeader"] {
        padding-bottom: 0.25rem !important;
    }

    [data-testid="stSidebarCollapseButton"] button {
        color: var(--dc-text-subtle) !important;
        border-radius: var(--dc-radius-xs) !important;
        transition: color 0.15s ease, background 0.15s ease !important;
    }

    [data-testid="stSidebarCollapseButton"] button:hover {
        color: var(--dc-text) !important;
        background: rgba(99, 102, 241, 0.12) !important;
    }

    [data-testid="stSidebarResizeHandle"]:hover {
        background: rgba(99, 102, 241, 0.4) !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--dc-text-muted);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {
        color: var(--dc-text);
        font-weight: 600;
    }

    .dc-brand {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        padding: 0.4rem 0 1rem;
    }

    .dc-brand-mark {
        width: 42px;
        height: 42px;
        flex: 0 0 42px;
        display: grid;
        place-items: center;
        border-radius: 13px;
        background: linear-gradient(135deg, #6366F1 0%, #7C3AED 55%, #0EA5E9 100%);
        border: 1px solid rgba(165, 180, 252, 0.42);
        box-shadow: 0 10px 26px -12px rgba(99, 102, 241, 0.85);
        color: #FFFFFF;
    }

    .dc-brand-copy {
        min-width: 0;
    }

    .dc-brand-name {
        font-family: var(--dc-font-display);
        font-size: 1.06rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        line-height: 1.15;
        color: var(--dc-text);
    }

    .dc-brand-tagline {
        margin-top: 0.15rem;
        font-size: 0.7rem;
        font-weight: 500;
        letter-spacing: 0.04em;
        color: var(--dc-text-subtle);
    }

    .dc-status {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.55rem 0.72rem;
        margin-bottom: 0.9rem;
        border-radius: var(--dc-radius-sm);
        border: 1px solid rgba(16, 185, 129, 0.22);
        background: linear-gradient(180deg, rgba(16, 185, 129, 0.1), rgba(16, 185, 129, 0.04));
        color: #86EFAC;
        font-size: 0.76rem;
        font-weight: 500;
        letter-spacing: 0.01em;
    }

    .dc-status-dot {
        width: 7px;
        height: 7px;
        flex: 0 0 7px;
        border-radius: 50%;
        background: var(--dc-success);
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.14);
        animation: dcPulse 2.6s ease-in-out infinite;
    }

    .dc-status.is-warn {
        border-color: rgba(245, 158, 11, 0.24);
        background: linear-gradient(180deg, rgba(245, 158, 11, 0.1), rgba(245, 158, 11, 0.035));
        color: #FCD34D;
    }

    .dc-status.is-warn .dc-status-dot {
        background: var(--dc-warning);
        box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.14);
    }

    .dc-status-meta {
        margin-left: auto;
        font-size: 0.66rem;
        font-weight: 500;
        color: rgba(148, 163, 184, 0.72);
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .dc-flash {
        display: flex;
        align-items: flex-start;
        gap: 0.5rem;
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.85rem;
        border-radius: var(--dc-radius-sm);
        font-size: 0.78rem;
        line-height: 1.45;
        border: 1px solid var(--dc-border);
        background: var(--dc-surface-soft);
        color: var(--dc-text-muted);
        animation: dcRise 0.25s ease both;
    }

    .dc-flash.is-success {
        border-color: rgba(16, 185, 129, 0.24);
        background: rgba(16, 185, 129, 0.08);
        color: #A7F3D0;
    }

    .dc-flash.is-error {
        border-color: rgba(248, 113, 113, 0.26);
        background: rgba(248, 113, 113, 0.08);
        color: #FECACA;
    }

    .dc-section {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin: 0.7rem 0 0.55rem;
        font-size: 0.67rem;
        font-weight: 600;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        color: var(--dc-text-subtle);
    }

    .dc-count-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 20px;
        height: 19px;
        padding: 0 0.4rem;
        border-radius: 999px;
        border: 1px solid var(--dc-border);
        background: rgba(99, 102, 241, 0.1);
        color: #C7D2FE;
        font-size: 0.64rem;
        font-weight: 600;
        letter-spacing: 0;
    }

    .dc-sidebar-divider {
        height: 1px;
        margin: 0.9rem 0;
        background: linear-gradient(90deg, transparent, rgba(48, 59, 79, 0.9) 18%, rgba(48, 59, 79, 0.9) 82%, transparent);
    }

    .dc-empty-docs {
        padding: 0.85rem 0.9rem;
        border: 1px dashed var(--dc-border-strong);
        border-radius: var(--dc-radius-sm);
        background: rgba(255, 255, 255, 0.014);
    }

    .dc-empty-docs-title {
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--dc-text-muted);
    }

    .dc-empty-docs-hint {
        margin-top: 0.2rem;
        font-size: 0.7rem;
        line-height: 1.45;
        color: var(--dc-text-subtle);
    }

    .dc-doc {
        display: flex;
        align-items: center;
        gap: 0.62rem;
        min-width: 0;
        padding: 0.12rem 0;
    }

    .dc-doc-icon {
        width: 32px;
        height: 32px;
        flex: 0 0 32px;
        display: grid;
        place-items: center;
        border-radius: 9px;
        border: 1px solid rgba(99, 102, 241, 0.2);
        background: linear-gradient(160deg, rgba(99, 102, 241, 0.16), rgba(99, 102, 241, 0.05));
        color: #A5B4FC;
        font-size: 0.52rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }

    .dc-doc-copy {
        min-width: 0;
        flex: 1 1 auto;
    }

    .dc-doc-name {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-size: 0.8rem;
        font-weight: 500;
        color: var(--dc-text);
    }

    .dc-doc-meta {
        margin-top: 0.1rem;
        font-size: 0.67rem;
        color: var(--dc-text-subtle);
    }

    [class*="st-key-dc-doc-"] {
        padding: 0.18rem 0.2rem 0.18rem 0.35rem;
        border-radius: var(--dc-radius-xs);
        transition: background 0.15s ease;
    }

    [class*="st-key-dc-doc-"]:hover {
        background: rgba(255, 255, 255, 0.025);
    }

    [class*="st-key-dc-doc-"] [data-testid="stHorizontalBlock"] {
        align-items: center !important;
        gap: 0.2rem !important;
    }

    [class*="st-key-dc-doc-"] [data-testid="stButton"] button {
        width: 30px !important;
        min-width: 30px !important;
        height: 30px !important;
        min-height: 30px !important;
        padding: 0 !important;
        border: 1px solid transparent !important;
        border-radius: var(--dc-radius-xs) !important;
        background: transparent !important;
        color: var(--dc-text-subtle) !important;
        box-shadow: none !important;
        transform: none !important;
    }

    [class*="st-key-dc-doc-"] [data-testid="stButton"] button:hover {
        border-color: rgba(248, 113, 113, 0.28) !important;
        background: rgba(248, 113, 113, 0.08) !important;
        color: #FCA5A5 !important;
        transform: none !important;
        box-shadow: none !important;
    }

    [class*="st-key-dc-doc-"] [data-testid="stButton"] button svg {
        width: 15px !important;
        height: 15px !important;
    }

    [class*="st-key-dc-doc-"] [data-testid="stButton"] [data-testid="stMarkdownContainer"] {
        position: absolute !important;
        width: 1px !important;
        height: 1px !important;
        margin: -1px !important;
        padding: 0 !important;
        overflow: hidden !important;
        clip: rect(0 0 0 0) !important;
        white-space: nowrap !important;
        border: 0 !important;
    }

    .dc-sidebar-footer {
        display: flex;
        align-items: center;
        gap: 0.42rem;
        padding-top: 0.35rem;
        font-size: 0.66rem;
        letter-spacing: 0.03em;
        color: var(--dc-text-subtle);
    }

    .dc-footer-dot {
        width: 5px;
        height: 5px;
        border-radius: 50%;
        background: rgba(148, 163, 184, 0.5);
    }

    [data-testid="stFileUploader"] {
        margin-bottom: 0.35rem;
    }

    [data-testid="stFileUploaderDropzone"] {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 0.62rem !important;
        min-height: 126px;
        padding: 1rem !important;
        border: 1.5px dashed rgba(79, 95, 122, 0.72) !important;
        border-radius: var(--dc-radius-md) !important;
        background:
            radial-gradient(220px 120px at 50% 0%, rgba(99, 102, 241, 0.1), transparent 78%),
            linear-gradient(180deg, rgba(20, 26, 37, 0.92), rgba(14, 18, 26, 0.92)) !important;
        transition: border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(99, 102, 241, 0.68) !important;
        background:
            radial-gradient(240px 130px at 50% 0%, rgba(99, 102, 241, 0.16), transparent 78%),
            linear-gradient(180deg, rgba(23, 29, 42, 0.96), rgba(15, 19, 28, 0.96)) !important;
        box-shadow: var(--dc-glow) !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] {
        display: flex !important;
        flex-direction: column;
        align-items: center;
        gap: 0.25rem;
        color: var(--dc-text-muted) !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] > div {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 0.25rem;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] p {
        color: var(--dc-text-muted) !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] small {
        margin-top: 0.18rem;
        color: var(--dc-text-subtle) !important;
        font-size: 0.68rem !important;
        letter-spacing: 0.015em;
    }

    [data-testid="stFileUploaderDropzone"] button {
        min-height: 31px !important;
        height: 31px !important;
        padding: 0 0.78rem !important;
        border-radius: var(--dc-radius-xs) !important;
        font-size: 0.75rem !important;
        font-weight: 500 !important;
    }

    [data-testid="stFileUploaderDropzone"] svg {
        color: #A5B4FC !important;
    }

    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploaderFileName"] {
        color: var(--dc-text-muted) !important;
        font-size: 0.76rem !important;
    }

    [data-testid="stFileUploaderDeleteBtn"] button {
        color: var(--dc-text-subtle) !important;
        border: none !important;
        background: transparent !important;
    }

    [data-testid="stFileUploaderDeleteBtn"] button:hover {
        color: #FCA5A5 !important;
    }

    [data-testid="stButton"] button {
        font-family: var(--dc-font) !important;
        font-weight: 500 !important;
        border-radius: var(--dc-radius-sm) !important;
        transition: background 0.17s ease, border-color 0.17s ease, color 0.17s ease,
            transform 0.17s ease, box-shadow 0.17s ease, filter 0.17s ease !important;
    }

    [data-testid="stBaseButton-secondary"] {
        border: 1px solid var(--dc-border) !important;
        background: rgba(255, 255, 255, 0.028) !important;
        color: var(--dc-text) !important;
        box-shadow: var(--dc-shadow-sm) !important;
    }

    [data-testid="stBaseButton-secondary"]:hover {
        border-color: var(--dc-primary-border) !important;
        background: rgba(99, 102, 241, 0.11) !important;
        color: #E0E7FF !important;
        transform: translateY(-1px);
        box-shadow: 0 14px 30px -20px rgba(99, 102, 241, 0.7) !important;
    }

    [data-testid="stBaseButton-primary"],
    button[kind="primary"] {
        border: 1px solid rgba(129, 140, 248, 0.55) !important;
        background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 16px 34px -18px rgba(79, 70, 229, 0.9) !important;
    }

    [data-testid="stBaseButton-primary"]:hover,
    button[kind="primary"]:hover {
        border-color: rgba(165, 180, 252, 0.75) !important;
        background: linear-gradient(135deg, #6D70F5 0%, #5B52F0 100%) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
        box-shadow: 0 22px 44px -20px rgba(79, 70, 229, 1) !important;
    }

    [data-testid="stBaseButton-primary"]:active,
    button[kind="primary"]:active {
        transform: translateY(0) scale(0.995);
        filter: brightness(0.97);
    }

    [data-testid="stButton"] button:focus-visible,
    [data-testid="stChatInputSubmitButton"]:focus-visible,
    [data-testid="stFileUploaderDropzone"] button:focus-visible {
        outline: 2px solid rgba(129, 140, 248, 0.75) !important;
        outline-offset: 2px !important;
    }

    [data-testid="stButton"] button:disabled {
        opacity: 0.42 !important;
        cursor: not-allowed !important;
        transform: none !important;
        box-shadow: none !important;
    }

    [data-testid="stButton"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.84rem !important;
        font-weight: 500 !important;
    }

    [data-testid="stAlertContainer"] {
        border: 1px solid var(--dc-border) !important;
        border-radius: var(--dc-radius-sm) !important;
        background: var(--dc-surface) !important;
        color: var(--dc-text-muted) !important;
        box-shadow: var(--dc-shadow-sm) !important;
    }

    [data-testid="stAlertContainer"] p,
    [data-testid="stAlertContainer"] span {
        color: inherit !important;
        font-size: 0.8rem !important;
    }

    [data-testid="stAlertContentSuccess"] {
        color: #A7F3D0 !important;
    }

    [data-testid="stAlertContentInfo"] {
        color: #BFDBFE !important;
    }

    [data-testid="stAlertContentWarning"] {
        color: #FDE68A !important;
    }

    [data-testid="stAlertContentError"] {
        color: #FECACA !important;
    }

    [data-testid="stSpinner"] {
        color: var(--dc-text-muted) !important;
    }

    [data-testid="stSpinner"] > div {
        border-top-color: var(--dc-primary) !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    small {
        color: var(--dc-text-subtle) !important;
    }

    .dc-hero {
        position: relative;
        max-width: 780px;
        margin: 0 auto;
        padding: 3.2rem 0 1.4rem;
        text-align: center;
    }

    .dc-hero::before {
        content: "";
        position: absolute;
        inset: -30px 6% auto 6%;
        height: 280px;
        z-index: 0;
        background: radial-gradient(58% 100% at 50% 0%, rgba(99, 102, 241, 0.24), transparent 72%);
        filter: blur(18px);
        pointer-events: none;
    }

    .dc-hero > * {
        position: relative;
        z-index: 1;
    }

    .dc-hero [data-testid="stHeaderActionElements"],
    [data-testid="stChatMessageContent"] [data-testid="stHeaderActionElements"] {
        display: none !important;
    }

    .dc-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        margin-bottom: 1.15rem;
        padding: 0.34rem 0.72rem;
        border: 1px solid rgba(99, 102, 241, 0.26);
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.08);
        color: #C7D2FE;
        font-size: 0.71rem;
        font-weight: 500;
        letter-spacing: 0.015em;
        box-shadow: 0 10px 30px -24px rgba(99, 102, 241, 0.9);
    }

    .dc-eyebrow-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #818CF8;
        box-shadow: 0 0 0 3px rgba(129, 140, 248, 0.14);
    }

    .dc-hero h1 {
        max-width: 19ch;
        margin: 0 auto 0.95rem;
        font-size: clamp(2.05rem, 4.2vw, 2.95rem);
        font-weight: 800;
        line-height: 1.08;
        letter-spacing: -0.04em;
        color: var(--dc-text);
    }

    .dc-gradient-text {
        background: linear-gradient(94deg, #E0E7FF 0%, #A5B4FC 38%, #818CF8 62%, #38BDF8 100%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        color: transparent;
    }

    .dc-hero p {
        max-width: 54ch;
        margin: 0 auto;
        color: var(--dc-text-muted);
        font-size: 0.98rem;
        line-height: 1.68;
    }

    .dc-hero-meta {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: center;
        gap: 0.45rem 0.75rem;
        margin-top: 1.25rem;
        font-size: 0.73rem;
        color: var(--dc-text-subtle);
    }

    .dc-hero-meta strong {
        color: var(--dc-text-muted);
        font-weight: 600;
    }

    .dc-hero-meta-sep {
        width: 3px;
        height: 3px;
        border-radius: 50%;
        background: rgba(148, 163, 184, 0.38);
    }

    [class*="st-key-dc-suggestions"] {
        max-width: 880px;
        margin: 1.55rem auto 0;
    }

    [class*="st-key-dc-suggestions"] [data-testid="stHorizontalBlock"] {
        gap: 0.7rem !important;
    }

    [class*="st-key-dc-suggestions"] [data-testid="stButton"] {
        width: 100%;
    }

    [class*="st-key-dc-suggestions"] [data-testid="stButton"] button {
        display: flex !important;
        align-items: flex-start !important;
        justify-content: flex-start !important;
        width: 100% !important;
        min-height: 82px !important;
        height: 100% !important;
        padding: 0.95rem 1rem !important;
        border: 1px solid var(--dc-border) !important;
        border-radius: var(--dc-radius-md) !important;
        background:
            linear-gradient(180deg, rgba(24, 30, 42, 0.96), rgba(15, 19, 27, 0.96)) !important;
        color: var(--dc-text) !important;
        box-shadow: var(--dc-shadow-sm) !important;
        text-align: left !important;
        white-space: normal !important;
    }

    [class*="st-key-dc-suggestions"] [data-testid="stButton"] button:hover {
        border-color: var(--dc-primary-border) !important;
        background:
            radial-gradient(220px 100px at 20% 0%, rgba(99, 102, 241, 0.16), transparent 80%),
            linear-gradient(180deg, rgba(27, 34, 47, 0.98), rgba(17, 22, 31, 0.98)) !important;
        transform: translateY(-2px);
        box-shadow: 0 22px 42px -26px rgba(99, 102, 241, 0.72) !important;
    }

    [class*="st-key-dc-suggestions"] [data-testid="stButton"] button > div {
        align-items: flex-start !important;
        width: 100%;
    }

    [class*="st-key-dc-suggestions"] [data-testid="stButton"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.83rem !important;
        line-height: 1.45 !important;
        font-weight: 500 !important;
        color: var(--dc-text) !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }

    [class*="st-key-dc-suggestions"] [data-testid="stButton"] button span {
        white-space: normal !important;
    }

    [class*="st-key-dc-suggestions"] [data-testid="stIconMaterial"] {
        color: #A5B4FC !important;
        margin-top: 0.05rem;
    }

    [data-testid="stChatMessage"] {
        position: relative;
        margin: 0 0 1rem !important;
        padding: 1.05rem 1.15rem !important;
        border: 1px solid var(--dc-border) !important;
        border-radius: var(--dc-radius-lg) !important;
        background: linear-gradient(160deg, rgba(19, 24, 34, 0.94), rgba(13, 17, 24, 0.96)) !important;
        box-shadow: 0 20px 46px -38px rgba(0, 0, 0, 0.95) !important;
        animation: dcRise 0.28s ease both;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        border-color: rgba(99, 102, 241, 0.32) !important;
        border-bottom-right-radius: 6px !important;
        background:
            radial-gradient(420px 160px at 100% 0%, rgba(99, 102, 241, 0.15), transparent 76%),
            linear-gradient(135deg, rgba(38, 38, 92, 0.42), rgba(22, 29, 41, 0.92)) !important;
        box-shadow: 0 18px 40px -32px rgba(99, 102, 241, 0.55) !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        border-bottom-left-radius: 6px !important;
    }

    [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessageAvatarAssistant"] {
        width: 34px !important;
        height: 34px !important;
        flex: 0 0 34px !important;
        display: grid !important;
        place-items: center !important;
        border-radius: 11px !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        box-shadow: 0 10px 24px -14px rgba(0, 0, 0, 0.85);
        overflow: hidden;
    }

    [data-testid="stChatMessageAvatarUser"] {
        background: linear-gradient(135deg, #6366F1 0%, #7C3AED 100%) !important;
        color: #FFFFFF !important;
    }

    [data-testid="stChatMessageAvatarAssistant"] {
        background: linear-gradient(135deg, #0EA5E9 0%, #10B981 100%) !important;
        color: #FFFFFF !important;
    }

    [data-testid="stChatMessageAvatarUser"] *,
    [data-testid="stChatMessageAvatarAssistant"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stChatMessageAvatarUser"] svg,
    [data-testid="stChatMessageAvatarAssistant"] svg {
        fill: #FFFFFF !important;
        width: 18px !important;
        height: 18px !important;
    }

    [data-testid="stChatMessageContent"] {
        color: var(--dc-text) !important;
        font-size: 0.94rem !important;
        line-height: 1.74 !important;
    }

    [data-testid="stChatMessageContent"] p {
        margin: 0 0 0.72rem;
        color: var(--dc-text) !important;
    }

    [data-testid="stChatMessageContent"] p:last-child {
        margin-bottom: 0;
    }

    [data-testid="stChatMessageContent"] h1,
    [data-testid="stChatMessageContent"] h2,
    [data-testid="stChatMessageContent"] h3,
    [data-testid="stChatMessageContent"] h4 {
        margin: 1.1rem 0 0.5rem;
        color: var(--dc-text) !important;
        line-height: 1.3;
    }

    [data-testid="stChatMessageContent"] ul,
    [data-testid="stChatMessageContent"] ol {
        margin: 0.3rem 0 0.8rem;
        padding-left: 1.25rem;
    }

    [data-testid="stChatMessageContent"] li {
        margin: 0.28rem 0;
        color: var(--dc-text) !important;
    }

    [data-testid="stChatMessageContent"] li::marker {
        color: #818CF8;
    }

    [data-testid="stChatMessageContent"] strong {
        color: #FFFFFF !important;
        font-weight: 600;
    }

    [data-testid="stChatMessageContent"] blockquote {
        margin: 0.6rem 0;
        padding: 0.55rem 0.85rem;
        border-left: 3px solid rgba(99, 102, 241, 0.7);
        border-radius: 0 var(--dc-radius-xs) var(--dc-radius-xs) 0;
        background: rgba(99, 102, 241, 0.07);
        color: var(--dc-text-muted) !important;
    }

    [data-testid="stChatMessageContent"] table {
        width: 100%;
        margin: 0.7rem 0;
        border-collapse: collapse;
        font-size: 0.84rem;
    }

    [data-testid="stChatMessageContent"] th,
    [data-testid="stChatMessageContent"] td {
        padding: 0.5rem 0.65rem;
        border: 1px solid var(--dc-border);
        text-align: left;
    }

    [data-testid="stChatMessageContent"] th {
        background: rgba(99, 102, 241, 0.08);
        color: var(--dc-text) !important;
        font-weight: 600;
    }

    [data-testid="stChatMessageContent"] td {
        color: var(--dc-text-muted) !important;
    }

    [data-testid="stExpander"] {
        margin-top: 0.55rem !important;
        border: 1px solid var(--dc-border) !important;
        border-radius: var(--dc-radius-sm) !important;
        background: rgba(255, 255, 255, 0.016) !important;
        overflow: hidden;
    }

    [data-testid="stExpander"] details {
        border: none !important;
        background: transparent !important;
    }

    [data-testid="stExpander"] summary {
        padding: 0.62rem 0.82rem !important;
        color: var(--dc-text-muted) !important;
        font-size: 0.79rem !important;
        font-weight: 500 !important;
        transition: background 0.15s ease, color 0.15s ease;
    }

    [data-testid="stExpander"] summary:hover {
        background: rgba(99, 102, 241, 0.07) !important;
        color: var(--dc-text) !important;
    }

    [data-testid="stExpander"] summary svg {
        color: var(--dc-text-subtle) !important;
    }

    [data-testid="stExpander"] [data-testid="stExpanderDetails"],
    [data-testid="stExpander"] .stExpanderDetails {
        padding: 0.8rem 0.9rem !important;
        border-top: 1px solid var(--dc-border) !important;
        background: rgba(10, 13, 20, 0.4) !important;
    }

    .dc-source {
        padding: 0.62rem 0.7rem;
        margin-bottom: 0.5rem;
        border: 1px solid rgba(48, 59, 79, 0.65);
        border-radius: var(--dc-radius-xs);
        background: rgba(255, 255, 255, 0.018);
    }

    .dc-source:last-child {
        margin-bottom: 0;
    }

    .dc-source-head {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        min-width: 0;
    }

    .dc-source-index {
        width: 18px;
        height: 18px;
        flex: 0 0 18px;
        display: grid;
        place-items: center;
        border-radius: 5px;
        background: rgba(99, 102, 241, 0.14);
        color: #C7D2FE;
        font-size: 0.61rem;
        font-weight: 600;
    }

    .dc-source-name {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-size: 0.77rem;
        font-weight: 500;
        color: var(--dc-text);
    }

    .dc-source-page {
        margin-left: auto;
        flex: 0 0 auto;
        padding: 0.12rem 0.42rem;
        border-radius: 999px;
        border: 1px solid var(--dc-border);
        color: var(--dc-text-subtle);
        font-size: 0.61rem;
        font-weight: 500;
    }

    .dc-source-snippet {
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        margin: 0.38rem 0 0 1.65rem !important;
        color: var(--dc-text-subtle) !important;
        font-size: 0.72rem !important;
        line-height: 1.55 !important;
    }

    [data-testid="stBottom"] {
        background:
            linear-gradient(180deg, rgba(14, 17, 23, 0) 0%, rgba(14, 17, 23, 0.82) 36%, rgba(14, 17, 23, 0.97) 72%, #0E1117 100%) !important;
        border-top: none !important;
    }

    [data-testid="stBottom"] > div {
        background: transparent !important;
    }

    [data-testid="stBottomBlockContainer"] {
        max-width: 940px !important;
        padding: 0.55rem 1.5rem 1.35rem !important;
        background: transparent !important;
    }

    [data-testid="stChatInput"] {
        padding: 0.5rem 0.55rem 0.5rem 0.9rem !important;
        border: 1px solid var(--dc-border-strong) !important;
        border-radius: 16px !important;
        background: linear-gradient(180deg, rgba(22, 28, 39, 0.96), rgba(16, 21, 30, 0.98)) !important;
        box-shadow: 0 22px 52px -30px rgba(0, 0, 0, 0.95), inset 0 1px 0 rgba(255, 255, 255, 0.03) !important;
        backdrop-filter: blur(16px);
        transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(99, 102, 241, 0.72) !important;
        background: linear-gradient(180deg, rgba(24, 30, 43, 0.98), rgba(18, 23, 33, 1)) !important;
        box-shadow:
            0 0 0 3px rgba(99, 102, 241, 0.15),
            0 24px 56px -28px rgba(0, 0, 0, 0.95),
            0 18px 40px -30px rgba(99, 102, 241, 0.5) !important;
    }

    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] > div > div {
        background: transparent !important;
    }

    [data-testid="stChatInputTextArea"] {
        color: var(--dc-text) !important;
        caret-color: #A5B4FC !important;
        font-family: var(--dc-font) !important;
        font-size: 0.93rem !important;
        line-height: 1.55 !important;
        background: transparent !important;
    }

    [data-testid="stChatInputTextArea"]::placeholder {
        color: var(--dc-text-subtle) !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInputTextArea"]:focus {
        outline: none !important;
        box-shadow: none !important;
    }

    [data-testid="stChatInputSubmitButton"] {
        width: 34px !important;
        height: 34px !important;
        min-height: 34px !important;
        border: 1px solid rgba(129, 140, 248, 0.5) !important;
        border-radius: 11px !important;
        background: linear-gradient(135deg, #6366F1, #4F46E5) !important;
        color: #FFFFFF !important;
        box-shadow: 0 12px 26px -14px rgba(79, 70, 229, 0.9) !important;
        transition: filter 0.16s ease, transform 0.16s ease, box-shadow 0.16s ease !important;
    }

    [data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
        filter: brightness(1.08);
        transform: translateY(-1px);
        box-shadow: 0 18px 34px -16px rgba(79, 70, 229, 1) !important;
    }

    [data-testid="stChatInputSubmitButton"]:disabled {
        border-color: rgba(148, 163, 184, 0.12) !important;
        background: rgba(148, 163, 184, 0.09) !important;
        color: var(--dc-text-subtle) !important;
        box-shadow: none !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInputSubmitButton"] svg {
        width: 18px !important;
        height: 18px !important;
    }

    [data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) {
        padding-top: 0.5rem !important;
        padding-bottom: 0.5rem !important;
    }

    [data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) .dc-hero {
        padding-top: 1.5rem !important;
        padding-bottom: 0.65rem !important;
    }

    [data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) [class*="st-key-dc-suggestions"] {
        margin-top: 1rem !important;
    }

    [data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) [class*="st-key-dc-suggestions"] [data-testid="stButton"] button {
        min-height: 72px !important;
    }

    @keyframes dcPulse {
        0%, 100% {
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.12);
            opacity: 1;
        }
        50% {
            box-shadow: 0 0 0 6px rgba(16, 185, 129, 0.03);
            opacity: 0.72;
        }
    }

    @keyframes dcRise {
        from {
            opacity: 0;
            transform: translateY(8px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @media (max-width: 900px) {
        [data-testid="stMainBlockContainer"] {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }

        [data-testid="stBottomBlockContainer"] {
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }

        .dc-hero {
            padding-top: 2.2rem;
        }

        .dc-hero h1 {
            font-size: 2rem;
        }

        [data-testid="stChatMessage"] {
            padding: 0.9rem !important;
        }

        [class*="st-key-dc-suggestions"] {
            margin-top: 1.1rem;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        *,
        *::before,
        *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
            scroll-behavior: auto !important;
        }
    }
</style>
"""


def inject_premium_css() -> None:
    st.markdown(PREMIUM_CSS, unsafe_allow_html=True)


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
