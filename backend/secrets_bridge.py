"""Bridge flat Streamlit secrets into environment variables.

pydantic-settings reads ``os.environ`` and ``.env``, not ``st.secrets``.
``frontend/app.py`` copies Streamlit secrets into the environment with this
module before it imports ``backend.config``. Values are never logged.
"""

from __future__ import annotations

import os
from typing import Any, MutableMapping


def bridge_secrets(
    secrets_obj: Any, environ: MutableMapping[str, str] | None = None
) -> list[str]:
    """Copy flat secret values into ``environ`` without overwriting existing keys.

    Only top-level ``str``, ``int``, ``float`` and ``bool`` values are copied.
    Nested tables and lists are ignored. Returns the names of the keys that
    were written (never the values).
    """
    env = os.environ if environ is None else environ
    written: list[str] = []
    if secrets_obj is None:
        return written
    try:
        items = list(secrets_obj.items())
    except Exception:
        return written

    for key, value in items:
        if not isinstance(key, str) or not key.strip():
            continue
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, (str, int, float)):
            text = str(value)
        else:
            continue
        name = key.strip()
        if name not in env:
            env[name] = text
            written.append(name)
    return written


def mask_secret(value: str | None) -> str:
    """Return a short masked form of a secret for display."""
    text = (value or "").strip()
    if not text:
        return "(not set)"
    if len(text) <= 8:
        return "****"
    return f"{text[:4]}…{text[-4:]}"
