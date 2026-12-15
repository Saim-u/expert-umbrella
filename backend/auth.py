"""Local account logic for DocuChat.

DocuChat works as a guest with no account. Accounts are optional. They live in
a small JSON file with salted PBKDF2 password hashes. An owner account can
come from environment variables or Streamlit Secrets: APP_USERNAME,
APP_PASSWORD and APP_DISPLAY_NAME. Passwords and hashes are never logged or
returned to the UI.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_USERS_PATH: Path = PROJECT_ROOT / "data" / "users.json"
PBKDF2_ITERATIONS: int = 200_000

_LOCK = threading.Lock()
_IDENTIFIER_RE = re.compile(r"^[a-z0-9][a-z0-9._@+-]{2,63}$")


class AuthError(ValueError):
    """A user-facing account error with a safe message."""


def users_path(path: str | Path | None = None) -> Path:
    """Return the account file path from the argument, env, or default."""
    if path is not None:
        return Path(path).expanduser().resolve()
    raw = (os.environ.get("AUTH_USERS_FILE") or "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    return DEFAULT_USERS_PATH


def hash_password(password: str, *, iterations: int = PBKDF2_ITERATIONS) -> str:
    """Return a salted PBKDF2 hash string for one password."""
    if not isinstance(password, str) or not password:
        raise AuthError("Password is required.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    """Check a password against a stored hash in constant time."""
    if not isinstance(password, str) or not password or not isinstance(encoded, str):
        return False
    try:
        scheme, iter_text, salt_hex, digest_hex = encoded.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_text)
        if iterations < 1:
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, AttributeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def normalize_identifier(value: str) -> str:
    """Return a clean username or email, or raise AuthError."""
    identifier = (value or "").strip().lower()
    if not _IDENTIFIER_RE.match(identifier):
        raise AuthError(
            "Use 3 to 64 letters, numbers, or . _ - @ + characters for the username or email."
        )
    return identifier


def _check_password(password: str) -> str:
    """Reject empty or weak passwords with a clear message."""
    if not isinstance(password, str) or len(password) < 8:
        raise AuthError("Password must be at least 8 characters.")
    if len(password) > 128:
        raise AuthError("Password must be 128 characters or less.")
    return password


def _clean_name(display_name: str, identifier: str) -> str:
    """Return a short display name, using the identifier when empty."""
    name = " ".join((display_name or "").split()).strip()
    if not name:
        name = identifier.split("@")[0]
    if len(name) > 60:
        raise AuthError("Name must be 60 characters or less.")
    return name


def _load(path: Path) -> dict[str, dict[str, Any]]:
    """Read the users mapping from disk. A missing or bad file means empty."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    users = data.get("users") if isinstance(data, dict) else None
    return users if isinstance(users, dict) else {}


def _save(path: Path, users: dict[str, dict[str, Any]]) -> None:
    """Write the users mapping with an atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps({"users": users}, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(tmp, path)


def _public(record: dict[str, Any]) -> dict[str, str]:
    """Return only the safe fields of one account."""
    return {
        "id": str(record.get("id", "")),
        "identifier": str(record.get("identifier", "")),
        "name": str(record.get("name", "")),
    }


def register_user(
    identifier: str,
    password: str,
    display_name: str = "",
    path: str | Path | None = None,
) -> dict[str, str]:
    """Create one account and return its public fields."""
    ident = normalize_identifier(identifier)
    password = _check_password(password)
    name = _clean_name(display_name, ident)
    target = users_path(path)
    with _LOCK:
        users = _load(target)
        if ident in users:
            raise AuthError("That username or email is already registered.")
        record: dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "identifier": ident,
            "name": name,
            "password_hash": hash_password(password),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        users[ident] = record
        _save(target, users)
    return _public(record)


def _owner_login(identifier: str, password: str) -> dict[str, str] | None:
    """Check the optional owner account from env or Streamlit Secrets."""
    owner_user = (os.environ.get("APP_USERNAME") or "").strip().lower()
    owner_pass = os.environ.get("APP_PASSWORD") or ""
    if not owner_user or not owner_pass or not identifier or not password:
        return None
    user_ok = hmac.compare_digest(
        identifier.encode("utf-8"), owner_user.encode("utf-8")
    )
    pass_ok = hmac.compare_digest(
        password.encode("utf-8"), owner_pass.encode("utf-8")
    )
    if not (user_ok and pass_ok):
        return None
    display = (os.environ.get("APP_DISPLAY_NAME") or "").strip() or "Owner"
    return {"id": "owner", "identifier": owner_user, "name": display[:60]}


def authenticate(
    identifier: str, password: str, path: str | Path | None = None
) -> dict[str, str] | None:
    """Return the public user when the username and password match."""
    ident = (identifier or "").strip().lower()
    if not ident or not password:
        return None
    owner = _owner_login(ident, password)
    if owner is not None:
        return owner
    target = users_path(path)
    with _LOCK:
        users = _load(target)
        record = users.get(ident)
    if not isinstance(record, dict):
        return None
    if not verify_password(password, str(record.get("password_hash") or "")):
        return None
    return _public(record)


def account_count(path: str | Path | None = None) -> int:
    """Return the number of saved local accounts."""
    with _LOCK:
        return len(_load(users_path(path)))
