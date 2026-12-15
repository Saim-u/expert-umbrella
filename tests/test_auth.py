"""Tests for local account logic and guest-safe authentication."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.auth import (
    AuthError,
    account_count,
    authenticate,
    hash_password,
    register_user,
    verify_password,
)


def test_register_and_authenticate(tmp_path: Path) -> None:
    """A new account can sign in and never exposes its password hash."""
    users_file = tmp_path / "users.json"
    user = register_user("Saim@Example.com", "correct horse battery", "Saim Saeed", users_file)

    assert user["identifier"] == "saim@example.com"
    assert user["name"] == "Saim Saeed"
    assert "password" not in user
    assert "password_hash" not in user

    signed_in = authenticate("saim@example.com", "correct horse battery", users_file)
    assert signed_in == user
    assert account_count(users_file) == 1
    raw = users_file.read_text(encoding="utf-8")
    assert "correct horse battery" not in raw
    assert "$" in raw


def test_wrong_password_and_unknown_user_fail(tmp_path: Path) -> None:
    """Wrong credentials return None and do not reveal which field is wrong."""
    users_file = tmp_path / "users.json"
    register_user("saim", "password123", path=users_file)

    assert authenticate("saim", "wrong-password", users_file) is None
    assert authenticate("nobody", "password123", users_file) is None
    assert authenticate("", "password123", users_file) is None
    assert authenticate("saim", "", users_file) is None


def test_duplicate_account_is_rejected(tmp_path: Path) -> None:
    """The same identifier cannot be registered twice."""
    users_file = tmp_path / "users.json"
    register_user("saim", "password123", path=users_file)
    with pytest.raises(AuthError):
        register_user("SAIM", "anotherpass", path=users_file)


def test_weak_inputs_are_rejected(tmp_path: Path) -> None:
    """Short passwords and invalid identifiers raise AuthError."""
    users_file = tmp_path / "users.json"
    with pytest.raises(AuthError):
        register_user("saim", "short", path=users_file)
    with pytest.raises(AuthError):
        register_user("a b", "password123", path=users_file)
    with pytest.raises(AuthError):
        register_user("saim", "password123", "x" * 61, users_file)


def test_password_hash_roundtrip() -> None:
    """Hashes verify the right password and reject any other value."""
    encoded = hash_password("my secret pass")
    assert encoded.startswith("pbkdf2_sha256$")
    assert verify_password("my secret pass", encoded) is True
    assert verify_password("my secret pass!", encoded) is False
    assert verify_password("my secret pass", "not-a-hash") is False


def test_owner_account_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Secrets-based owner login works without a users file."""
    monkeypatch.setenv("APP_USERNAME", "owner")
    monkeypatch.setenv("APP_PASSWORD", "owner-secret")
    monkeypatch.setenv("APP_DISPLAY_NAME", "Site Owner")
    monkeypatch.setenv("AUTH_USERS_FILE", str(tmp_path / "users.json"))

    user = authenticate("Owner", "owner-secret")
    assert user == {"id": "owner", "identifier": "owner", "name": "Site Owner"}
    assert authenticate("owner", "wrong") is None


def test_guest_does_not_need_users_file(tmp_path: Path) -> None:
    """A missing users file is not an error; login just fails."""
    users_file = tmp_path / "missing.json"
    assert authenticate("anyone", "password123", users_file) is None
    assert account_count(users_file) == 0
