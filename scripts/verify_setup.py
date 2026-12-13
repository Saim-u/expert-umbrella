"""Verify that the Phase 1 DocuChat scaffold and configuration are ready."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_DIRS: tuple[str, ...] = (
    "backend",
    "frontend",
    "scripts",
    "tests",
    "evaluation",
    "data/uploads",
    "data/samples",
    "vectorstore",
)


def check_folders() -> list[str]:
    """Ensure required directories exist, creating any that are missing."""
    failures: list[str] = []
    for relative in REQUIRED_DIRS:
        path = PROJECT_ROOT / relative
        if path.is_dir():
            print(f"  [ok]      {relative}/")
            continue
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            failures.append(relative)
            print(f"  [failed]  {relative}/ -> {exc}")
        else:
            print(f"  [created] {relative}/")
    return failures


def check_env() -> None:
    """Warn without failing when the local `.env` file is missing."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        print("  [ok]      .env found")
    else:
        print("  [warning] .env not found - copy .env.example to .env and set GROQ_API_KEY")


def main() -> int:
    """Run all Phase 1 checks and return a process exit code."""
    print("DocuChat - Phase 1 setup verification\n")

    try:
        from backend.config import settings
    except Exception as exc:
        print(f"[FAIL] Could not import backend.config.settings: {exc}")
        print("       Run 'pip install -r requirements.txt' from the project root.")
        return 1

    groq_status = "***" if settings.groq_key_configured else "NOT SET"
    print("Configuration:")
    print(f"  LLM provider      : {settings.llm_provider} (offline needs no key)")
    print(f"  LLM model         : {settings.llm_model or '(provider default)'}")
    print(f"  Ollama model      : {settings.ollama_model}")
    print(f"  Embedding model   : {settings.embedding_model}")
    print(f"  Reranker model    : {settings.reranker_model}")
    print(f"  Chunk size/overlap: {settings.chunk_size}/{settings.chunk_overlap}")
    print(f"  Retrieve/rerank   : {settings.top_k_retrieve}/{settings.top_k_rerank}")
    print(f"  Chroma directory  : {settings.chroma_path}")
    print(f"  Upload directory  : {settings.upload_path}")
    print(f"  GROQ_API_KEY      : {groq_status}")

    print("\nFolders:")
    folder_failures = check_folders()

    print("\nEnvironment:")
    check_env()

    if folder_failures:
        print("\n[FAIL] Could not create the required folders:")
        for folder in folder_failures:
            print(f"  - {folder}")
        return 1

    if settings.llm_provider == "offline":
        print(
            "\n[INFO] Offline mode: answers quote your documents with citations. "
            "Add a key in the app Settings for written answers."
        )

    print("\n[OK] Phase 1 setup looks good.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
