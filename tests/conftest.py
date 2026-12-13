"""Keep the test run away from the real vector store and uploads folder."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These variables must be set before backend.config is imported, so every
# ChromaDB client created during the test session uses a throwaway directory.
TEST_ROOT: Path = Path(tempfile.mkdtemp(prefix="docuchat-tests-"))
os.environ["CHROMA_PERSIST_DIR"] = str(TEST_ROOT / "vectorstore")
os.environ["UPLOAD_DIR"] = str(TEST_ROOT / "uploads")

print(f"[tests] Using temporary data directory: {TEST_ROOT}")


def pytest_sessionfinish(session, exitstatus) -> None:
    """Remove the temporary directory when the session ends."""
    shutil.rmtree(TEST_ROOT, ignore_errors=True)
