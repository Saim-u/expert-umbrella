"""Seed the vector store with the sample documents in ``data/samples``."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.ingest import SUPPORTED_EXTENSIONS
from backend.vectorstore import get_vectorstore, ingest_and_store


def setup_vectorstore() -> int:
    """Reset the store, ingest every sample file, and return the chunk count."""
    samples_dir = PROJECT_ROOT / "data" / "samples"
    samples = sorted(
        path
        for path in samples_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not samples:
        print(f"Error: no supported files found in {samples_dir}")
        return 1

    vectorstore = get_vectorstore()
    vectorstore.reset()
    print(f"Vector store reset: {vectorstore.stats()['persist_dir']}")

    total = 0
    for sample in samples:
        result = ingest_and_store(sample)
        total += result["chunks_added"]
        print(f"  {sample.name}: {result['chunks_added']} chunks")

    print(f"Done: {total} chunks from {len(samples)} files.")
    print("Upload path:", settings.upload_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(setup_vectorstore())
