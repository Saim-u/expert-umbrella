"""End-to-end smoke test for Phase 3 embeddings and ChromaDB storage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.embedder import get_embedder
from backend.ingest import SUPPORTED_EXTENSIONS
from backend.vectorstore import get_vectorstore, ingest_and_store

SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
SAMPLE_QUERIES = [
    "What is this document about?",
    "Summarize the main topic.",
    "What are the key details?",
]


def _configure_stdout() -> None:
    """Use UTF-8 output so the warning emoji works on every platform."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _find_sample() -> Path | None:
    """Return the first supported file in data/samples, if any."""
    if not SAMPLES_DIR.is_dir():
        return None
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return path
    return None


def _preview(text: str, limit: int = 150) -> str:
    """Return a single-line preview of at most ``limit`` characters."""
    flattened = " ".join(text.split())
    if len(flattened) > limit:
        return flattened[:limit] + "..."
    return flattened


def _print_stats(label: str, stats: dict[str, Any]) -> None:
    """Print one vector-store stats line."""
    print(
        f"{label}: collection={stats['collection']} "
        f"chunks={stats['total_chunks']} dir={stats['persist_dir']}"
    )


def _reset_store(force: bool) -> bool:
    """Ask for confirmation (unless forced) and reset the vector store."""
    if not force:
        try:
            answer = input("Type yes to reset the vector store before testing: ").strip().lower()
        except EOFError:
            answer = ""
        if answer != "yes":
            print("Aborted without resetting. Re-run with --force to skip this prompt.")
            return False

    get_vectorstore().reset()
    return True


def _run_queries(top_k: int = 3) -> None:
    """Run sample similarity queries and print their citations."""
    embedder = get_embedder()
    store = get_vectorstore()

    for query in SAMPLE_QUERIES:
        print(f"\nQuery: {query}")
        hits = store.query(embedder.embed_query(query), top_k=top_k)
        if not hits:
            print("  (no results)")
            continue
        for rank, hit in enumerate(hits, start=1):
            print(
                f"  {rank}. {hit['filename']} | page {hit['page']} | "
                f"distance {hit['distance']:.4f}"
            )
            print(f"     {_preview(hit['text'])}")


def main() -> int:
    """Run the Phase 3 vector-store smoke test and return an exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="reset the vector store without asking for confirmation",
    )
    args = parser.parse_args()

    _configure_stdout()
    print("DocuChat - Phase 3 vector store smoke test\n")

    try:
        embedder = get_embedder()
        store = get_vectorstore()
    except Exception as exc:
        print(f"[FAIL] Could not initialize embedder or vector store: {exc}")
        return 1

    print(f"Embedding model : {embedder.model_name}")
    print(f"Dimension       : {embedder.dimension}")

    sample = _find_sample()
    if sample is None:
        print("⚠️ Drop a sample PDF/DOCX/TXT into data/samples/")
        return 1

    _print_stats("Stats before", store.stats())

    if not _reset_store(args.force):
        return 1
    _print_stats("Stats after reset", store.stats())

    try:
        result = ingest_and_store(sample)
    except Exception as exc:
        print(f"[FAIL] Ingestion into the vector store failed: {exc}")
        return 1

    print(f"\nIngested        : {result['filename']}")
    print(f"Chunks added    : {result['chunks_added']}")
    if result["warnings"]:
        for warning in result["warnings"]:
            print(f"Warning         : {warning}")
    if result["chunks_added"] == 0:
        print("[FAIL] No chunks were added; cannot test the vector store.")
        return 1

    _print_stats("Stats after ingest", store.stats())

    _run_queries()

    before = int(store.stats()["total_chunks"])
    second = ingest_and_store(sample)
    after = int(store.stats()["total_chunks"])
    print(
        f"\nIdempotency     : before={before} after={after} "
        f"chunks_upserted={second['chunks_added']}"
    )
    if after != before:
        print("\033[91m" + "=" * 72)
        print("!! IDEMPOTENCY FAILURE: total chunk count grew after re-ingestion")
        print(f"!! before={before}, after={after}. Confirm collection.upsert() is used.")
        print("=" * 72 + "\033[0m")
        return 1
    print("[OK] Idempotency verified: chunk count did not grow.")

    deleted = store.delete_by_filename(sample.name)
    print(f"\nDeleted         : {deleted} chunks for '{sample.name}'")
    _print_stats("Stats after delete", store.stats())

    filenames = store.list_filenames()
    print(f"Filenames       : {filenames}")
    if deleted <= 0:
        print("[FAIL] delete_by_filename() did not delete any chunks.")
        return 1
    if sample.name in filenames:
        print("[FAIL] Deleted filename is still listed in the vector store.")
        return 1

    print("\n[OK] Phase 3 smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
