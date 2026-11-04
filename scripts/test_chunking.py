"""Manual smoke test for the Phase 2 document ingestion pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ingest import SUPPORTED_EXTENSIONS, ingest_file

SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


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


def _preview(text: str, limit: int = 200) -> str:
    """Return a single-line preview of at most ``limit`` characters."""
    flattened = " ".join(text.split())
    if len(flattened) > limit:
        return flattened[:limit] + "..."
    return flattened


def main() -> int:
    """Run the Phase 2 ingestion smoke test and return an exit code."""
    _configure_stdout()
    print("DocuChat - Phase 2 chunking smoke test\n")

    sample = _find_sample()
    if sample is None:
        print("⚠️ Drop a sample PDF/DOCX/TXT into data/samples/ first")
        return 1

    try:
        result = ingest_file(sample)
    except Exception as exc:
        print(f"[FAIL] Ingestion failed for '{sample.name}': {exc}")
        return 1

    print(f"Filename   : {result.filename}")
    print(f"Pages      : {result.num_pages}")
    print(f"Chunks     : {result.num_chunks}")

    if result.warnings:
        print("\nWarnings:")
        for warning in result.warnings:
            print(f"  - {warning}")
    else:
        print("\nWarnings   : none")

    print("\nSample chunks:")
    for chunk in result.chunks[:3]:
        print(f"  chunk_id   : {chunk.chunk_id}")
        print(f"  page       : {chunk.page}")
        print(f"  offsets    : {chunk.char_start}-{chunk.char_end}")
        print(f"  text       : {_preview(chunk.text)}")
        print()

    problems: list[str] = []
    if not result.chunks:
        problems.append("No chunks were produced.")
    if any(not chunk.text.strip() for chunk in result.chunks):
        problems.append("At least one chunk is empty.")
    if len({chunk.chunk_id for chunk in result.chunks}) != len(result.chunks):
        problems.append("Duplicate chunk_id values detected.")
    if [chunk.chunk_index for chunk in result.chunks] != list(range(len(result.chunks))):
        problems.append("chunk_index values are not sequential.")

    if problems:
        print("[FAIL] Sanity checks failed:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("[OK] Chunking sanity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
