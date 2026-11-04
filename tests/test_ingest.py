"""Unit tests for the Phase 2 document ingestion pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import backend.ingest as ingest
from backend.ingest import chunk_pages, ingest_file, load_document, load_txt


def _char_ngrams(text: str, size: int = 10) -> set[str]:
    """Return the set of character n-grams in ``text``."""
    return {text[index : index + size] for index in range(len(text) - size + 1)}


def test_load_txt(tmp_path: Path) -> None:
    """A TXT file loads as one page with its content intact."""
    path = tmp_path / "sample.txt"
    path.write_text("Hello DocuChat!\nSecond line.", encoding="utf-8")

    pages = load_txt(path)

    assert len(pages) == 1
    page_number, text = pages[0]
    assert page_number == 1
    assert "Hello DocuChat!" in text
    assert "Second line." in text


def test_load_txt_encoding_fallback(tmp_path: Path) -> None:
    """Invalid UTF-8 falls back to Latin-1 instead of crashing."""
    path = tmp_path / "latin1.txt"
    path.write_bytes("Café déjà vu".encode("latin-1"))

    pages = load_txt(path)

    assert len(pages) == 1
    assert "Café déjà vu" in pages[0][1]


def test_chunk_pages_basic() -> None:
    """Chunking preserves filename, page, offsets, and sequential indexes."""
    pages = [
        (1, "Alpha beta gamma. " * 60),
        (2, "Delta epsilon zeta. " * 60),
    ]

    chunks = chunk_pages(pages, "fake.txt")

    assert chunks
    assert all(chunk.filename == "fake.txt" for chunk in chunks)
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))

    page_texts = dict(pages)
    for chunk in chunks:
        page_text = page_texts[chunk.page]
        assert page_text[chunk.char_start : chunk.char_end] == chunk.text


def test_chunk_overlap() -> None:
    """Adjacent chunks from a long page share overlapping text."""
    pages = [(1, " ".join(f"token{index}" for index in range(500)))]

    chunks = chunk_pages(pages, "overlap.txt")

    assert len(chunks) >= 2
    assert any(
        _char_ngrams(left.text) & _char_ngrams(right.text)
        for left, right in zip(chunks, chunks[1:])
    )


def test_repeated_text_offsets() -> None:
    """Repeated text still produces correct, monotonically increasing offsets."""
    page_text = "DocuChat Phase 2 smoke test. " * 80
    chunks = chunk_pages([(1, page_text)], "repeat.txt")

    assert len(chunks) >= 2
    for chunk in chunks:
        assert page_text[chunk.char_start : chunk.char_end] == chunk.text
    assert all(
        right.char_start > left.char_start
        for left, right in zip(chunks, chunks[1:])
    )


def test_unsupported_extension(tmp_path: Path) -> None:
    """Unsupported extensions raise ValueError."""
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(path)


def test_empty_page_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Short PDF pages are skipped and reported as warnings."""

    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakeReader:
        def __init__(self, _path: str) -> None:
            self.is_encrypted = False
            self.pages = [
                FakePage("tiny"),
                FakePage("This page has plenty of extractable text for chunking."),
            ]

    monkeypatch.setattr(ingest, "PdfReader", FakeReader)
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF-1.4 fake")

    result = ingest_file(path)

    assert result.num_pages == 2
    assert result.num_chunks > 0
    assert all(chunk.page == 2 for chunk in result.chunks)
    assert any("Page 1 had no extractable text" in warning for warning in result.warnings)


def test_unique_chunk_ids() -> None:
    """Every generated chunk has a unique UUID."""
    chunks = chunk_pages([(1, "Unique identifiers. " * 100)], "ids.txt")

    assert len(chunks) >= 2
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
