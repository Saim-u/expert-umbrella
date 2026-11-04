"""Document ingestion and chunking pipeline for PDF, DOCX, and TXT files."""

from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from backend.config import settings
from backend.schemas import Chunk, IngestionResult

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})
MIN_EXTRACTABLE_CHARS = 20
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
PageText = tuple[int, str]


class IngestionError(Exception):
    """Raised when a document cannot be read or parsed."""


def _require_file(path: Path) -> None:
    """Raise IngestionError when the path is missing or is not a file."""
    if not path.is_file():
        raise IngestionError(f"File not found or not a regular file: {path}")


def _warn(warnings: list[str] | None, message: str) -> None:
    """Log a warning and append it to the optional collector."""
    logger.warning(message)
    if warnings is not None:
        warnings.append(message)


def _normalize_text(text: str) -> str:
    """Normalize line endings and strip null bytes and outer whitespace."""
    normalized = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.lstrip("\ufeff")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def _load_pdf_with_page_count(
    path: Path,
    warnings: list[str] | None = None,
) -> tuple[list[PageText], int]:
    """Extract text from a PDF and return the kept pages plus total page count."""
    _require_file(path)
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise IngestionError(f"Could not read PDF '{path.name}': {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        raise IngestionError(f"PDF '{path.name}' is encrypted and cannot be processed.")

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise IngestionError(f"Could not access pages in PDF '{path.name}': {exc}") from exc

    pages: list[PageText] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            _warn(warnings, f"Page {page_number} could not be extracted: {exc}")
            continue

        text = _normalize_text(raw_text)
        if len(text) < MIN_EXTRACTABLE_CHARS:
            _warn(warnings, f"Page {page_number} had no extractable text")
            continue
        pages.append((page_number, text))
    return pages, total_pages


def load_pdf(path: Path, warnings: list[str] | None = None) -> list[PageText]:
    """Load a PDF and return 1-indexed pages with extractable text.

    Pages shorter than 20 characters (for example scanned or blank pages) are
    skipped and reported through ``warnings`` when a collector is supplied.
    """
    pages, _ = _load_pdf_with_page_count(Path(path), warnings)
    return pages


def _load_docx_with_page_count(
    path: Path,
    warnings: list[str] | None = None,
) -> tuple[list[PageText], int]:
    """Extract DOCX paragraphs as a single page, preserving paragraph breaks."""
    _require_file(path)
    try:
        document = DocxDocument(str(path))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    except Exception as exc:
        raise IngestionError(f"Could not read DOCX '{path.name}': {exc}") from exc

    text = _normalize_text("\n\n".join(paragraphs))
    return [(1, text)], 1


def load_docx(path: Path, warnings: list[str] | None = None) -> list[PageText]:
    """Load a DOCX file and return its text as page 1.

    DOCX files do not expose real page boundaries, so the whole document is
    treated as a single page with paragraphs separated by blank lines.
    """
    pages, _ = _load_docx_with_page_count(Path(path), warnings)
    return pages


def _load_txt_with_page_count(
    path: Path,
    warnings: list[str] | None = None,
) -> tuple[list[PageText], int]:
    """Read a text file as UTF-8 with a Latin-1 fallback."""
    _require_file(path)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise IngestionError(f"Could not read TXT '{path.name}': {exc}") from exc

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")
        _warn(warnings, f"File '{path.name}' was not valid UTF-8; decoded as Latin-1.")

    return [(1, _normalize_text(text))], 1


def load_txt(path: Path, warnings: list[str] | None = None) -> list[PageText]:
    """Load a TXT file as page 1 using UTF-8, falling back to Latin-1."""
    pages, _ = _load_txt_with_page_count(Path(path), warnings)
    return pages


def _load_document_with_page_count(
    path: Path,
    warnings: list[str] | None = None,
) -> tuple[list[PageText], int]:
    """Dispatch to the correct loader and return pages plus total page count."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf_with_page_count(path, warnings)
    if suffix == ".docx":
        return _load_docx_with_page_count(path, warnings)
    if suffix == ".txt":
        return _load_txt_with_page_count(path, warnings)
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise ValueError(f"Unsupported file type '{suffix or '<none>'}'. Supported types: {supported}")


def load_document(path: Path, warnings: list[str] | None = None) -> list[PageText]:
    """Load a supported document and return 1-indexed pages of text.

    Raises ValueError for unsupported extensions and IngestionError for
    unreadable or corrupt documents.
    """
    pages, _ = _load_document_with_page_count(Path(path), warnings)
    return pages


def chunk_pages(pages: list[PageText], filename: str) -> list[Chunk]:
    """Split page text into overlapping chunks with source metadata.

    Chunk offsets are relative to each page's normalized text and chunk indexes
    run sequentially across the entire document.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
        add_start_index=True,
    )

    chunks: list[Chunk] = []
    for page_number, page_text in pages:
        documents = splitter.create_documents(
            [page_text],
            metadatas=[{"page": page_number}],
        )
        for document in documents:
            raw_text = document.page_content
            chunk_text = raw_text.strip()
            if not chunk_text:
                continue

            leading_whitespace = len(raw_text) - len(raw_text.lstrip())
            raw_start = document.metadata.get("start_index", -1)
            if isinstance(raw_start, int) and raw_start >= 0:
                char_start = raw_start + leading_whitespace
            else:
                char_start = page_text.find(chunk_text)
                if char_start == -1:
                    char_start = 0

            char_end = min(len(page_text), char_start + len(chunk_text))
            chunks.append(
                Chunk(
                    chunk_id=str(uuid4()),
                    text=chunk_text,
                    filename=filename,
                    page=page_number,
                    char_start=char_start,
                    char_end=char_end,
                    chunk_index=len(chunks),
                )
            )

    return chunks


def ingest_file(path: Path) -> IngestionResult:
    """Load, chunk, and describe a single document.

    The returned result contains the chunks and any non-fatal warnings produced
    while reading the file. Unsupported formats raise ValueError; unreadable
    documents raise IngestionError.
    """
    file_path = Path(path)
    warnings: list[str] = []
    pages, num_pages = _load_document_with_page_count(file_path, warnings)
    chunks = chunk_pages(pages, file_path.name)

    if not chunks and not warnings:
        warnings.append("No extractable text was found in the document.")

    return IngestionResult(
        filename=file_path.name,
        num_pages=num_pages,
        num_chunks=len(chunks),
        chunks=chunks,
        warnings=warnings,
    )


def ingest_directory(dir_path: Path) -> list[IngestionResult]:
    """Ingest every supported file in a directory, skipping files that fail."""
    directory = Path(dir_path)
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")

    results: list[IngestionResult] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            results.append(ingest_file(path))
        except Exception as exc:
            logger.warning("Skipping '%s': %s", path.name, exc)

    return results
