"""Keyless answer builder: quotes the best matching passages, with citations.

This module gives DocuChat a working answer when no LLM is configured
(no Groq key and no Ollama). It does not generate new text. It picks the
sentences that match the question best and cites the file and page, so the
answer stays grounded in the uploaded documents.
"""

from __future__ import annotations

import re
from typing import Any

OFFLINE_NOTE = (
    "Offline mode: no LLM key is set, so these are the closest passages "
    "from your documents."
)

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again all also am an and any are as at be because been
    before being below between both but by can could did do does doing down
    during each few for from further had has have having he her here hers him
    his how i if in into is it its itself just me more most my no nor not now
    of off on once only or other our out over own same she should so some such
    than that the their them then there these they this those through to too
    under until up very was we were what when where which while who whom why
    will with would you your please tell give show document documents file
    """.split()
)

MAX_SENTENCE_CHARS = 300


def _keywords(question: str) -> list[str]:
    """Return the meaningful words of the question."""
    words = re.findall(r"[a-z0-9]+", question.lower())
    return [w for w in words if len(w) > 2 and w not in STOPWORDS]


def _sentences(text: str) -> list[str]:
    """Split a chunk into sentences."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _score(sentence: str, keywords: list[str]) -> int:
    """Count how many question keywords the sentence contains."""
    low = sentence.lower()
    return sum(1 for word in keywords if word in low)


def _shorten(sentence: str) -> str:
    """Cut a long sentence at a word boundary."""
    if len(sentence) <= MAX_SENTENCE_CHARS:
        return sentence
    cut = sentence[:MAX_SENTENCE_CHARS].rsplit(" ", 1)[0]
    return cut + "…"


def build_offline_answer(
    question: str, hits: list[dict[str, Any]], max_sources: int = 3
) -> str:
    """Build a quoted, cited answer from the retrieved chunks."""
    keywords = _keywords(question)
    lines: list[str] = []

    for hit in hits[:max_sources]:
        text = str(hit.get("text") or "").strip()
        candidates = _sentences(text)
        if not candidates:
            continue
        best = max(candidates, key=lambda s: (_score(s, keywords), -len(s)))
        if _score(best, keywords) == 0:
            best = candidates[0]
        lines.append(
            f'{len(lines) + 1}. "{_shorten(best)}" — '
            f'{hit.get("filename", "unknown file")}, p.{hit.get("page", "?")}'
        )

    if not lines:
        return "I don't know based on the provided documents."

    return OFFLINE_NOTE + "\n\n" + "\n\n".join(lines)


def stream_offline_answer(text: str, words_per_chunk: int = 4) -> list[str]:
    """Split an answer into small pieces so the UI can show it as it arrives."""
    words = text.split(" ")
    chunks: list[str] = []
    for start in range(0, len(words), words_per_chunk):
        piece = " ".join(words[start : start + words_per_chunk])
        if start + words_per_chunk < len(words):
            piece += " "
        chunks.append(piece)
    return chunks
