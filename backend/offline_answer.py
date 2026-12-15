"""Keyless answer builder for DocuChat.

No model key and no local model means DocuChat cannot write new text. It can
still answer: this module ranks the sentences of the retrieved chunks against
the question, drops duplicates, and returns a short answer with a source and
page for each point. This is the offline answer engine.
"""

from __future__ import annotations

import re
from typing import Any

MAX_SENTENCE_CHARS = 300
MAX_POINTS = 4
MIN_SENTENCE_CHARS = 20

OFFLINE_FOOTNOTE = (
    "*Offline answer, built from your documents. Add a model key in Settings "
    "for a written answer.*"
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
    files explain describe list detail details mention mentions mentioned
    """.split()
)

# Question intent -> heading. The first match wins.
INTENTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("experience", "work", "job", "employ", "career", "company", "role",
         "position", "intern"),
        "Experience found in your documents",
    ),
    (
        ("education", "degree", "university", "college", "school", "study",
         "studied", "qualification", "certificate", "academic"),
        "Education and qualifications in your documents",
    ),
    (
        ("skill", "technology", "tool", "language", "framework", "expert",
         "proficient", "stack"),
        "Skills and tools in your documents",
    ),
    (
        ("summary", "summarize", "summarise", "overview", "about", "introduce",
         "introduction", "profile"),
        "Summary from your documents",
    ),
    (
        ("date", "deadline", "year", "month", "timeline", "milestone",
         "start", "end", "duration"),
        "Dates and timeline in your documents",
    ),
    (
        ("number", "metric", "revenue", "cost", "price", "amount", "total",
         "percent", "salary", "budget", "growth", "figure"),
        "Numbers and figures in your documents",
    ),
    (
        ("email", "phone", "contact", "address", "linkedin", "github",
         "website", "reach"),
        "Contact details in your documents",
    ),
    (
        ("clause", "term", "compare", "comparison", "difference", "versus"),
        "Terms and clauses in your documents",
    ),
    (
        ("action", "task", "todo", "responsible", "responsibility", "next step"),
        "Action items and responsibilities in your documents",
    ),
)

_SUFFIXES: tuple[str, ...] = (
    "ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ed", "es", "s"
)

_MONTHS = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|"
    r"november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b",
    re.IGNORECASE,
)
_DATE_WORDS = ("date", "deadline", "when", "year", "timeline", "milestone", "duration")
_NUMBER_WORDS = (
    "number", "metric", "how many", "how much", "total", "cost", "price",
    "amount", "revenue", "salary", "budget", "percent", "growth", "figure",
)
_CONTACT_WORDS = ("email", "phone", "contact", "address", "reach")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"\+?\d[\d\s\-()]{7,}\d")


def _stem(word: str) -> str:
    """Cut a common suffix so 'experienced' matches 'experience'."""
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _tokens(text: str) -> list[str]:
    """Return the lower-case words of a text."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _stems(text: str) -> set[str]:
    """Return the stemmed word set of a text."""
    return {_stem(word) for word in _tokens(text)}


def _keywords(question: str) -> list[str]:
    """Return the meaningful stemmed words of the question."""
    return [
        _stem(word)
        for word in _tokens(question)
        if len(word) > 2 and word not in STOPWORDS
    ]


def _sentences(text: str) -> list[str]:
    """Split a chunk into sentences."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def _score(sentence_stems: set[str], keywords: list[str]) -> float:
    """Score a sentence by how many question words it contains."""
    score = 0.0
    for key in keywords:
        if key in sentence_stems:
            score += 2.0
        elif len(key) >= 5 and any(
            stem.startswith(key) for stem in sentence_stems
        ):
            score += 1.0
    return score


def _intent_boost(sentence: str, question: str) -> float:
    """Add weight to a sentence that has the kind of detail the question asks for."""
    low = (question or "").lower()
    boost = 0.0
    if any(word in low for word in _DATE_WORDS):
        if re.search(r"\b(19|20)\d{2}\b", sentence) or _MONTHS.search(sentence):
            boost += 1.5
    if any(word in low for word in _NUMBER_WORDS) and re.search(r"\d", sentence):
        boost += 1.5
    if any(word in low for word in _CONTACT_WORDS):
        if _EMAIL.search(sentence) or _PHONE.search(sentence):
            boost += 2.0
    return boost


def _is_noise(sentence: str) -> bool:
    """True for page headers, section labels and other non-sentence lines."""
    words = sentence.split()
    if len(sentence) < MIN_SENTENCE_CHARS:
        return True
    if len(words) < 5 and sentence[-1] not in ".!?":
        return True
    if sentence.endswith(":") and len(words) < 10:
        return True
    return False


def _fingerprint(sentence: str) -> str:
    """Return a short key used to drop duplicate sentences."""
    return re.sub(r"[^a-z0-9]+", "", sentence.lower())[:90]


def _shorten(sentence: str) -> str:
    """Cut a long sentence at a word boundary and clean its spacing."""
    clean = re.sub(r"\s+", " ", sentence).strip()
    if len(clean) <= MAX_SENTENCE_CHARS:
        return clean
    cut = clean[:MAX_SENTENCE_CHARS].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def _heading(question: str) -> str:
    """Pick a heading that matches what the question asks for."""
    low = (question or "").lower()
    for triggers, heading in INTENTS:
        if any(trigger in low for trigger in triggers):
            return heading
    return "Best matching passages from your documents"


def _citation(hit: dict[str, Any]) -> str:
    """Return 'file, p.N' for one retrieved chunk."""
    name = str(hit.get("filename") or "unknown file")
    page = hit.get("page", "?")
    return f"{name}, p.{page}"


def build_offline_answer(
    question: str, hits: list[dict[str, Any]], max_points: int = MAX_POINTS
) -> str:
    """Build a ranked, cited answer from the retrieved chunks."""
    keywords = _keywords(question)
    candidates: list[tuple[float, int, str, dict[str, Any]]] = []
    seen: set[str] = set()
    order = 0

    for hit in hits:
        text = str(hit.get("text") or "").strip()
        for sentence in _sentences(text):
            clean = re.sub(r"\s+", " ", sentence).strip()
            if _is_noise(clean):
                continue
            key = _fingerprint(clean)
            if not key or key in seen:
                continue
            seen.add(key)
            order += 1
            score = _score(_stems(clean), keywords) + _intent_boost(clean, question)
            candidates.append((score, order, clean, hit))

    if not candidates:
        return "I don't know based on the provided documents."

    matched = [item for item in candidates if item[0] > 0]
    ranked = sorted(matched, key=lambda item: (-item[0], item[1]))

    # Spread the points across files when several documents are in play.
    files = {str(hit.get("filename") or "") for _, _, _, hit in candidates}
    per_file_cap = 2 if len(files) > 1 else max_points
    chosen: list[tuple[float, int, str, dict[str, Any]]] = []
    per_file: dict[str, int] = {}
    for item in ranked:
        name = str(item[3].get("filename") or "")
        if per_file.get(name, 0) >= per_file_cap:
            continue
        chosen.append(item)
        per_file[name] = per_file.get(name, 0) + 1
        if len(chosen) >= max_points:
            break

    lines: list[str] = []
    if not chosen:
        # No shared word with the question: say so, then show the closest text.
        by_hit: dict[int, list[tuple[float, int, str, dict[str, Any]]]] = {}
        for item in candidates:
            by_hit.setdefault(id(item[3]), []).append(item)
        closest = [
            max(items, key=lambda item: (len(item[2]) >= 40, len(item[2])))
            for items in list(by_hit.values())[:2]
        ]
        closest.sort(key=lambda item: item[1])
        asked = re.sub(r"\s+", " ", (question or "").strip())
        lines.append(
            f"Your documents do not contain the words of this question"
            + (f' ("{asked}")' if asked else "")
            + ". These passages are the closest match:"
        )
        lines.append("")
        chosen = closest
    else:
        lines.append(f"**{_heading(question)}**")
        lines.append("")

    for _, _, sentence, hit in chosen:
        lines.append(f'- "{_shorten(sentence)}" — {_citation(hit)}')

    return "\n".join(lines) + "\n\n" + OFFLINE_FOOTNOTE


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
