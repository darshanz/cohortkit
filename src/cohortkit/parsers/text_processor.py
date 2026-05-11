import re
from typing import Iterable, List


WHITESPACE_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text or "").strip()


def clean_text(text: str) -> str:
    text = (text or "").replace("\xa0", " ")
    return normalize_whitespace(text)


def split_sentences(text: str) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def contains_any(text: str, terms: Iterable[str]) -> bool:
    low = (text or "").lower()
    return any(term.lower() in low for term in terms)
