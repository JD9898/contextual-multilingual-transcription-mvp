"""Phonetic + fuzzy scoring helpers.

`score(span, target)` returns a value in [0, 1] combining:
- Double Metaphone similarity on phonetic codes (weighted higher)
- RapidFuzz token-level surface similarity
- a length-mismatch penalty so short spans don't grab onto long terms

Designed to be transparent and swappable: the corrector pipeline only depends
on `score()`, `normalize()`, and `is_exact_match()`.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from metaphone import doublemetaphone
from rapidfuzz import fuzz


PHONETIC_WEIGHT = 0.6
SURFACE_WEIGHT = 0.4


def normalize(text: str) -> str:
    """Lowercase, strip accents and most punctuation, collapse whitespace.

    Used for matching only — canonical forms are restored from the glossary
    at output time so accents are preserved.
    """
    decomposed = unicodedata.normalize("NFD", text)
    no_accents = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    lowered = no_accents.lower()
    cleaned = re.sub(r"[^\w\s'-]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


@lru_cache(maxsize=4096)
def _metaphone_phrase(text: str) -> str:
    """Compute a phonetic key for a (possibly multi-word) phrase."""
    if not text:
        return ""
    parts = []
    for word in text.split():
        primary, _ = doublemetaphone(word)
        parts.append(primary or word)
    return " ".join(parts)


def is_exact_match(span: str, target: str) -> bool:
    return normalize(span) == normalize(target)


def _length_penalty(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    return min(la, lb) / max(la, lb)


def score(span: str, target: str) -> float:
    """Combined phonetic+fuzzy similarity in [0, 1]."""
    a = normalize(span)
    b = normalize(target)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    surface = fuzz.ratio(a, b) / 100.0

    pa = _metaphone_phrase(a)
    pb = _metaphone_phrase(b)
    if pa and pb:
        phonetic = fuzz.ratio(pa, pb) / 100.0
    else:
        phonetic = 0.0

    combined = PHONETIC_WEIGHT * phonetic + SURFACE_WEIGHT * surface
    return combined * (0.5 + 0.5 * _length_penalty(a, b))
