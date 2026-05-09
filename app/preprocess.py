"""Preprocessing: strip ASR artifacts before glossary matching.

Three passes, in order:
1. Drop tokens that are entirely non-Latin script (multilingual ASR junk).
2. Collapse runs of 3+ identical adjacent words ("you you you").
3. Collapse near-duplicate consecutive sentences (Whisper hallucination loops).

Each pass returns the cleaned text plus a count of changes for the response notes.
"""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz


def _is_non_latin_word(word: str) -> bool:
    letters = [c for c in word if c.isalpha()]
    if not letters:
        return False
    for c in letters:
        try:
            name = unicodedata.name(c)
        except ValueError:
            return False
        if "LATIN" not in name:
            continue
        return False
    return True


def strip_non_latin_words(text: str) -> tuple[str, int]:
    parts = re.split(r"(\s+)", text)
    out: list[str] = []
    dropped = 0
    for p in parts:
        if p and not p.isspace() and _is_non_latin_word(p):
            dropped += 1
            continue
        out.append(p)
    cleaned = re.sub(r"\s+", " ", "".join(out)).strip()
    return cleaned, dropped


def _norm_word(w: str) -> str:
    return w.lower().strip(".,!?;:'\"()[]")


def collapse_word_repeats(text: str, run_threshold: int = 3) -> tuple[str, int]:
    """Drop the 3rd, 4th, ... occurrence of an identical word run."""
    words = text.split()
    out: list[str] = []
    collapsed = 0
    for w in words:
        if len(out) >= run_threshold - 1 and all(
            _norm_word(w) == _norm_word(out[-i]) for i in range(1, run_threshold)
        ):
            collapsed += 1
            continue
        out.append(w)
    return " ".join(out), collapsed


_SENTENCE_PATTERN = re.compile(r"([^.!?]+)([.!?]+|$)", re.DOTALL)


def _split_sentences(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for m in _SENTENCE_PATTERN.finditer(text):
        body = m.group(1).strip()
        sep = m.group(2) or ""
        if body:
            out.append((body, sep))
    return out


def collapse_sentence_loops(
    text: str, similarity: float = 0.85, window: int = 4
) -> tuple[str, int]:
    """Drop a sentence if it is >= `similarity` similar to any of the last `window` kept sentences."""
    sentences = _split_sentences(text)
    kept: list[tuple[str, str]] = []
    dropped = 0
    for body, sep in sentences:
        if any(
            fuzz.ratio(body.lower(), prev.lower()) / 100.0 >= similarity
            for prev, _ in kept[-window:]
        ):
            dropped += 1
            continue
        kept.append((body, sep))
    if not kept:
        return text.strip(), dropped
    rebuilt = " ".join(f"{b}{s}".strip() for b, s in kept)
    return rebuilt, dropped


def preprocess(text: str) -> tuple[str, list[str]]:
    notes: list[str] = []
    cleaned, n_non_latin = strip_non_latin_words(text)
    if n_non_latin:
        notes.append(f"dropped {n_non_latin} non-Latin script word(s)")

    cleaned, n_word_runs = collapse_word_repeats(cleaned)
    if n_word_runs:
        notes.append(f"collapsed {n_word_runs} consecutive word repetition(s)")

    cleaned, n_sent_loops = collapse_sentence_loops(cleaned)
    if n_sent_loops:
        notes.append(
            f"collapsed {n_sent_loops} duplicate sentence(s) (likely ASR hallucination loop)"
        )

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, notes
