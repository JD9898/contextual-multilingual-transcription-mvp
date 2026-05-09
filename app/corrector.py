"""Deterministic ballet-aware ASR correction pipeline.

Stages:
1. Preprocess (drop non-Latin junk, collapse repetition loops).
2. Score every word n-gram (n=1..4) against every glossary candidate; keep
   the best canonical per span.
3. Identify anchors — high-confidence, non-ambiguous matches — and compute
   ballet density (anchors per token).
4. Decide acceptance per candidate. Ambiguous (English-collision) aliases
   only fire when an anchor is nearby or density is high enough.
5. Resolve overlaps greedily by score.
6. Apply replacements; build extracted_terms / uncertain_phrases /
   suggested_corrections in parallel.

Tunable knobs are at the top of the module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .glossary import Glossary
from .phonetic import normalize, score
from .preprocess import preprocess


HIGH_CONF = 0.85       # auto-apply when not ambiguous (multi-word spans)
MEDIUM_CONF = 0.72     # auto-apply iff ballet context (multi-word spans)
SINGLE_WORD_HIGH = 0.92    # 1-word spans need a tighter bar — English/French
SINGLE_WORD_MEDIUM = 0.85  # collisions on single words are common
LOW_CONF = 0.58        # below this we ignore the candidate entirely
ANCHOR_WINDOW_TOKENS = 10
DENSITY_THRESHOLD = 0.04


@dataclass
class Token:
    text: str
    start: int
    end: int


@dataclass
class Candidate:
    start_token: int
    end_token: int     # exclusive
    start_char: int
    end_char: int
    surface_text: str
    canonical: str
    matched_alias: str
    score: float
    requires_context: bool


@dataclass
class TermSpan:
    canonical: str
    surface: str
    start_char: int
    end_char: int
    confidence: float


@dataclass
class UncertainPhrase:
    text: str
    start_char: int
    end_char: int
    closest_canonical: str
    confidence: float


@dataclass
class SuggestedCorrection:
    original: str
    suggestion: str
    start_char: int
    end_char: int
    confidence: float
    rationale: str
    accepted: bool


@dataclass
class CorrectionResult:
    corrected: str
    extracted_terms: list[TermSpan]
    uncertain_phrases: list[UncertainPhrase]
    suggested_corrections: list[SuggestedCorrection]
    notes: list[str]
    cleaned_text: str


def _tokenize(text: str) -> list[Token]:
    return [Token(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _find_candidates(tokens: list[Token], cleaned: str, glossary: Glossary, max_n: int = 4) -> list[Candidate]:
    out: list[Candidate] = []
    for i in range(len(tokens)):
        for n in range(1, max_n + 1):
            j = i + n
            if j > len(tokens):
                break
            span_text = cleaned[tokens[i].start : tokens[j - 1].end]
            best: tuple[float, str, str, bool, str] | None = None
            for cand in glossary.candidates:
                cand_words = len(cand.normalized.split())
                if abs(cand_words - n) > 2:
                    continue
                s = score(span_text, cand.surface)
                if s < LOW_CONF:
                    continue
                if best is None or s > best[0]:
                    best = (s, cand.canonical, cand.surface, cand.requires_context, cand.normalized)
            if best is None:
                continue
            s, canonical, alias, requires_ctx, _ = best
            out.append(
                Candidate(
                    start_token=i,
                    end_token=j,
                    start_char=tokens[i].start,
                    end_char=tokens[j - 1].end,
                    surface_text=span_text,
                    canonical=canonical,
                    matched_alias=alias,
                    score=s,
                    requires_context=requires_ctx,
                )
            )
    return out


def _overlaps(a: Candidate, b: Candidate) -> bool:
    return not (a.end_token <= b.start_token or b.end_token <= a.start_token)


def _resolve_overlaps(cands: list[Candidate]) -> list[Candidate]:
    accepted: list[Candidate] = []
    for c in sorted(cands, key=lambda x: (-x.score, x.start_char)):
        if any(_overlaps(c, a) for a in accepted):
            continue
        accepted.append(c)
    return sorted(accepted, key=lambda x: x.start_char)


def _has_anchor_nearby(c: Candidate, anchors: list[Candidate], window: int) -> bool:
    for a in anchors:
        if a is c:
            continue
        if _overlaps(a, c):
            return True
        gap = (
            c.start_token - a.end_token
            if a.end_token <= c.start_token
            else a.start_token - c.end_token
        )
        if gap <= window:
            return True
    return False


def _decide_accept(c: Candidate, anchors: list[Candidate], density: float) -> bool:
    near = _has_anchor_nearby(c, anchors, ANCHOR_WINDOW_TOKENS) or density >= DENSITY_THRESHOLD
    n_words = c.end_token - c.start_token
    high = SINGLE_WORD_HIGH if n_words == 1 else HIGH_CONF
    medium = SINGLE_WORD_MEDIUM if n_words == 1 else MEDIUM_CONF
    if c.score >= high:
        return near if c.requires_context else True
    if c.score >= medium:
        return near and not c.requires_context
    return False


def _maybe_recase(canonical: str, surface: str) -> str:
    if not surface or not canonical:
        return canonical
    if surface[0].isupper() and canonical[0].islower():
        return canonical[0].upper() + canonical[1:]
    return canonical


def _apply_replacements(text: str, cands: list[Candidate]) -> str:
    out: list[str] = []
    cursor = 0
    for c in sorted(cands, key=lambda x: x.start_char):
        out.append(text[cursor : c.start_char])
        out.append(_maybe_recase(c.canonical, c.surface_text))
        cursor = c.end_char
    out.append(text[cursor:])
    return "".join(out)


def _is_change(c: Candidate) -> bool:
    return normalize(c.surface_text) != normalize(c.canonical)


def _rationale(c: Candidate, near_anchor: bool, density: float, applied: bool) -> str:
    parts = [f"score={c.score:.2f}"]
    parts.append(f"alias='{c.matched_alias}' → '{c.canonical}'")
    if c.requires_context:
        parts.append("context-required alias")
        parts.append(f"anchor_nearby={near_anchor}")
    if c.score < HIGH_CONF:
        parts.append(f"density={density:.2f}")
    parts.append("applied" if applied else "not applied")
    return "; ".join(parts)


def correct(
    raw_asr: str,
    glossary: Glossary,
    domain_terms: list[str] | None = None,
) -> CorrectionResult:
    cleaned, notes = preprocess(raw_asr)
    sub = glossary.restrict_to(domain_terms) if domain_terms else glossary

    tokens = _tokenize(cleaned)
    candidates = _find_candidates(tokens, cleaned, sub)

    anchors = [c for c in candidates if c.score >= HIGH_CONF and not c.requires_context]
    anchors = _resolve_overlaps(anchors)

    n_tokens = max(1, len(tokens))
    density = len(anchors) / n_tokens

    accepted_pool = [c for c in candidates if _decide_accept(c, anchors, density)]
    accepted = _resolve_overlaps(accepted_pool)
    accepted_ids = {id(c) for c in accepted}

    corrected = _apply_replacements(cleaned, accepted)

    extracted_terms: list[TermSpan] = []
    uncertain_phrases: list[UncertainPhrase] = []
    suggested_corrections: list[SuggestedCorrection] = []

    for c in candidates:
        applied = id(c) in accepted_ids
        near = _has_anchor_nearby(c, anchors, ANCHOR_WINDOW_TOKENS)
        change = _is_change(c)
        if applied:
            extracted_terms.append(
                TermSpan(
                    canonical=c.canonical,
                    surface=c.surface_text,
                    start_char=c.start_char,
                    end_char=c.end_char,
                    confidence=round(c.score, 3),
                )
            )
            if change:
                suggested_corrections.append(
                    SuggestedCorrection(
                        original=c.surface_text,
                        suggestion=c.canonical,
                        start_char=c.start_char,
                        end_char=c.end_char,
                        confidence=round(c.score, 3),
                        rationale=_rationale(c, near, density, True),
                        accepted=True,
                    )
                )
        else:
            if not change:
                continue
            if c.score >= MEDIUM_CONF:
                suggested_corrections.append(
                    SuggestedCorrection(
                        original=c.surface_text,
                        suggestion=c.canonical,
                        start_char=c.start_char,
                        end_char=c.end_char,
                        confidence=round(c.score, 3),
                        rationale=_rationale(c, near, density, False),
                        accepted=False,
                    )
                )
            else:
                uncertain_phrases.append(
                    UncertainPhrase(
                        text=c.surface_text,
                        start_char=c.start_char,
                        end_char=c.end_char,
                        closest_canonical=c.canonical,
                        confidence=round(c.score, 3),
                    )
                )

    return CorrectionResult(
        corrected=corrected,
        extracted_terms=_dedupe_terms(extracted_terms),
        uncertain_phrases=uncertain_phrases,
        suggested_corrections=suggested_corrections,
        notes=notes,
        cleaned_text=cleaned,
    )


def _dedupe_terms(terms: list[TermSpan]) -> list[TermSpan]:
    seen: set[tuple[int, int]] = set()
    out: list[TermSpan] = []
    for t in sorted(terms, key=lambda x: x.start_char):
        key = (t.start_char, t.end_char)
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out
