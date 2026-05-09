"""Glossary loader and lookup index.

The glossary file groups aliases under canonical terms, and lists ambiguous
aliases (English-word collisions) in a separate `context_required_aliases`
section. The loader flattens both into a single search index where each
candidate alias carries a `requires_context` flag for downstream gating.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .phonetic import normalize


@dataclass(frozen=True)
class AliasCandidate:
    surface: str               # original alias text (canonical or alias as given)
    canonical: str             # canonical (accented) ballet term
    normalized: str            # normalized form for matching
    requires_context: bool


@dataclass
class Glossary:
    candidates: list[AliasCandidate] = field(default_factory=list)
    canonicals: list[str] = field(default_factory=list)
    canonical_normalized: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, path: str | Path) -> "Glossary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        terms = data.get("terms", {})
        ctx_required_raw = data.get("context_required_aliases", []) or []
        ctx_required = {normalize(a) for a in ctx_required_raw}

        candidates: list[AliasCandidate] = []
        canonicals: list[str] = []
        canonical_norm: set[str] = set()

        for canonical, body in terms.items():
            canonicals.append(canonical)
            canonical_norm.add(normalize(canonical))
            # canonical itself is a candidate (so already-correct text scores 1.0)
            candidates.append(
                AliasCandidate(
                    surface=canonical,
                    canonical=canonical,
                    normalized=normalize(canonical),
                    requires_context=False,
                )
            )
            for alias in body.get("aliases", []):
                norm = normalize(alias)
                if not norm:
                    continue
                candidates.append(
                    AliasCandidate(
                        surface=alias,
                        canonical=canonical,
                        normalized=norm,
                        requires_context=norm in ctx_required,
                    )
                )

        # Dedupe by (normalized, canonical) keeping first
        seen: set[tuple[str, str]] = set()
        unique: list[AliasCandidate] = []
        for c in candidates:
            key = (c.normalized, c.canonical)
            if key in seen:
                continue
            seen.add(key)
            unique.append(c)

        return cls(candidates=unique, canonicals=canonicals, canonical_normalized=canonical_norm)

    def restrict_to(self, canonical_subset: Iterable[str]) -> "Glossary":
        """Return a sub-glossary containing only the listed canonical terms.

        Match is done on normalized canonical names, so callers can pass
        either accented or unaccented spellings.
        """
        wanted = {normalize(t) for t in canonical_subset}
        if not wanted:
            return self
        keep_canonicals = [c for c in self.canonicals if normalize(c) in wanted]
        keep_norm = {normalize(c) for c in keep_canonicals}
        keep_candidates = [c for c in self.candidates if normalize(c.canonical) in keep_norm]
        return Glossary(
            candidates=keep_candidates,
            canonicals=keep_canonicals,
            canonical_normalized=keep_norm,
        )

    def is_canonical_token(self, token: str) -> bool:
        return normalize(token) in self.canonical_normalized
