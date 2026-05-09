"""LLM post-processing — stub only.

The MVP intentionally uses deterministic correction first to bound
hallucination risk and keep behavior auditable. A future extension can
plug in here to:

    * rerank suggested_corrections that the rule-based pipeline marked
      `accepted=False`,
    * rewrite uncertain_phrases with full-transcript context,
    * fall back when the rule-based pipeline returned no candidates for a
      span that visibly contains a French ballet term.

Any LLM step should run AFTER the deterministic pipeline so the rule-based
output remains the ground floor and the LLM's role is bounded to a
specific, reviewable set of spans.
"""

from __future__ import annotations

from typing import Iterable

from .corrector import CorrectionResult, SuggestedCorrection


def llm_rerank(
    result: CorrectionResult,
    *,
    enabled: bool = False,
) -> Iterable[SuggestedCorrection]:
    """Placeholder: returns the existing suggestions unchanged.

    When `enabled` is True in a future implementation, this should call an
    LLM to score `result.suggested_corrections` (especially `accepted=False`
    items) using the full corrected transcript as context, and return an
    updated list. For now, it is a no-op so the API surface is stable.
    """
    if enabled:
        raise NotImplementedError(
            "LLM rerank is intentionally not wired up in the MVP. See README."
        )
    return result.suggested_corrections
