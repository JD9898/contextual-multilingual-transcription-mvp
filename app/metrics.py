"""Evaluation metrics: WER (full-transcript) and term-level accuracy.

Both are accent-insensitive: matching is done on a normalized form so that
'tombe' in raw_asr counts as a hit against canonical 'tombé'. Canonical
spellings are still preserved in the corrected output — see corrector.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import jiwer

from .phonetic import normalize


@dataclass
class PerTermResult:
    term: str
    present_in_raw: bool
    present_in_corrected: bool
    present_in_truth: bool


@dataclass
class Metrics:
    wer_before: float
    wer_after: float
    term_recall_before: float
    term_recall_after: float
    term_precision_after: float
    per_term: list[PerTermResult]


def _wer(reference: str, hypothesis: str) -> float:
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def _contains_term(haystack_normalized: str, term: str) -> bool:
    t = normalize(term)
    if not t:
        return False
    return re.search(rf"\b{re.escape(t)}\b", haystack_normalized) is not None


def compute_metrics(
    raw_asr: str,
    corrected: str,
    ground_truth: str,
    domain_terms: list[str],
) -> Metrics:
    wer_before = _wer(ground_truth, raw_asr)
    wer_after = _wer(ground_truth, corrected)

    raw_n = normalize(raw_asr)
    corr_n = normalize(corrected)
    truth_n = normalize(ground_truth)

    per_term: list[PerTermResult] = []
    for term in domain_terms:
        per_term.append(
            PerTermResult(
                term=term,
                present_in_raw=_contains_term(raw_n, term),
                present_in_corrected=_contains_term(corr_n, term),
                present_in_truth=_contains_term(truth_n, term),
            )
        )

    truth_terms = [r for r in per_term if r.present_in_truth]
    n_truth = len(truth_terms)
    n_corr = sum(1 for r in per_term if r.present_in_corrected)
    n_corr_and_truth = sum(1 for r in per_term if r.present_in_corrected and r.present_in_truth)
    n_raw_and_truth = sum(1 for r in per_term if r.present_in_raw and r.present_in_truth)

    term_recall_before = n_raw_and_truth / n_truth if n_truth else 1.0
    term_recall_after = n_corr_and_truth / n_truth if n_truth else 1.0
    term_precision_after = n_corr_and_truth / n_corr if n_corr else 1.0

    return Metrics(
        wer_before=round(wer_before, 4),
        wer_after=round(wer_after, 4),
        term_recall_before=round(term_recall_before, 4),
        term_recall_after=round(term_recall_after, 4),
        term_precision_after=round(term_precision_after, 4),
        per_term=per_term,
    )
