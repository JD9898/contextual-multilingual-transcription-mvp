"""Tests for WER and term-level accuracy metrics."""

from __future__ import annotations

import pytest

from app.metrics import compute_metrics


def test_perfect_corrected_gives_zero_wer_after():
    m = compute_metrics(
        raw_asr="form due to the front",
        corrected="fondu to the front",
        ground_truth="fondu to the front",
        domain_terms=["fondu"],
    )
    assert m.wer_after == 0.0
    assert m.wer_before > 0.0


def test_term_recall_picks_up_corrections():
    m = compute_metrics(
        raw_asr="form due to the front",
        corrected="fondu to the front",
        ground_truth="fondu to the front",
        domain_terms=["fondu"],
    )
    assert m.term_recall_before == 0.0
    assert m.term_recall_after == 1.0


def test_accent_insensitive_term_match():
    m = compute_metrics(
        raw_asr="we tombe forward",
        corrected="we tombé forward",
        ground_truth="we tombé forward",
        domain_terms=["tombé"],
    )
    # 'tombe' (no accent) in raw should still register as a hit thanks to normalization.
    assert m.term_recall_before == 1.0
    assert m.term_recall_after == 1.0


def test_per_term_flags_each_state():
    m = compute_metrics(
        raw_asr="form due, plie, the bar",
        corrected="fondu, plié, the bar",
        ground_truth="fondu, plié, barre",
        domain_terms=["fondu", "plié", "barre"],
    )
    by_term = {p.term: p for p in m.per_term}
    assert by_term["fondu"].present_in_corrected
    assert by_term["plié"].present_in_corrected
    assert not by_term["barre"].present_in_corrected
    assert by_term["barre"].present_in_truth


def test_no_domain_terms_returns_neutral_term_metrics():
    m = compute_metrics(
        raw_asr="hello world",
        corrected="hello world",
        ground_truth="hello world",
        domain_terms=[],
    )
    assert m.term_recall_before == 1.0
    assert m.term_recall_after == 1.0
    assert m.term_precision_after == 1.0
    assert m.per_term == []


@pytest.mark.parametrize(
    "raw, corrected, truth, expected_better",
    [
        ("form due plie", "fondu plié", "fondu plié", True),
        ("hello there", "hello there", "hello there", False),  # equal, not strictly better
    ],
)
def test_wer_after_never_worse_when_corrected_aligns_with_truth(
    raw, corrected, truth, expected_better
):
    m = compute_metrics(raw_asr=raw, corrected=corrected, ground_truth=truth, domain_terms=[])
    if expected_better:
        assert m.wer_after < m.wer_before
    else:
        assert m.wer_after == m.wer_before
