"""End-to-end and unit tests for the corrector pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.corrector import correct
from app.glossary import Glossary
from app.metrics import compute_metrics
from app.phonetic import normalize, score
from app.preprocess import (
    collapse_sentence_loops,
    collapse_word_repeats,
    preprocess,
    strip_non_latin_words,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
GLOSSARY_PATH = REPO_ROOT / "data" / "ballet_terms.json"
TEST_CASES_PATH = Path(__file__).parent / "test_cases.json"


@pytest.fixture(scope="module")
def glossary() -> Glossary:
    return Glossary.load(GLOSSARY_PATH)


@pytest.fixture(scope="module")
def test_cases() -> list[dict]:
    return json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))


# ---- preprocess unit tests ----


def test_strip_non_latin_drops_hebrew_tokens():
    text = "Promenade in that position, דלופה וכרטה פרומנב, towards the end."
    cleaned, dropped = strip_non_latin_words(text)
    assert dropped == 3
    assert "דלופה" not in cleaned
    assert "Promenade" in cleaned


def test_collapse_word_repeats_collapses_three_plus_only():
    cleaned, n = collapse_word_repeats("you you you you")
    assert cleaned == "you you"
    assert n == 2

    # Two-in-a-row is preserved (could be a real stutter or emphasis).
    cleaned2, n2 = collapse_word_repeats("no no thank you")
    assert cleaned2 == "no no thank you"
    assert n2 == 0


def test_collapse_sentence_loops_dedupes_whisper_loop():
    text = (
        "I'm going to show you how. "
        "I'm going to show you how. "
        "I'm going to show you how. "
        "Now plié."
    )
    cleaned, dropped = collapse_sentence_loops(text)
    assert dropped == 2
    assert cleaned.count("show you how") == 1
    assert "plié" in cleaned.lower()


# ---- phonetic scoring sanity ----


@pytest.mark.parametrize(
    "span, target, min_score",
    [
        # Accent-stripped variants must score essentially identical.
        ("tombe", "tombé", 0.95),
        ("plie", "plié", 0.95),
        ("developpe", "développé", 0.90),
        # 2/3 words shared should still score reasonably high.
        ("Rond de Champs", "rond de jambe", 0.55),
    ],
)
def test_phonetic_scoring_above_threshold(span, target, min_score):
    s = score(span, target)
    assert s >= min_score, f"score({span!r}, {target!r}) = {s:.2f} < {min_score}"


def test_phonetic_does_not_force_distant_match():
    # 'form due' vs 'fondu' is not phonetically close as separate words —
    # the corrector handles this kind of corruption via the alias list
    # ('form due' is registered as an alias of 'fondu'), not via raw scoring.
    assert score("form due", "fondu") < 0.6


def test_phonetic_normalization_strips_accents():
    assert normalize("développé") == "developpe"
    assert normalize("Tombé") == "tombe"


def test_phonetic_unrelated_words_score_low():
    assert score("hello there", "rond de jambe") < 0.5


# ---- end-to-end via test_cases.json ----


def _result_for(case: dict, glossary: Glossary):
    return correct(
        raw_asr=case["raw_asr"],
        glossary=glossary,
        domain_terms=case.get("domain_terms"),
    )


def test_phonetic_basic_corrects_fondu_and_rond_de_jambe(test_cases, glossary):
    case = next(c for c in test_cases if c["audio_id"] == "phonetic_basic")
    result = _result_for(case, glossary)
    canonicals = {t.canonical.lower() for t in result.extracted_terms}
    assert "fondu" in canonicals
    assert "rond de jambe" in canonicals


def test_english_collision_fires_only_with_ballet_context(test_cases, glossary):
    gated = next(c for c in test_cases if c["audio_id"] == "english_collision_gated")
    no_ctx = next(c for c in test_cases if c["audio_id"] == "english_collision_no_context")

    gated_result = _result_for(gated, glossary)
    no_ctx_result = _result_for(no_ctx, glossary)

    assert "en dehors" in gated_result.corrected.lower()
    assert "en dehors" not in no_ctx_result.corrected.lower()


def test_whisper_loop_collapsed_before_matching(test_cases, glossary):
    case = next(c for c in test_cases if c["audio_id"] == "whisper_repetition_loop")
    result = _result_for(case, glossary)
    assert any("duplicate sentence" in note for note in result.notes)
    # Ensure the loop is actually gone in the corrected output.
    assert result.corrected.lower().count("show you how to do this") <= 1


def test_non_latin_junk_dropped(test_cases, glossary):
    case = next(c for c in test_cases if c["audio_id"] == "non_latin_junk")
    result = _result_for(case, glossary)
    assert any("non-Latin" in note for note in result.notes)
    assert "דלופה" not in result.corrected


def test_consecutive_corruptions_resolve_without_overlap(test_cases, glossary):
    case = next(c for c in test_cases if c["audio_id"] == "consecutive_corruptions")
    result = _result_for(case, glossary)
    canonicals = {t.canonical.lower() for t in result.extracted_terms}
    for required in ["tendu", "grand battement", "tombé"]:
        assert required.lower() in canonicals
    # Spans must not overlap (corrector contract).
    spans = sorted([(t.start_char, t.end_char) for t in result.extracted_terms])
    for (a_start, a_end), (b_start, b_end) in zip(spans, spans[1:]):
        assert a_end <= b_start


def test_wer_improves_or_holds_on_all_cases(test_cases, glossary):
    failures = []
    for case in test_cases:
        result = _result_for(case, glossary)
        m = compute_metrics(
            raw_asr=case["raw_asr"],
            corrected=result.corrected,
            ground_truth=case["ground_truth"],
            domain_terms=case.get("domain_terms", []),
        )
        expects = case.get("expects", {})
        must_improve = expects.get("wer_must_improve", False)
        if must_improve and m.wer_after >= m.wer_before:
            failures.append(
                f"{case['audio_id']}: WER did not improve (before={m.wer_before}, after={m.wer_after})"
            )
        elif not must_improve and m.wer_after > m.wer_before:
            failures.append(
                f"{case['audio_id']}: WER regressed (before={m.wer_before}, after={m.wer_after})"
            )
    assert not failures, "\n".join(failures)
