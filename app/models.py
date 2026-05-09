"""Pydantic schemas for the /correct endpoint."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TimestampSegment(BaseModel):
    start: float
    end: float
    text: str


class CorrectRequest(BaseModel):
    raw_asr: str = Field(..., description="Raw ASR transcript text.")
    timestamps: Optional[list[TimestampSegment]] = Field(
        default=None,
        description="Optional segment timestamps from the ASR system. Preserved in the response; not used for segment-level WER in the MVP.",
    )
    domain_terms: Optional[list[str]] = Field(
        default=None,
        description="Optional caller-supplied glossary subset. If provided, the corrector only considers these canonical terms (and their aliases).",
    )
    ground_truth: Optional[str] = Field(
        default=None,
        description="If provided, the response includes WER and term-level metrics.",
    )


class TermSpanModel(BaseModel):
    canonical: str
    surface: str
    start_char: int
    end_char: int
    confidence: float


class UncertainPhraseModel(BaseModel):
    text: str
    start_char: int
    end_char: int
    closest_canonical: str
    confidence: float


class SuggestedCorrectionModel(BaseModel):
    original: str
    suggestion: str
    start_char: int
    end_char: int
    confidence: float
    rationale: str
    accepted: bool


class PerTermModel(BaseModel):
    term: str
    present_in_raw: bool
    present_in_corrected: bool
    present_in_truth: bool


class MetricsModel(BaseModel):
    wer_before: float
    wer_after: float
    term_recall_before: float
    term_recall_after: float
    term_precision_after: float
    per_term: list[PerTermModel]


class CorrectResponse(BaseModel):
    corrected: str
    extracted_terms: list[TermSpanModel]
    uncertain_phrases: list[UncertainPhraseModel]
    suggested_corrections: list[SuggestedCorrectionModel]
    notes: list[str]
    timestamps: Optional[list[TimestampSegment]] = None
    metrics: Optional[MetricsModel] = None
