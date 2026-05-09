"""FastAPI app: a single POST /correct endpoint.

The glossary is loaded once at import time. To use a different glossary
file, set the BALLET_GLOSSARY_PATH env var before launching uvicorn.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI

from .corrector import CorrectionResult, correct
from .glossary import Glossary
from .metrics import compute_metrics
from .models import (
    CorrectRequest,
    CorrectResponse,
    MetricsModel,
    PerTermModel,
    SuggestedCorrectionModel,
    TermSpanModel,
    UncertainPhraseModel,
)


_GLOSSARY_PATH = Path(
    os.environ.get(
        "BALLET_GLOSSARY_PATH",
        Path(__file__).resolve().parent.parent / "data" / "ballet_terms.json",
    )
)


app = FastAPI(
    title="Ballet ASR Corrector",
    description="Deterministic, glossary-driven correction of ASR transcripts for mixed English/French ballet-class audio.",
    version="0.1.0",
)


_glossary = Glossary.load(_GLOSSARY_PATH)


def _to_response(
    result: CorrectionResult,
    request: CorrectRequest,
) -> CorrectResponse:
    metrics_model = None
    if request.ground_truth is not None:
        m = compute_metrics(
            raw_asr=request.raw_asr,
            corrected=result.corrected,
            ground_truth=request.ground_truth,
            domain_terms=request.domain_terms or [],
        )
        metrics_model = MetricsModel(
            wer_before=m.wer_before,
            wer_after=m.wer_after,
            term_recall_before=m.term_recall_before,
            term_recall_after=m.term_recall_after,
            term_precision_after=m.term_precision_after,
            per_term=[PerTermModel(**asdict(p)) for p in m.per_term],
        )

    return CorrectResponse(
        corrected=result.corrected,
        extracted_terms=[TermSpanModel(**asdict(t)) for t in result.extracted_terms],
        uncertain_phrases=[UncertainPhraseModel(**asdict(u)) for u in result.uncertain_phrases],
        suggested_corrections=[SuggestedCorrectionModel(**asdict(s)) for s in result.suggested_corrections],
        notes=result.notes,
        timestamps=request.timestamps,
        metrics=metrics_model,
    )


@app.post("/correct", response_model=CorrectResponse)
def correct_endpoint(request: CorrectRequest) -> CorrectResponse:
    result = correct(
        raw_asr=request.raw_asr,
        glossary=_glossary,
        domain_terms=request.domain_terms,
    )
    return _to_response(result, request)


@app.get("/healthz")
def health() -> dict:
    return {
        "status": "ok",
        "glossary_terms": len(_glossary.canonicals),
        "glossary_candidates": len(_glossary.candidates),
    }
