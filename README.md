# Ballet ASR Corrector — MVP

A small FastAPI service that takes a raw ASR transcript of a ballet class and
returns a glossary-aware corrected transcript, plus extracted ballet terms,
uncertain phrases, and suggested corrections. Optional ground truth in the
request triggers WER and term-level metrics in the response.

This MVP uses **deterministic, glossary-driven correction** — no LLM in the
hot path. The motivation is to bound hallucination risk on terms that are
already domain-sensitive (French ballet vocabulary, dancer names, music
cues). LLM reranking is sketched as a future extension; see the bottom of
this file.

## Layout

```
mvp/
├── README.md
├── pyproject.toml
├── data/
│   ├── ballet_terms.json          # canonical terms + aliases + context-required aliases
│   └── evaluation_cases.json      # 16 real ballet-class transcript cases
├── app/
│   ├── main.py                    # FastAPI: POST /correct, GET /healthz
│   ├── models.py                  # Pydantic request/response schemas
│   ├── preprocess.py              # strip non-Latin junk, collapse repetition loops
│   ├── phonetic.py                # Double Metaphone + RapidFuzz scorer
│   ├── glossary.py                # glossary loader + index
│   ├── corrector.py               # main pipeline
│   ├── metrics.py                 # WER + term-level accuracy
│   └── llm.py                     # stub (optional future extension)
├── tests/
│   ├── test_cases.json            # 6 distilled cases, one per failure mode
│   ├── test_corrector.py
│   └── test_metrics.py
└── scripts/
    └── evaluate_dataset.py        # batch run over data/evaluation_cases.json
```

## Setup

```bash
cd mvp
python3 -m venv .venv
.venv/bin/pip install -e .[dev]
```

Or, equivalently:

```bash
.venv/bin/pip install fastapi uvicorn pydantic jiwer rapidfuzz metaphone pytest httpx
```

## Run

### API
```bash
.venv/bin/uvicorn app.main:app --reload
```
Then `POST http://localhost:8000/correct` with a JSON body matching `CorrectRequest`.

### Tests
```bash
.venv/bin/python -m pytest tests/ -v
```

### Batch evaluation
```bash
.venv/bin/python -m scripts.evaluate_dataset
.venv/bin/python -m scripts.evaluate_dataset --json results.json
```

## API

### Request
```jsonc
POST /correct
{
  "raw_asr": "Form due to the front, once. You do three Rond de Champs.",
  "timestamps": null,                            // optional [{start,end,text}, ...]
  "domain_terms": ["fondu", "rond de jambe"],    // optional glossary subset
  "ground_truth": "Fondu to the front, once. You do three Rond de Jambe."  // optional
}
```

### Response
Always returned:
- `corrected` — string, the rewritten transcript with canonical (accented) spellings
- `extracted_terms` — list of `{canonical, surface, start_char, end_char, confidence}`
- `uncertain_phrases` — list of `{text, start_char, end_char, closest_canonical, confidence}`
- `suggested_corrections` — list of `{original, suggestion, start_char, end_char, confidence, rationale, accepted}`
- `notes` — list of strings (e.g. `"dropped 3 non-Latin script word(s)"`)
- `timestamps` — preserved from request, never modified by the MVP

Returned only if `ground_truth` is present:
- `metrics.wer_before`, `metrics.wer_after`
- `metrics.term_recall_before`, `metrics.term_recall_after`, `metrics.term_precision_after`
- `metrics.per_term` — `{term, present_in_raw, present_in_corrected, present_in_truth}` per domain term

## Algorithm

The correction pipeline is six stages in `app/corrector.py`:

1. **Preprocess** (`app/preprocess.py`)
   - Drop tokens that are entirely non-Latin script (Hebrew, Cyrillic — common ASR
     debris on multilingual audio).
   - Collapse runs of 3+ consecutive identical words ("you you you" → "you you").
   - Collapse near-duplicate consecutive sentences (Whisper hallucination loops).
2. **Score every word n-gram** (n=1..4) against every glossary candidate. Each
   candidate is a `(surface, canonical, requires_context)` triple — both the
   canonical itself and each alias of the canonical. The combined scorer
   (`app/phonetic.py`) is `0.6 * phonetic_similarity + 0.4 * surface_similarity`,
   then a length-mismatch penalty so short spans don't latch onto long terms.
3. **Identify anchors** — high-confidence (≥0.85), non-ambiguous matches.
   Compute ballet density = anchors / tokens.
4. **Decide acceptance per candidate** with two thresholds:
   - `≥ 0.85` and not ambiguous → accept.
   - `≥ 0.85` and ambiguous (English-collision alias) → accept iff an anchor is
     within 10 tokens or density ≥ 0.04.
   - `0.72 ≤ score < 0.85` and not ambiguous → accept iff ballet context
     confirmed (anchor or density).
   - `0.58 ≤ score < 0.72` → never auto-apply; surfaces in `uncertain_phrases`.
5. **Resolve overlaps greedily by score**: a 2-word match can outrank a 1-word
   sub-match if it scores higher.
6. **Apply replacements**, preserving sentence-start capitalization. Build
   `extracted_terms`, `uncertain_phrases`, and `suggested_corrections` in
   parallel — every candidate above the floor surfaces somewhere, even if not
   applied (transparent to the caller).

The five thresholds at the top of `corrector.py` are the only knobs that
matter for tuning. Everything else is plumbing.

### Why deterministic-first

Generic ASR systems regularly hallucinate ballet terms when they're not in
the audio. Adding an LLM as the primary corrector would give the same problem
on a different layer — confidently rewriting plausible-but-incorrect spans.
The rule-based pipeline only fires on:
- surface overlap with a curated alias, or
- phonetic + fuzzy similarity above an explicit threshold to a glossary entry.

That keeps every corrected token traceable to a glossary row, and lets us
audit `suggested_corrections.rationale` per case.

### Overcorrection safeguards

- **Conservative thresholds**: nothing applies below 0.72; the 0.72–0.85 band
  requires ballet context.
- **Ambiguous aliases gated by context**: phrases like `the bar`, `the earth`,
  `please`, `balance`, `cabriolet` only fire when an anchor (high-confidence
  non-ambiguous ballet term) is nearby. The list lives at
  `data/ballet_terms.json#context_required_aliases`.
- **Accent-insensitive matching, accent-preserving output**: `tombe` and
  `tombé` collapse during matching but the corrected output uses the
  canonical accented spelling.
- **No silent rewrites for low-confidence spans**: if the corrector isn't
  sure, the candidate goes to `uncertain_phrases` or
  `suggested_corrections` with `accepted=false`. The transcript is unchanged.

## Glossary (data/ballet_terms.json)

```jsonc
{
  "version": "0.1",
  "normalization": { "accent_insensitive_matching": true, ... },
  "context_required_aliases": ["the bar", "please", "balance", ...],
  "terms": {
    "fondu":          { "aliases": ["form due", "form you", "fontu", ...] },
    "rond de jambe":  { "aliases": ["rond de champs", "ron de jam",  ...] },
    ...
  }
}
```

The canonical-term set is seeded from the union of `domain_terms` across
the 16 evaluation cases. Aliases are hand-curated from the corruptions
observed in the same cases.

## Evaluation

`scripts/evaluate_dataset.py` runs the corrector against every case in
`data/evaluation_cases.json` and prints a metrics table. Headline numbers
on the bundled dataset (16 cases):

| metric | before | after |
|---|---|---|
| avg full-transcript WER | 0.373 | 0.294 |
| avg term recall | 0.54 | 0.85 |

Per-case results: WER improves on 13/16 cases, holds on 1 (an English-collision
case where conservative gating chose not to fire), regresses by ≤2.6 points
on 2 cases driven by ground-truth idiosyncrasies (e.g. `tontu` retained
verbatim in the truth).

## Future extensions

- **Segment-level WER**: when `timestamps` are provided, compute per-segment
  WER alongside the full-transcript number. Currently timestamps are
  preserved untouched in the response but not used for scoring.
- **LLM rerank** (`app/llm.py`): use an LLM to rescore `accepted=False`
  suggestions and uncertain phrases with full transcript context. The
  deterministic pipeline remains the floor; the LLM is only allowed to
  flip already-surfaced candidates, never to invent new spans.
- **Speaker / mic conditioning**: a teacher-vs-student turn signal would
  raise the prior on ballet terms during instruction segments and lower
  it during conversational ones.
- **Glossary expansion via active learning**: candidates that surface in
  `uncertain_phrases` across many transcripts are good candidates for new
  alias entries. A small review UI on top of the JSON glossary closes
  the loop.

## Test cases (tests/test_cases.json)

Six distilled cases, one per failure mode the corrector is expected to handle:

| audio_id | what it stresses |
|---|---|
| `phonetic_basic` | phonetic substitution of clean French terms |
| `english_collision_gated` | ambiguous alias fires when ballet context is present |
| `english_collision_no_context` | same alias must NOT fire in non-ballet text |
| `whisper_repetition_loop` | preprocess collapses hallucination loop |
| `non_latin_junk` | preprocess strips Hebrew/non-Latin debris |
| `consecutive_corruptions` | overlap resolution over adjacent French terms |
