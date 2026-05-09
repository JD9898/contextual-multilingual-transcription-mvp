"""Run the corrector across data/evaluation_cases.json and print a metrics table.

Usage (from `mvp/`):
    python -m scripts.evaluate_dataset
    python -m scripts.evaluate_dataset --cases data/evaluation_cases.json
    python -m scripts.evaluate_dataset --cases data/evaluation_cases.json --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


# Allow running from `mvp/` without installing the package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.corrector import correct  # noqa: E402
from app.glossary import Glossary  # noqa: E402
from app.metrics import compute_metrics  # noqa: E402


def _format_table(rows: list[dict]) -> str:
    headers = [
        "audio_id",
        "wer_before",
        "wer_after",
        "Δwer",
        "term_recall_before",
        "term_recall_after",
        "term_precision_after",
        "n_corrections",
    ]
    widths = {h: len(h) for h in headers}
    for r in rows:
        for h in headers:
            widths[h] = max(widths[h], len(str(r.get(h, ""))))

    def fmt_row(values: dict) -> str:
        return "  ".join(str(values.get(h, "")).ljust(widths[h]) for h in headers)

    lines = [fmt_row({h: h for h in headers}), "  ".join("-" * widths[h] for h in headers)]
    for r in rows:
        lines.append(fmt_row(r))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        default=str(_REPO_ROOT / "data" / "evaluation_cases.json"),
        help="Path to evaluation cases JSON.",
    )
    parser.add_argument(
        "--glossary",
        default=str(_REPO_ROOT / "data" / "ballet_terms.json"),
        help="Path to ballet glossary JSON.",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional path to write the full per-case results as JSON.",
    )
    args = parser.parse_args()

    glossary = Glossary.load(args.glossary)
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))

    rows: list[dict] = []
    full_results: list[dict] = []

    for case in cases:
        result = correct(
            raw_asr=case["raw_asr"],
            glossary=glossary,
            domain_terms=case.get("domain_terms"),
        )
        if "ground_truth" in case and case["ground_truth"]:
            m = compute_metrics(
                raw_asr=case["raw_asr"],
                corrected=result.corrected,
                ground_truth=case["ground_truth"],
                domain_terms=case.get("domain_terms", []),
            )
            n_corr = sum(1 for s in result.suggested_corrections if s.accepted)
            rows.append(
                {
                    "audio_id": case.get("audio_id", "?"),
                    "wer_before": f"{m.wer_before:.3f}",
                    "wer_after": f"{m.wer_after:.3f}",
                    "Δwer": f"{m.wer_after - m.wer_before:+.3f}",
                    "term_recall_before": f"{m.term_recall_before:.2f}",
                    "term_recall_after": f"{m.term_recall_after:.2f}",
                    "term_precision_after": f"{m.term_precision_after:.2f}",
                    "n_corrections": n_corr,
                }
            )
            full_results.append(
                {
                    "audio_id": case.get("audio_id"),
                    "raw_asr": case["raw_asr"],
                    "ground_truth": case["ground_truth"],
                    "corrected": result.corrected,
                    "metrics": {
                        "wer_before": m.wer_before,
                        "wer_after": m.wer_after,
                        "term_recall_before": m.term_recall_before,
                        "term_recall_after": m.term_recall_after,
                        "term_precision_after": m.term_precision_after,
                        "per_term": [asdict(p) for p in m.per_term],
                    },
                    "extracted_terms": [asdict(t) for t in result.extracted_terms],
                    "uncertain_phrases": [asdict(u) for u in result.uncertain_phrases],
                    "suggested_corrections": [asdict(s) for s in result.suggested_corrections],
                    "notes": result.notes,
                }
            )

    print(_format_table(rows))

    if rows:
        avg_before = sum(float(r["wer_before"]) for r in rows) / len(rows)
        avg_after = sum(float(r["wer_after"]) for r in rows) / len(rows)
        avg_recall_before = sum(float(r["term_recall_before"]) for r in rows) / len(rows)
        avg_recall_after = sum(float(r["term_recall_after"]) for r in rows) / len(rows)
        print()
        print(
            f"avg WER: {avg_before:.3f} -> {avg_after:.3f} "
            f"(Δ {avg_after - avg_before:+.3f}); "
            f"avg term recall: {avg_recall_before:.2f} -> {avg_recall_after:.2f}"
        )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(full_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote per-case results to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
