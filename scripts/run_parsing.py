"""Phase 1 CLI: Parse and clean Open-I reports + projections into data/cleaned_studies.jsonl."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly via `.venv/bin/python scripts/run_parsing.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parsing import parse_dataset, save_cleaned_studies


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and sentence-split Open-I reports.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cleaned_studies.jsonl"),
        help="Destination JSONL path for cleaned studies.",
    )
    args = parser.parse_args()

    records = parse_dataset(
        reports_csv=args.data_dir / "indiana_reports.csv",
        projections_csv=args.data_dir / "indiana_projections.csv",
    )
    save_cleaned_studies(records, args.output)

    n_total = len(records)
    n_with_text = sum(1 for r in records if r["has_report_text"])
    n_placeholder = n_total - n_with_text
    n_xxxx = sum(1 for r in records if r["has_xxxx"])
    n_frontal = sum(1 for r in records if r["default_projection"] == "Frontal")
    n_lateral_fallback = sum(1 for r in records if r["default_projection"] != "Frontal")
    total_sents = sum(r["num_sentences"] for r in records)

    print(f"Saved {n_total} cleaned studies to {args.output}")
    print(f"  - With findings/impression text : {n_with_text}")
    print(f"  - Missing both (placeholder)    : {n_placeholder}")
    print(f"  - Containing 'XXXX' tokens      : {n_xxxx}")
    print(f"  - Default thumbnail = Frontal   : {n_frontal}")
    print(f"  - Default thumbnail = Fallback  : {n_lateral_fallback}")
    print(f"  - Total sentences extracted     : {total_sents} (avg {total_sents / n_total:.2f}/study)")

    print("\nSample cleaned record (uid=2863):")
    sample = next((r for r in records if r["uid"] == 2863), records[0])
    print(f"  uid={sample['uid']} | default_image={sample['default_image']} ({sample['default_projection']})")
    print(f"  has_xxxx={sample['has_xxxx']} | num_sentences={sample['num_sentences']}")
    for s in sample["sentences"]:
        print(f"    [{s['sentence_idx']}] ({s['section']}) [{s['start']}:{s['end']}] {s['text']!r}")


if __name__ == "__main__":
    main()
