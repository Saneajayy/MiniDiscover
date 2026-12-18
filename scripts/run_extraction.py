"""Phase 2 CLI: Run rule-based finding extraction, populate SQLite, and print summary + samples."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract import SUPPORTED_FINDINGS, extract_findings_for_study
from src.parsing import load_cleaned_studies
from src.store import (
    DEFAULT_DB_PATH,
    get_connection,
    get_finding_status_counts,
    init_db,
    replace_studies_and_ai_findings,
)

SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract structured findings into SQLite.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/cleaned_studies.jsonl"),
        help="Path to Phase 1 cleaned studies JSONL.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Destination SQLite database path.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=15,
        help="Number of random extractions to print for spot-checking.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    studies = load_cleaned_studies(args.input)
    all_mentions: list[dict] = []
    for study in studies:
        all_mentions.extend(extract_findings_for_study(study))

    conn = get_connection(args.db)
    init_db(conn)
    replace_studies_and_ai_findings(conn, studies, all_mentions)

    print(f"Populated {args.db}: {len(studies)} studies, {len(all_mentions)} total AI finding mentions.")

    counts = get_finding_status_counts(conn)
    by_finding: dict[str, dict[str, tuple[int, int]]] = {f: {} for f in SUPPORTED_FINDINGS}
    for row in counts:
        by_finding[row["finding"]][row["status"]] = (row["mention_count"], row["study_count"])

    print("\nCounts per finding — mentions (unique studies):")
    print(f"{'Finding':30s} | {'Present':15s} | {'Absent':15s} | {'Uncertain':15s}")
    print("-" * 84)
    for finding in SUPPORTED_FINDINGS:
        p_m, p_s = by_finding[finding].get("present", (0, 0))
        a_m, a_s = by_finding[finding].get("absent", (0, 0))
        u_m, u_s = by_finding[finding].get("uncertain", (0, 0))
        print(
            f"{finding:30s} | {f'{p_m} ({p_s})':15s} | {f'{a_m} ({a_s})':15s} | {f'{u_m} ({u_s})':15s}"
        )

    n_template = sum(1 for m in all_mentions if m["is_template_normal"])
    n_past = sum(1 for m in all_mentions if m["is_past_mention"])
    print(f"\nTemplate-normal mentions: {n_template} | Past/temporal mentions: {n_past}")

    # Print stratified random spot-check sample (mix of present, absent, uncertain)
    rng = random.Random(args.seed)
    sample = rng.sample(all_mentions, k=min(args.samples, len(all_mentions)))
    print(f"\n{len(sample)} RANDOM EXTRACTIONS FOR SPOT-CHECKING (seed={args.seed}):")
    print("=" * 84)
    for i, m in enumerate(sample, 1):
        flags = []
        if m["is_template_normal"]:
            flags.append("template_normal")
        if m["is_past_mention"]:
            flags.append("past_mention")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        print(
            f"[{i:02d}] uid={m['uid']} | {m['finding']} | status={m['status']} | "
            f"lat={m['laterality']} | term={m['matched_term']!r}{flag_str}"
        )
        print(f"     evidence: {m['evidence_sentence']}")

    conn.close()


if __name__ == "__main__":
    main()
