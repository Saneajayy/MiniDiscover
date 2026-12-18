"""Phase 7 (Step 1): Generate a stratified, shuffled 80-report CSV for human hand-labelling.

Sampling strategy (fixed seed=42, documented for reproducibility):
- 60 keyword-matched reports (10 per finding across the 6 target findings) to
  stress-test negation, uncertainty, and affirmative detection:
    * ~5 reports per finding where a keyword matches WITHOUT simple negation cues
    * ~5 reports per finding where a keyword matches WITH simple negation cues
- 20 random normal-looking reports (no target finding keyword matched).
- Shuffled deterministically with seed=42 so the human labeller labels completely blind.
- All 6 label columns are STRICTLY BLANK (no model predictions or hints).

Allowed label values for each of the 6 finding columns:
  present | absent | uncertain | not_mentioned
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract import FINDING_PATTERNS, SUPPORTED_FINDINGS
from src.parsing import load_cleaned_studies

SEED = 42
_SIMPLE_NEG_RE = re.compile(r"\b(?:no|without|negative|absence|free of|clear of|resolved)\b", re.IGNORECASE)


def _has_finding_keyword(text: str, finding: str) -> bool:
    return any(p.search(text) for p in FINDING_PATTERNS[finding])


def _has_affirmative_sentence(study: dict, finding: str) -> bool:
    for s in study.get("sentences", []):
        t = s["text"]
        if _has_finding_keyword(t, finding) and not _SIMPLE_NEG_RE.search(t):
            return True
    return False


def _has_negated_sentence(study: dict, finding: str) -> bool:
    for s in study.get("sentences", []):
        t = s["text"]
        if _has_finding_keyword(t, finding) and _SIMPLE_NEG_RE.search(t):
            return True
    return False


def build_stratified_sample(
    studies: list[dict],
    per_finding: int = 10,
    normal_count: int = 20,
    seed: int = SEED,
) -> tuple[list[dict], dict[str, int]]:
    """Select ~80 unique studies (60 keyword-matched + 20 normal-looking) deterministically."""
    rng = random.Random(seed)
    eligible = [s for s in studies if s.get("has_report_text", False)]
    selected_uids: set[int] = set()
    selected: list[dict] = []
    stratum_counts: dict[str, int] = {}

    for finding in SUPPORTED_FINDINGS:
        aff_pool = [
            s for s in eligible
            if s["uid"] not in selected_uids and _has_affirmative_sentence(s, finding)
        ]
        neg_pool = [
            s for s in eligible
            if s["uid"] not in selected_uids and _has_negated_sentence(s, finding)
        ]
        rng.shuffle(aff_pool)
        rng.shuffle(neg_pool)

        half = per_finding // 2
        chosen: list[dict] = []
        for s in aff_pool:
            if len(chosen) >= half:
                break
            if s["uid"] not in selected_uids:
                selected_uids.add(s["uid"])
                chosen.append(s)

        for s in neg_pool:
            if len(chosen) >= per_finding:
                break
            if s["uid"] not in selected_uids:
                selected_uids.add(s["uid"])
                chosen.append(s)

        # Top up from remaining affirmative pool if negated pool was small (e.g. atelectasis)
        for s in aff_pool:
            if len(chosen) >= per_finding:
                break
            if s["uid"] not in selected_uids:
                selected_uids.add(s["uid"])
                chosen.append(s)

        selected.extend(chosen)
        stratum_counts[finding] = len(chosen)

    # 20 random normal-looking reports (no target finding keyword matched)
    normal_pool = [
        s for s in eligible
        if s["uid"] not in selected_uids
        and not any(_has_finding_keyword(s["clean_text"], f) for f in SUPPORTED_FINDINGS)
    ]
    rng.shuffle(normal_pool)
    normal_chosen = normal_pool[:normal_count]
    for s in normal_chosen:
        selected_uids.add(s["uid"])
    selected.extend(normal_chosen)
    stratum_counts["normal_looking"] = len(normal_chosen)

    # Shuffle final list so human labeller labels completely blind
    rng.shuffle(selected)
    return selected, stratum_counts


def write_blank_labelling_csv(studies: list[dict], output_path: Path) -> None:
    """Write blind labelling CSV with strictly empty columns for the 6 findings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "uid",
        "findings",
        "impression",
        "clean_text",
        *SUPPORTED_FINDINGS,
        "notes",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in studies:
            row = {
                "uid": s["uid"],
                "findings": s.get("findings", ""),
                "impression": s.get("impression", ""),
                "clean_text": s.get("clean_text", ""),
                "notes": "",
            }
            for finding in SUPPORTED_FINDINGS:
                row[finding] = ""
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create blind 80-report CSV for hand-labelling.")
    parser.add_argument("--input", type=Path, default=Path("data/cleaned_studies.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/eval_to_label.csv"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    studies = load_cleaned_studies(args.input)
    sample, counts = build_stratified_sample(studies, per_finding=10, normal_count=20, seed=args.seed)
    write_blank_labelling_csv(sample, args.output)

    print(f"Created blind labelling CSV: {args.output} ({len(sample)} unique studies, seed={args.seed})")
    print("Stratum breakdown (internal audit only — CSV is shuffled & blank):")
    for k, v in counts.items():
        print(f"  - {k:28s}: {v}")
    print("\nAllowed values for each finding column: present | absent | uncertain | not_mentioned")
    print("Save your completed file as: data/eval_labelled.csv")


if __name__ == "__main__":
    main()
