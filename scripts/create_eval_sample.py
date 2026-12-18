"""Phase 7 (Step 1): Generate a stratified, shuffled 80-report CSV for human hand-labelling,
programmatically excluding every UID ever seen during Phases 0-5 (spot-checks, unit tests,
audit samples, retrieval smoke tests, and rule tuning).

Sampling strategy (fixed seed=42, documented for reproducibility):
- Exclude all UIDs collected by `collect_excluded_uids()` (saved to results/eval_excluded_uids.json).
- 60 keyword-matched reports (10 per finding across the 6 target findings) to
  stress-test negation, uncertainty, and affirmative detection:
    * ~5 reports per finding where a keyword matches WITHOUT simple negation cues
    * ~5 reports per finding where a keyword matches WITH simple negation cues
- 20 random normal-looking reports (no target finding keyword matched).
- Shuffled deterministically with seed=42 so the human labeller labels completely blind.
- All 6 label columns are STRICTLY BLANK (no model predictions or hints).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract import FINDING_PATTERNS, SUPPORTED_FINDINGS
from src.parsing import load_cleaned_studies

SEED = 42
_SIMPLE_NEG_RE = re.compile(
    r"\b(?:no|without|negative|absence|free of|clear of|resolved)\b", re.IGNORECASE
)
_UID_REF_RE = re.compile(r"\buid\s*[=:]?\s*(\d+)\b", re.IGNORECASE)

# Explicit audit archive of UIDs printed during earlier interactive Phase 2-5
# checks (including the rules_v1.1 spot-check prior to v1.2, Phase 2 conflict
# inspection, Phase 3 12-query smoke tests, and Phase 5 summary smoke test).
_INTERACTIVE_SEEN_UIDS: set[int] = {
    # Phase 0 audit_data.py seed=42
    2863, 472, 302, 3767, 3191,
    # Phase 2 rules_v1.0 run_extraction.py --samples 15 (seed=42)
    3245, 565, 132, 1391, 1254, 1139, 703, 3744, 523, 3440, 3764, 2767, 448, 3006,
    # Phase 2 multi-status conflict inspection
    227, 401, 465, 194, 201, 612,
    # Phase 2 rules_v1.1 spot_check.py (all 5 lists)
    64, 91, 253, 1021, 1230, 1262, 1326, 1339, 1525, 1570, 1874, 2318, 2448, 2482,
    2616, 2827, 2831, 3085, 3170, 3369, 3378, 3891, 3945,
    188, 1909, 1012, 3056, 2414, 601, 2921, 3866, 3130, 145, 3312, 2756, 3786,
    2417, 3961, 3565, 2761, 2499, 1171,
    2752, 3666, 3882, 705, 1088, 2477, 1514, 2165, 233, 160, 586, 1003, 3611,
    2197, 2421,
    1436, 2071, 2615, 1329, 387, 1626, 1715, 9, 2599, 4, 498, 1534, 533, 1631,
    353, 2074, 177, 2972, 1243, 3116, 650, 2747, 153, 343, 3846, 1704, 267, 576, 2817,
    # Phase 3 test_10_queries.py & Phase 5 grounded summary top hits
    3090, 2348, 3382, 2208, 1013, 818, 3069, 220, 1608, 3140, 1906, 2577, 636,
    3104, 480, 3880, 1653, 3042, 1649, 1383, 3509,
    # Phase 2 rules_v1.2 run_extraction.py --samples 3
    3248, 567,
}


def collect_excluded_uids(root: Path = ROOT) -> tuple[set[int], dict[str, int]]:
    """Programmatically collect every UID appearing in tests, scripts, spot-checks,
    PROGRESS.md, Phase 0 audit samples, and earlier interactive exploration.
    """
    excluded: set[int] = set(_INTERACTIVE_SEEN_UIDS)
    source_counts: dict[str, int] = {"interactive_archive": len(_INTERACTIVE_SEEN_UIDS)}

    # 1. Scan unit tests, scripts, PROGRESS.md, and all spot-check result files
    scan_paths: list[Path] = []
    scan_paths.extend(sorted((root / "tests").glob("*.py")))
    scan_paths.extend(sorted((root / "scripts").glob("*.py")))
    scan_paths.extend(sorted((root / "results").glob("spot_check*.txt")))
    if (root / "PROGRESS.md").exists():
        scan_paths.append(root / "PROGRESS.md")

    scanned_uids: set[int] = set()
    for p in scan_paths:
        if p.name == "create_eval_sample.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in _UID_REF_RE.finditer(text):
            scanned_uids.add(int(m.group(1)))
    excluded.update(scanned_uids)
    source_counts["repo_files_and_spot_checks"] = len(scanned_uids)

    # 2. Programmatically include Phase 0 audit_data.py sample (seed=42)
    reports_csv = root / "data" / "indiana_reports.csv"
    if reports_csv.exists():
        df = pd.read_csv(reports_csv)
        audit_uids = {int(u) for u in df.sample(n=5, random_state=SEED)["uid"]}
        excluded.update(audit_uids)
        source_counts["phase0_audit_sample"] = len(audit_uids)

    return excluded, source_counts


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
    excluded_uids: set[int],
    per_finding: int = 10,
    normal_count: int = 20,
    seed: int = SEED,
) -> tuple[list[dict], dict[str, int]]:
    """Select 80 unseen studies (60 keyword-matched + 20 normal-looking) deterministically."""
    rng = random.Random(seed)
    eligible = [
        s
        for s in studies
        if s.get("has_report_text", False) and int(s["uid"]) not in excluded_uids
    ]
    selected_uids: set[int] = set()
    selected: list[dict] = []
    stratum_counts: dict[str, int] = {}

    for finding in SUPPORTED_FINDINGS:
        aff_pool = [
            s
            for s in eligible
            if s["uid"] not in selected_uids and _has_affirmative_sentence(s, finding)
        ]
        neg_pool = [
            s
            for s in eligible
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

        for s in aff_pool:
            if len(chosen) >= per_finding:
                break
            if s["uid"] not in selected_uids:
                selected_uids.add(s["uid"])
                chosen.append(s)

        selected.extend(chosen)
        stratum_counts[finding] = len(chosen)

    normal_pool = [
        s
        for s in eligible
        if s["uid"] not in selected_uids
        and not any(_has_finding_keyword(s["clean_text"], f) for f in SUPPORTED_FINDINGS)
    ]
    rng.shuffle(normal_pool)
    normal_chosen = normal_pool[:normal_count]
    for s in normal_chosen:
        selected_uids.add(s["uid"])
    selected.extend(normal_chosen)
    stratum_counts["normal_looking"] = len(normal_chosen)

    # Final defensive assertion: zero overlap with excluded_uids
    assert selected_uids.isdisjoint(excluded_uids), "Leakage detected in eval sample!"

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
    parser = argparse.ArgumentParser(description="Create leak-free blind 80-report CSV for hand-labelling.")
    parser.add_argument("--input", type=Path, default=Path("data/cleaned_studies.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/eval_to_label.csv"))
    parser.add_argument("--excluded-out", type=Path, default=Path("results/eval_excluded_uids.json"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    excluded_uids, source_counts = collect_excluded_uids(ROOT)
    args.excluded_out.parent.mkdir(parents=True, exist_ok=True)
    args.excluded_out.write_text(
        json.dumps(
            {
                "total_excluded": len(excluded_uids),
                "source_counts": source_counts,
                "excluded_uids": sorted(excluded_uids),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    studies = load_cleaned_studies(args.input)
    sample, counts = build_stratified_sample(
        studies,
        excluded_uids=excluded_uids,
        per_finding=10,
        normal_count=20,
        seed=args.seed,
    )
    write_blank_labelling_csv(sample, args.output)

    print(f"Total unique UIDs excluded (zero-leakage guard): {len(excluded_uids)}")
    print(f"Saved exclusion audit list to: {args.excluded_out}")
    print(f"Created leak-free blind CSV: {args.output} ({len(sample)} unique studies, seed={args.seed})")
    print("Stratum breakdown (internal audit only — CSV is shuffled & blank):")
    for k, v in counts.items():
        print(f"  - {k:28s}: {v}")


if __name__ == "__main__":
    main()
