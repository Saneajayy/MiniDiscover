"""Phase 2 targeted spot-check script (seed=42) for Ajay's review before Phase 3.

Prints:
1. Study-level aggregated counts & conflict counts per finding.
2. All pneumothorax-present studies.
3. 20 random consolidation_or_pneumonia-present mentions.
4. 15 random atelectasis-uncertain mentions.
5. 15 random pulmonary_nodule_or_mass-uncertain mentions.
6. 20 random pleural_effusion-present mentions.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract import EXTRACTOR_VERSION, SUPPORTED_FINDINGS
from src.store import DEFAULT_DB_PATH, get_connection, get_study_finding_counts

SEED = 42


def print_mentions(
    conn,
    finding: str,
    status: str,
    limit: int | None,
    seed: int,
    title: str,
) -> None:
    rows = conn.execute(
        """
        SELECT uid, status, laterality, matched_term, evidence_sentence, is_past_mention
        FROM ai_findings
        WHERE finding = ? AND status = ?
        ORDER BY uid, id
        """,
        (finding, status),
    ).fetchall()

    rows = [dict(r) for r in rows]
    total = len(rows)
    if limit is not None and len(rows) > limit:
        rng = random.Random(seed)
        rows = rng.sample(rows, k=limit)

    print(f"\n{'=' * 88}")
    print(f"{title} (showing {len(rows)} of {total})")
    print("=" * 88)
    for i, r in enumerate(rows, 1):
        past = " [past]" if r["is_past_mention"] else ""
        print(
            f"[{i:02d}] uid={r['uid']} | lat={r['laterality']} | term={r['matched_term']!r}{past}"
        )
        print(f"     {r['evidence_sentence']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted spot-check of Phase 2 extractions.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    conn = get_connection(args.db)

    # 1. Study-level aggregation & conflicts per finding
    counts = get_study_finding_counts(conn)
    by_f: dict[str, dict[str, int]] = {f: {} for f in SUPPORTED_FINDINGS}
    contradict_present: dict[str, int] = {f: 0 for f in SUPPORTED_FINDINGS}
    for row in counts:
        by_f[row["finding"]][row["status"]] = int(row["study_count"])
        if row["status"] == "present":
            contradict_present[row["finding"]] = int(row["present_with_absent_count"] or 0)

    print("=" * 88)
    print(f"STUDY-LEVEL AGGREGATED COUNTS PER FINDING ({EXTRACTOR_VERSION})")
    print("=" * 88)
    print(
        f"{'Finding':28s} | {'Present':8s} | {'Absent':8s} | {'Uncertain':9s} | "
        f"{'Conflict':8s} | {'Present+Absent':14s}"
    )
    print("-" * 88)
    for f in SUPPORTED_FINDINGS:
        print(
            f"{f:28s} | {by_f[f].get('present', 0):8d} | {by_f[f].get('absent', 0):8d} | "
            f"{by_f[f].get('uncertain', 0):9d} | {by_f[f].get('conflict', 0):8d} | "
            f"{contradict_present[f]:14d}"
        )

    # 2. All pneumothorax-present studies (one representative evidence per study, or all mentions)
    ptx_studies = conn.execute(
        """
        SELECT sf.uid, sf.laterality, af.matched_term, af.evidence_sentence
        FROM study_findings sf
        JOIN ai_findings af ON af.uid = sf.uid AND af.finding = sf.finding
        WHERE sf.finding = 'pneumothorax' AND sf.status = 'present' AND af.status = 'present'
        ORDER BY sf.uid, af.id
        """
    ).fetchall()
    seen_ptx: dict[int, list[dict]] = {}
    for r in ptx_studies:
        seen_ptx.setdefault(int(r["uid"]), []).append(dict(r))

    print(f"\n{'=' * 88}")
    print(f"ALL PNEUMOTHORAX-PRESENT STUDIES ({len(seen_ptx)} studies)")
    print("=" * 88)
    for i, (uid, items) in enumerate(seen_ptx.items(), 1):
        print(f"[{i:02d}] uid={uid} | lat={items[0]['laterality']} | term={items[0]['matched_term']!r}")
        for it in items:
            print(f"     {it['evidence_sentence']}")

    # 3–6. Random samples per finding/status
    print_mentions(conn, "consolidation_or_pneumonia", "present", 20, args.seed + 1, "20 RANDOM CONSOLIDATION-PRESENT MENTIONS")
    print_mentions(conn, "atelectasis", "uncertain", 15, args.seed + 2, "15 RANDOM ATELECTASIS-UNCERTAIN MENTIONS")
    print_mentions(conn, "pulmonary_nodule_or_mass", "uncertain", 15, args.seed + 3, "15 RANDOM NODULE/MASS-UNCERTAIN MENTIONS")
    print_mentions(conn, "pleural_effusion", "present", 20, args.seed + 4, "20 RANDOM PLEURAL EFFUSION-PRESENT MENTIONS")

    conn.close()


if __name__ == "__main__":
    main()
