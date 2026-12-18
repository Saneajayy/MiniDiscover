"""Phase 3 acceptance helper: run 12 diverse queries (including negation) and summarize results."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.index import HybridRetriever
from src.query import parse_query_rules

TEST_QUERIES = [
    "right pleural effusion, no pneumothorax",
    "bilateral pleural effusion without cardiomegaly",
    "pneumothorax",
    "left pneumothorax",
    "cardiomegaly, no pleural effusion, no consolidation",
    "right lower lobe pneumonia",
    "pulmonary nodule, no pneumothorax",
    "possible atelectasis",
    "atelectasis without pleural effusion",
    "no pleural effusion, no pneumothorax, no consolidation",
    "emphysema with cardiomegaly",
    "pacemaker or sternotomy wires",
]


def main() -> None:
    retriever = HybridRetriever()
    for i, q in enumerate(TEST_QUERIES, 1):
        parsed = parse_query_rules(q)
        out = retriever.search(
            free_text=parsed["free_text"],
            constraints=parsed["constraints"],
            top_k=3,
        )
        c_str = ", ".join(
            f"{c.finding}={c.status}" + (f"({c.laterality})" if c.laterality else "")
            for c in parsed["constraints"]
        ) or "(free-text only)"
        print(f"\n[{i:02d}] QUERY: {q!r}")
        print(f"     parsed : {c_str} | free_text={parsed['free_text']!r}")
        print(f"     matches: {out['total_matches']}")
        for r in out["results"][:2]:
            ev = r["matched_evidence"][0]["highlighted"] if r["matched_evidence"] else ""
            print(f"       -> uid={r['uid']} (rrf={r['score']:.5f}): {ev}")


if __name__ == "__main__":
    main()
