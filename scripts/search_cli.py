"""Phase 3 CLI: Run hybrid retrieval + structured SQLite filters and print top-K with evidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.index import DEFAULT_INDEX_DIR, HybridRetriever, StructuredConstraint
from src.query import parse_query_rules
from src.store import DEFAULT_DB_PATH


def parse_cli_filter(spec: str) -> StructuredConstraint:
    """Parse --filter finding:status[:laterality] into StructuredConstraint."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) < 2 or len(parts) > 3:
        raise ValueError(f"Invalid filter spec {spec!r}; use finding:status[:laterality]")
    finding, status = parts[0], parts[1]
    laterality = parts[2] if len(parts) == 3 and parts[2] else None
    c = StructuredConstraint(finding=finding, status=status, laterality=laterality)
    c.validate()
    return c


def main() -> None:
    parser = argparse.ArgumentParser(description="Search chest X-ray reports via hybrid RRF + filters.")
    parser.add_argument("query", nargs="?", default="", help="Plain-English query string.")
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Explicit structured filter finding:status[:laterality] (repeatable).",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    if args.filter:
        constraints = [parse_cli_filter(f) for f in args.filter]
        free_text = args.query
        parser_used = "explicit_cli_filters"
    else:
        parsed = parse_query_rules(args.query)
        constraints = parsed["constraints"]
        free_text = parsed["free_text"]
        parser_used = parsed["parser_used"]

    retriever = HybridRetriever(index_dir=args.index_dir, db_path=args.db)
    out = retriever.search(free_text=free_text, constraints=constraints, top_k=args.top_k)

    print(f"Query          : {args.query!r}")
    print(f"Parser         : {parser_used}")
    print(
        "Constraints    : "
        + (
            ", ".join(
                f"{c.finding}={c.status}" + (f" ({c.laterality})" if c.laterality else "")
                for c in constraints
            )
            if constraints
            else "(none — free-text only)"
        )
    )
    print(f"Free-text part : {free_text!r}")
    print(f"Total matches  : {out['total_matches']} (showing top {len(out['results'])})")
    print("=" * 88)

    for rank, r in enumerate(out["results"], start=1):
        sf_str = ", ".join(
            f"{sf['finding']}={sf['status']}"
            + (f"({sf['laterality']})" if sf["laterality"] != "unspecified" else "")
            for sf in r["structured_findings"]
        )
        print(
            f"[{rank:02d}] uid={r['uid']} | rrf={r['score']:.5f} "
            f"(bm25=#{r['bm25_rank']}, dense=#{r['dense_rank']}, cos={r['dense_score']:.3f}) "
            f"| thumb={r['thumbnail_path']}"
        )
        print(f"     findings: {sf_str or '(none)'}")
        for ev in r["matched_evidence"][:2]:
            print(f"     evidence: {ev['highlighted']}")


if __name__ == "__main__":
    main()
