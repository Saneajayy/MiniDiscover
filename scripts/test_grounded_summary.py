"""Phase 5 smoke test: verify live Gemini grounded cohort summary & empty-cohort refusal."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cohort import generate_grounded_summary
from src.index import HybridRetriever
from src.query import interpret_query


def main() -> None:
    retriever = HybridRetriever()
    query = "right pleural effusion, no pneumothorax"
    parsed = interpret_query(query, use_llm=False)
    out = retriever.search(
        free_text=parsed["free_text"],
        constraints=parsed["constraints"],
        top_k=5,
    )
    print(f"Retrieved {out['total_matches']} matches (summarizing top {len(out['results'])})...\n")
    summary = generate_grounded_summary(query=query, results=out["results"], use_llm=True)
    print(f"Generator: {summary['generator_used']}")
    print(f"Grounded : {summary['grounded']} | Cited UIDs: {summary['cited_uids']} | Invalid: {summary['invalid_cited_uids']}")
    print("\nSummary:\n" + summary["summary"])

    print("\n--- Empty-cohort refusal check ---")
    refusal = generate_grounded_summary(query=query, results=[], use_llm=True)
    print(f"Generator: {refusal['generator_used']} | Grounded: {refusal['grounded']}")
    print("Message  :", refusal["summary"])


if __name__ == "__main__":
    main()
