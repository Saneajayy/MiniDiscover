"""Phase 4 acceptance script: evaluate query interpretation on 18 benchmark queries.

Measures exact-match pass rate for:
  1. Rule-based fallback (`rules_fallback`)
  2. Live Gemini LLM (`gemini-3.8-flash`) when `--live` is passed and GOOGLE_API_KEY is set.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.query import DEFAULT_GEMINI_MODEL, interpret_query
from tests.test_query import BENCHMARK_QUERIES


def evaluate(use_llm: bool, model_name: str) -> tuple[int, int]:
    label = f"Gemini ({model_name})" if use_llm else "Rule-based fallback"
    print(f"\n{'=' * 84}")
    print(f"EVALUATING QUERY INTERPRETER: {label} ({len(BENCHMARK_QUERIES)} queries)")
    print("=" * 84)

    passed = 0
    llm_used_count = 0
    for i, item in enumerate(BENCHMARK_QUERIES, 1):
        res = interpret_query(item["query"], use_llm=use_llm, model_name=model_name)
        if res["parser_used"].startswith("gemini:"):
            llm_used_count += 1

        got = {(c.finding, c.status, c.laterality) for c in res["constraints"]}
        expected = item["expected"]
        ok_constraints = got == expected
        ok_unsupported = (not item["expect_unsupported"]) or (
            len(res["unsupported_terms"]) > 0 or bool(res["free_text"])
        )
        ok_ft = True
        if "expect_free_text_contains" in item:
            ok_ft = item["expect_free_text_contains"] in res["free_text"].lower()

        ok = ok_constraints and ok_unsupported and ok_ft
        if ok:
            passed += 1
        mark = "PASS" if ok else "FAIL"
        print(f"[{i:02d}] {mark} | path={res['parser_used']} | q={item['query']!r}")
        if not ok:
            print(f"       expected={expected}")
            print(f"       got     ={got} | free_text={res['free_text']!r} | unsupported={res['unsupported_terms']}")
            if res["fallback_reason"]:
                print(f"       fallback_reason={res['fallback_reason']}")

    rate = passed / len(BENCHMARK_QUERIES) * 100.0
    print(f"\nResult ({label}): {passed}/{len(BENCHMARK_QUERIES)} passed ({rate:.1f}%)")
    if use_llm:
        print(f"Live Gemini path succeeded on {llm_used_count}/{len(BENCHMARK_QUERIES)} queries.")
    return passed, len(BENCHMARK_QUERIES)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 4 query interpreter.")
    parser.add_argument("--live", action="store_true", help="Also evaluate live Gemini API.")
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    args = parser.parse_args()

    evaluate(use_llm=False, model_name=args.model)
    if args.live:
        evaluate(use_llm=True, model_name=args.model)


if __name__ == "__main__":
    main()
