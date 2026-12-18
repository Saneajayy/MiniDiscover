"""Phase 3 tests: RRF fusion, structured SQLite filtering, rule query parsing, and index smoke test."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.index import (
    DEFAULT_INDEX_DIR,
    HybridRetriever,
    StructuredConstraint,
    filter_uids_by_constraints,
    reciprocal_rank_fusion,
)
from src.query import parse_query_rules
from src.store import DEFAULT_DB_PATH, get_connection


def test_rrf_combines_rankings_and_rewards_top_consensus() -> None:
    bm25 = [10, 20, 30]
    dense = [20, 10, 40]
    scores = reciprocal_rank_fusion(bm25, dense, k=60)
    assert scores[10] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[20] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[10] > scores[30]
    assert scores[20] > scores[40]


def test_rule_query_parser_handles_negation_and_laterality() -> None:
    parsed = parse_query_rules("right pleural effusion, no pneumothorax")
    cs = {(c.finding, c.status, c.laterality) for c in parsed["constraints"]}
    assert ("pleural_effusion", "present", "right") in cs
    assert ("pneumothorax", "absent", None) in cs
    assert parsed["free_text"] == ""


def test_rule_query_parser_keeps_unsupported_terms_in_free_text() -> None:
    parsed = parse_query_rules("emphysema with cardiomegaly")
    cs = {(c.finding, c.status, c.laterality) for c in parsed["constraints"]}
    assert ("cardiomegaly", "present", None) in cs
    assert "emphysema" in parsed["free_text"].lower()


@pytest.mark.skipif(not DEFAULT_DB_PATH.exists(), reason="Run Phase 2 first")
def test_structured_filter_right_effusion_no_pneumothorax() -> None:
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        all_uids = [r["uid"] for r in conn.execute("SELECT uid FROM studies").fetchall()]
        constraints = [
            StructuredConstraint("pleural_effusion", "present", "right"),
            StructuredConstraint("pneumothorax", "absent", None),
        ]
        matched = filter_uids_by_constraints(conn, constraints, all_uids)
        assert len(matched) > 0
        # Verify every matched uid truly satisfies both constraints in SQLite
        for uid in list(matched)[:20]:
            rows = {
                r["finding"]: (r["status"], r["laterality"])
                for r in conn.execute(
                    "SELECT finding, status, laterality FROM study_findings WHERE uid = ?",
                    (uid,),
                ).fetchall()
            }
            assert rows["pleural_effusion"][0] == "present"
            assert rows["pleural_effusion"][1] in ("right", "bilateral")
            assert rows["pneumothorax"][0] == "absent"
    finally:
        conn.close()


@pytest.mark.skipif(
    not (DEFAULT_INDEX_DIR / "studies.faiss").exists(),
    reason="Run scripts/build_index.py first",
)
def test_hybrid_retriever_returns_expected_fields() -> None:
    retriever = HybridRetriever(index_dir=DEFAULT_INDEX_DIR, db_path=DEFAULT_DB_PATH)
    parsed = parse_query_rules("right pleural effusion, no pneumothorax")
    out = retriever.search(
        free_text=parsed["free_text"],
        constraints=parsed["constraints"],
        top_k=5,
    )
    assert out["total_matches"] > 0
    assert "keyword_match_count" in out and out["keyword_match_count"] >= 0
    assert 1 <= len(out["results"]) <= 5
    first = out["results"][0]
    for key in ("uid", "score", "matched_evidence", "structured_findings", "thumbnail_path"):
        assert key in first
    assert len(first["matched_evidence"]) >= 1
