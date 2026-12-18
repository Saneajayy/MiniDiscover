"""Phase 6 acceptance tests: human Accept/Reject writes to approved_labels
and NEVER alters ai_findings.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.extract import EXTRACTOR_VERSION
from src.store import (
    get_connection,
    get_latest_reviews_for_uids,
    get_recent_approved_labels,
    init_db,
    record_review_decision,
    replace_studies_and_ai_findings,
)


def _setup_temp_db(tmp_path: Path):
    db_path = tmp_path / "test_review.db"
    conn = get_connection(db_path)
    init_db(conn)

    studies = [
        {
            "uid": 101,
            "clean_text": "Findings: Small right pleural effusion. No pneumothorax.",
            "findings": "Small right pleural effusion. No pneumothorax.",
            "impression": "",
            "has_report_text": True,
            "has_xxxx": False,
            "default_image": "101_front.png",
            "default_projection": "Frontal",
            "thumbnail_rel_path": "data/images/images_normalized/101_front.png",
            "num_images": 1,
            "num_sentences": 2,
        }
    ]
    mentions = [
        {
            "uid": 101,
            "finding": "pleural_effusion",
            "status": "present",
            "laterality": "right",
            "evidence_sentence": "Small right pleural effusion.",
            "section": "findings",
            "matched_term": "pleural effusion",
            "span_start": 22,
            "span_end": 38,
            "is_template_normal": False,
            "is_past_mention": False,
            "extractor_version": EXTRACTOR_VERSION,
        },
        {
            "uid": 101,
            "finding": "pneumothorax",
            "status": "absent",
            "laterality": "unspecified",
            "evidence_sentence": "No pneumothorax.",
            "section": "findings",
            "matched_term": "pneumothorax",
            "span_start": 43,
            "span_end": 55,
            "is_template_normal": False,
            "is_past_mention": False,
            "extractor_version": EXTRACTOR_VERSION,
        },
    ]
    replace_studies_and_ai_findings(conn, studies, mentions)
    return conn


def test_accept_and_reject_do_not_alter_ai_findings(tmp_path: Path) -> None:
    conn = _setup_temp_db(tmp_path)
    try:
        # Snapshot every column of every row in ai_findings BEFORE any human review
        before_ai = [
            dict(r)
            for r in conn.execute("SELECT * FROM ai_findings ORDER BY id").fetchall()
        ]
        assert len(before_ai) == 2
        effusion_id = before_ai[0]["id"]
        ptx_id = before_ai[1]["id"]

        # Accept effusion, reject pneumothorax, then re-review pneumothorax as accepted
        r1 = record_review_decision(conn, effusion_id, "accepted", "Ajay Kumar", "Clear evidence")
        r2 = record_review_decision(conn, ptx_id, "rejected", "Ajay Kumar", "Testing reject")
        r3 = record_review_decision(conn, ptx_id, "accepted", "Dr. Reviewer", "Actually correct")
        assert r1 < r2 < r3

        # Snapshot ai_findings AFTER all reviews -> must be 100% identical
        after_ai = [
            dict(r)
            for r in conn.execute("SELECT * FROM ai_findings ORDER BY id").fetchall()
        ]
        assert after_ai == before_ai

        # approved_labels holds all 3 timestamped audit entries separately
        log = get_recent_approved_labels(conn, limit=10)
        assert len(log) == 3
        assert log[0]["reviewer_name"] == "Dr. Reviewer"
        assert log[0]["decision"] == "accepted"
        assert log[0]["reviewed_at"]

        # Latest review lookup returns the most recent decision per ai_finding_id
        latest = get_latest_reviews_for_uids(conn, [101])
        assert latest[effusion_id]["decision"] == "accepted"
        assert latest[effusion_id]["reviewer_name"] == "Ajay Kumar"
        assert latest[ptx_id]["decision"] == "accepted"
        assert latest[ptx_id]["reviewer_name"] == "Dr. Reviewer"
    finally:
        conn.close()


def test_review_validation_guards(tmp_path: Path) -> None:
    conn = _setup_temp_db(tmp_path)
    try:
        with pytest.raises(ValueError, match="Invalid decision"):
            record_review_decision(conn, 1, "maybe", "Ajay")
        with pytest.raises(ValueError, match="does not exist"):
            record_review_decision(conn, 999999, "accepted", "Ajay")
    finally:
        conn.close()
