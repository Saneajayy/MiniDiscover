"""Phase 7 unit tests for blind sample generation and evaluation metrics."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from src.eval import (
    build_negation_disagreement_table,
    compute_metrics_table,
    normalize_human_label,
)
from src.extract import SUPPORTED_FINDINGS

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "eval_to_label.csv"
EXCLUDED_JSON = Path(__file__).resolve().parent.parent / "results" / "eval_excluded_uids.json"


def test_normalize_human_label_handles_variants_and_rejects_invalid() -> None:
    assert normalize_human_label("Present ") == "present"
    assert normalize_human_label("not mentioned") == "not_mentioned"
    assert normalize_human_label("NM") == "not_mentioned"
    assert normalize_human_label("absent") == "absent"
    assert normalize_human_label("uncertain") == "uncertain"
    with pytest.raises(ValueError):
        normalize_human_label("")
    with pytest.raises(ValueError):
        normalize_human_label("maybe_yes")


def test_compute_metrics_and_negation_disagreements() -> None:
    gold_df = pd.DataFrame(
        [
            {
                "uid": 1,
                "pleural_effusion": "present",
                "pneumothorax": "absent",
                "cardiomegaly": "not_mentioned",
                "consolidation_or_pneumonia": "not_mentioned",
                "pulmonary_nodule_or_mass": "not_mentioned",
                "atelectasis": "not_mentioned",
            },
            {
                "uid": 2,
                "pleural_effusion": "absent",
                "pneumothorax": "absent",
                "cardiomegaly": "not_mentioned",
                "consolidation_or_pneumonia": "not_mentioned",
                "pulmonary_nodule_or_mass": "not_mentioned",
                "atelectasis": "not_mentioned",
            },
        ]
    )
    naive = {
        1: {f: ("present" if f in ("pleural_effusion", "pneumothorax") else "not_mentioned") for f in SUPPORTED_FINDINGS},
        2: {f: ("present" if f in ("pleural_effusion", "pneumothorax") else "not_mentioned") for f in SUPPORTED_FINDINGS},
    }
    rules = {
        1: {f: ("present" if f == "pleural_effusion" else ("absent" if f == "pneumothorax" else "not_mentioned")) for f in SUPPORTED_FINDINGS},
        2: {f: ("absent" if f in ("pleural_effusion", "pneumothorax") else "not_mentioned") for f in SUPPORTED_FINDINGS},
    }
    metrics = compute_metrics_table(gold_df, {"naive": naive, "rules": rules})
    rules_micro = metrics[(metrics["method"] == "rules") & (metrics["finding"] == "MICRO_AVG")].iloc[0]
    naive_micro = metrics[(metrics["method"] == "naive") & (metrics["finding"] == "MICRO_AVG")].iloc[0]
    assert rules_micro["f1"] == 1.0
    assert naive_micro["precision"] < rules_micro["precision"]

    studies_by_uid = {
        1: {"clean_text": "Right pleural effusion. No pneumothorax."},
        2: {"clean_text": "No pleural effusion or pneumothorax."},
    }
    dis = build_negation_disagreement_table(gold_df, studies_by_uid, {"naive": naive, "rules": rules})
    assert len(dis) == 3  # uid=1 ptx, uid=2 effusion, uid=2 ptx


@pytest.mark.skipif(not SAMPLE_CSV.exists(), reason="Run scripts/create_eval_sample.py first")
def test_blind_labelling_csv_has_80_unique_studies_and_blank_labels() -> None:
    import json

    with SAMPLE_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 80
    uids = [int(r["uid"]) for r in rows]
    assert len(set(uids)) == 80
    for r in rows:
        for finding in SUPPORTED_FINDINGS:
            assert r[finding] == "", f"Expected blank label for uid={r['uid']} finding={finding}"

    if EXCLUDED_JSON.exists():
        excluded = set(json.loads(EXCLUDED_JSON.read_text(encoding="utf-8"))["excluded_uids"])
        overlap = set(uids) & excluded
        assert not overlap, f"Eval CSV overlaps with excluded/seen UIDs: {sorted(overlap)}"
