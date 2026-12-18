"""Phase 4 unit & benchmark tests for src/query.py (schema validation, fallback, 18 queries)."""

from __future__ import annotations

import json

import pytest

from src.index import StructuredConstraint
from src.query import interpret_query, parse_query_rules, validate_llm_json

# 18 benchmark queries with expected structured constraints & unsupported-term checks
BENCHMARK_QUERIES: list[dict] = [
    {
        "query": "right pleural effusion, no pneumothorax",
        "expected": {
            ("pleural_effusion", "present", "right"),
            ("pneumothorax", "absent", None),
        },
        "expect_unsupported": False,
    },
    {
        "query": "bilateral pleural effusion without cardiomegaly",
        "expected": {
            ("pleural_effusion", "present", "bilateral"),
            ("cardiomegaly", "absent", None),
        },
        "expect_unsupported": False,
    },
    {
        "query": "left pneumothorax",
        "expected": {("pneumothorax", "present", "left")},
        "expect_unsupported": False,
    },
    {
        "query": "collapsed lung without pleural fluid",
        "expected": {
            ("pneumothorax", "present", None),
            ("pleural_effusion", "absent", None),
        },
        "expect_unsupported": False,
    },
    {
        "query": "enlarged heart, no pleural effusion, no consolidation",
        "expected": {
            ("cardiomegaly", "present", None),
            ("pleural_effusion", "absent", None),
            ("consolidation_or_pneumonia", "absent", None),
        },
        "expect_unsupported": False,
    },
    {
        "query": "right lower lobe pneumonia",
        "expected": {("consolidation_or_pneumonia", "present", "right")},
        "expect_unsupported": False,
        "expect_free_text_contains": "lower lobe",
    },
    {
        "query": "left upper lobe pulmonary nodule, no pneumothorax",
        "expected": {
            ("pulmonary_nodule_or_mass", "present", "left"),
            ("pneumothorax", "absent", None),
        },
        "expect_unsupported": False,
        "expect_free_text_contains": "upper lobe",
    },
    {
        "query": "possible atelectasis",
        "expected": {("atelectasis", "uncertain", None)},
        "expect_unsupported": False,
    },
    {
        "query": "questionable right pleural effusion",
        "expected": {("pleural_effusion", "uncertain", "right")},
        "expect_unsupported": False,
    },
    {
        "query": "atelectasis without pleural effusion",
        "expected": {
            ("atelectasis", "present", None),
            ("pleural_effusion", "absent", None),
        },
        "expect_unsupported": False,
    },
    {
        "query": "no pleural effusion, no pneumothorax, no consolidation",
        "expected": {
            ("pleural_effusion", "absent", None),
            ("pneumothorax", "absent", None),
            ("consolidation_or_pneumonia", "absent", None),
        },
        "expect_unsupported": False,
    },
    {
        "query": "emphysema with cardiomegaly",
        "expected": {("cardiomegaly", "present", None)},
        "expect_unsupported": True,
        "expect_free_text_contains": "emphysema",
    },
    {
        "query": "pacemaker or sternotomy wires",
        "expected": set(),
        "expect_unsupported": True,
        "expect_free_text_contains": "pacemaker",
    },
    {
        "query": "pulmonary edema and bilateral pleural effusion",
        "expected": {("pleural_effusion", "present", "bilateral")},
        "expect_unsupported": True,
        "expect_free_text_contains": "edema",
    },
    {
        "query": "rib fracture, no pneumothorax",
        "expected": {("pneumothorax", "absent", None)},
        "expect_unsupported": True,
        "expect_free_text_contains": "rib fracture",
    },
    {
        "query": "any mention of pneumothorax",
        "expected": {("pneumothorax", "either", None)},
        "expect_unsupported": False,
    },
    {
        "query": "left lung mass without effusion",
        "expected": {
            ("pulmonary_nodule_or_mass", "present", "left"),
            ("pleural_effusion", "absent", None),
        },
        "expect_unsupported": False,
    },
    {
        "query": "bibasilar atelectasis and right consolidation",
        "expected": {
            ("atelectasis", "present", "bilateral"),
            ("consolidation_or_pneumonia", "present", "right"),
        },
        "expect_unsupported": False,
    },
]


def test_validate_llm_json_accepts_valid_payload() -> None:
    payload = json.dumps(
        {
            "constraints": [
                {"finding": "pleural_effusion", "status": "present", "laterality": "right"},
                {"finding": "pneumothorax", "status": "absent", "laterality": None},
            ],
            "free_text": "",
            "unsupported_terms": [],
        }
    )
    parsed = validate_llm_json(payload)
    assert len(parsed.constraints) == 2
    assert parsed.constraints[0].finding == "pleural_effusion"


def test_validate_llm_json_rejects_invented_finding() -> None:
    bad_payload = json.dumps(
        {
            "constraints": [
                {"finding": "emphysema", "status": "present", "laterality": None}
            ],
            "free_text": "",
            "unsupported_terms": [],
        }
    )
    with pytest.raises(ValueError, match="Schema validation failed"):
        validate_llm_json(bad_payload)


def test_validate_llm_json_rejects_malformed_json() -> None:
    with pytest.raises(ValueError, match="Malformed JSON"):
        validate_llm_json("{not valid json")


def test_interpret_query_falls_back_cleanly_when_no_api_key() -> None:
    res = interpret_query(
        "right pleural effusion, no pneumothorax", use_llm=True, api_key=""
    )
    assert res["parser_used"] == "rules_fallback"
    assert res["fallback_reason"] is not None
    cs = {(c.finding, c.status, c.laterality) for c in res["constraints"]}
    assert cs == {
        ("pleural_effusion", "present", "right"),
        ("pneumothorax", "absent", None),
    }


def test_rule_fallback_passes_all_18_benchmark_queries() -> None:
    passed = 0
    for item in BENCHMARK_QUERIES:
        res = parse_query_rules(item["query"])
        got = {(c.finding, c.status, c.laterality) for c in res["constraints"]}
        ok = got == item["expected"]
        if item["expect_unsupported"]:
            ok = ok and len(res["unsupported_terms"]) > 0
        if "expect_free_text_contains" in item:
            ok = ok and item["expect_free_text_contains"] in res["free_text"].lower()
        if ok:
            passed += 1
    assert passed == len(BENCHMARK_QUERIES)
