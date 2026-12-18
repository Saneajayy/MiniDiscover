"""Phase 1 unit & dataset integration tests for src/parsing.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.parsing import (
    NO_TEXT_PLACEHOLDER,
    build_clean_text,
    load_cleaned_studies,
    select_default_image,
    split_sentences_with_offsets,
)

CLEANED_PATH = Path(__file__).resolve().parent.parent / "data" / "cleaned_studies.jsonl"


def test_double_periods_and_missing_final_period_offsets() -> None:
    findings = (
        "The lungs are clear bilaterally. Specifically, no evidence of focal "
        "consolidation, pneumothorax, or pleural effusion.. Heart size is normal"
    )
    impression = "No acute findings"
    clean_text, sections = build_clean_text(findings, impression)
    sents = split_sentences_with_offsets(clean_text, sections)

    assert [s["text"] for s in sents] == [
        "The lungs are clear bilaterally.",
        "Specifically, no evidence of focal consolidation, pneumothorax, or pleural effusion..",
        "Heart size is normal",
        "No acute findings",
    ]
    for s in sents:
        assert clean_text[s["start"] : s["end"]] == s["text"]


def test_numbered_list_and_decimals_not_falsely_split() -> None:
    impression = (
        "1. Stable 1.5 cm right upper lobe nodule. "
        "2. No pleural effusion or pneumothorax. "
        "3. Heart size vs. prior is unchanged."
    )
    clean_text, sections = build_clean_text("", impression)
    sents = split_sentences_with_offsets(clean_text, sections)

    assert [s["text"] for s in sents] == [
        "1. Stable 1.5 cm right upper lobe nodule.",
        "2. No pleural effusion or pneumothorax.",
        "3. Heart size vs. prior is unchanged.",
    ]
    for s in sents:
        assert clean_text[s["start"] : s["end"]] == s["text"]


def test_empty_findings_and_impression_uses_placeholder() -> None:
    clean_text, sections = build_clean_text("", "")
    sents = split_sentences_with_offsets(clean_text, sections)

    assert clean_text == NO_TEXT_PLACEHOLDER
    assert len(sents) == 1
    assert sents[0]["section"] == "none"
    assert clean_text[sents[0]["start"] : sents[0]["end"]] == NO_TEXT_PLACEHOLDER


def test_select_default_image_prefers_frontal() -> None:
    rows = [
        {"filename": "b_lat.png", "projection": "Lateral"},
        {"filename": "c_front.png", "projection": "Frontal"},
        {"filename": "a_front.png", "projection": "Frontal"},
    ]
    fname, proj = select_default_image(rows)
    assert fname == "a_front.png"
    assert proj == "Frontal"

    # Fallback when only Lateral exists
    fname2, proj2 = select_default_image([{"filename": "only_lat.png", "projection": "Lateral"}])
    assert fname2 == "only_lat.png"
    assert proj2 == "Lateral"


@pytest.mark.skipif(not CLEANED_PATH.exists(), reason="Run scripts/run_parsing.py first")
def test_all_cleaned_studies_have_text_and_offset_correct_sentences() -> None:
    records = load_cleaned_studies(CLEANED_PATH)
    assert len(records) == 3851

    seen_uids: set[int] = set()
    for rec in records:
        uid = rec["uid"]
        assert uid not in seen_uids
        seen_uids.add(uid)

        clean_text = rec["clean_text"]
        assert isinstance(clean_text, str) and len(clean_text) > 0

        sentences = rec["sentences"]
        assert isinstance(sentences, list) and len(sentences) >= 1
        assert rec["num_sentences"] == len(sentences)

        prev_end = -1
        for i, sent in enumerate(sentences):
            assert sent["sentence_idx"] == i
            start, end = sent["start"], sent["end"]
            assert 0 <= start < end <= len(clean_text)
            assert start >= prev_end
            assert clean_text[start:end] == sent["text"]
            assert sent["text"].strip() == sent["text"]
            prev_end = end

        # Every study should have at least one mapped image filename
        assert rec["default_image"] is not None
        assert rec["num_images"] >= 1
