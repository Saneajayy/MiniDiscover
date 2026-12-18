"""Phase 5 unit & integration tests for src/cohort.py."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from src.cohort import (
    format_highlighted_html,
    generate_grounded_summary,
    load_thumbnail_bytes,
)

ZIP_PATH = Path(__file__).resolve().parent.parent / "data" / "images.zip"


def test_format_highlighted_html_escapes_and_marks_spans() -> None:
    sent = "Small <right> pleural effusion."
    # Span for "pleural effusion" -> indices 14..30
    out = format_highlighted_html(sent, [(14, 30)])
    assert "&lt;right&gt;" in out
    assert "<mark" in out and ">pleural effusion</mark>" in out


def test_grounded_summary_refuses_when_empty() -> None:
    out = generate_grounded_summary(
        query="left pneumothorax with cardiomegaly",
        results=[],
        use_llm=True,  # Must still refuse without calling LLM
    )
    assert out["grounded"] is False
    assert out["generator_used"] == "refusal_empty_cohort"
    assert out["source_uids"] == []
    assert "refusing" in out["summary"].lower()


def test_grounded_summary_extractive_fallback_cites_retrieved_uids() -> None:
    fake_results = [
        {
            "uid": 3090,
            "clean_text": "Findings: Right sided pleural effusion. No pneumothorax.",
            "matched_evidence": [{"sentence": "Right sided pleural effusion."}],
        },
        {
            "uid": 2348,
            "clean_text": "Findings: Moderate sized right pleural effusion.",
            "matched_evidence": [{"sentence": "Moderate sized right pleural effusion."}],
        },
    ]
    out = generate_grounded_summary(
        query="right pleural effusion, no pneumothorax",
        results=fake_results,
        use_llm=False,
    )
    assert out["grounded"] is True
    assert out["generator_used"] == "extractive_fallback"
    assert "[uid=3090]" in out["summary"]
    assert "[uid=2348]" in out["summary"]
    assert out["invalid_cited_uids"] == []


@pytest.mark.skipif(not ZIP_PATH.exists(), reason="data/images.zip not present")
def test_load_thumbnail_bytes_streams_from_images_zip() -> None:
    from PIL import Image

    data = load_thumbnail_bytes("data/images/images_normalized/1000_IM-0003-1001.dcm.png")
    assert data is not None and len(data) > 500
    with Image.open(io.BytesIO(data)) as img:
        assert img.width <= 260 and img.height <= 260
