"""Phase 1: Report parsing, cleaning, and sentence splitting with character offsets.

Merges Open-I reports with image projections by `uid`, constructs a single
cleaned text per study from `findings` and `impression` (preserving `XXXX`
anonymisation tokens with explicit flags), and splits text into sentences with
exact character offsets relative to `clean_text`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

NO_TEXT_PLACEHOLDER = "[No findings or impression text available.]"

# Common clinical/general abbreviations where a trailing period does NOT end a sentence.
_ABBREVIATIONS = {
    "dr",
    "mr",
    "mrs",
    "ms",
    "vs",
    "no",
    "approx",
    "e.g",
    "i.e",
    "st",
    "fig",
    "cm",
    "mm",
    "ml",
    "mg",
    "yr",
    "yrs",
    "yo",
    "y.o",
}

# Match one or more sentence-ending punctuation marks followed by whitespace.
_SENT_BOUNDARY_RE = re.compile(r"([.!?]+)(\s+)")


def normalize_whitespace(text: Any) -> str:
    """Collapse internal whitespace/newlines to single spaces and strip ends.

    Returns an empty string for NaN/None inputs. Preserves 'XXXX' tokens intact.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text)
    if s.strip().lower() == "nan":
        return ""
    return re.sub(r"\s+", " ", s).strip()


def build_clean_text(findings: str, impression: str) -> tuple[str, list[tuple[str, int, int]]]:
    """Combine cleaned findings and impression into one text with section spans.

    Returns:
        clean_text: Combined string (or explicit placeholder when both are empty).
        sections: List of (section_name, content_start, content_end) tuples where
            clean_text[content_start:content_end] is the section body (excluding
            the 'Findings: ' / 'Impression: ' label).
    """
    parts: list[str] = []
    sections: list[tuple[str, int, int]] = []
    cursor = 0

    if findings:
        prefix = "Findings: "
        parts.append(prefix + findings)
        start = cursor + len(prefix)
        end = start + len(findings)
        sections.append(("findings", start, end))
        cursor = end

    if impression:
        if parts:
            parts.append("\n")
            cursor += 1
        prefix = "Impression: "
        parts.append(prefix + impression)
        start = cursor + len(prefix)
        end = start + len(impression)
        sections.append(("impression", start, end))
        cursor = end

    if not parts:
        return NO_TEXT_PLACEHOLDER, [("none", 0, len(NO_TEXT_PLACEHOLDER))]

    return "".join(parts), sections


def _is_non_boundary_period(segment: str, punct_start: int, punct_text: str) -> bool:
    """Return True if the period at `punct_start` is likely an abbreviation or list number."""
    # Only single periods can be abbreviations or numbered list markers (e.g. '1.', 'vs.').
    if punct_text != ".":
        return False

    # Extract the token immediately preceding the period.
    left = segment[:punct_start]
    token_match = re.search(r"([A-Za-z0-9.]+)$", left)
    if not token_match:
        return False
    token = token_match.group(1)

    # Numbered list marker at start of sentence/clause: e.g. '1. ', '2. ', '10. '
    if token.isdigit() and len(token) <= 2:
        before_idx = token_match.start()
        if before_idx == 0 or left[before_idx - 1].isspace():
            return True

    # Single capital initial (e.g. 'Dr. A. Smith')
    if len(token) == 1 and token.isupper():
        return True

    # Known abbreviations
    if token.lower() in _ABBREVIATIONS:
        return True

    return False


def split_section_sentences(
    clean_text: str,
    section_name: str,
    section_start: int,
    section_end: int,
    start_idx: int = 0,
) -> list[dict[str, Any]]:
    """Split a single section slice of `clean_text` into sentences with exact offsets."""
    segment = clean_text[section_start:section_end]
    sentences: list[dict[str, Any]] = []

    seg_cursor = 0
    sent_idx = start_idx

    for match in _SENT_BOUNDARY_RE.finditer(segment):
        punct_start = match.start(1)
        punct_end = match.end(1)
        punct_text = match.group(1)

        if _is_non_boundary_period(segment, punct_start, punct_text):
            continue

        raw_start = seg_cursor
        raw_end = punct_end
        # Trim any leading/trailing whitespace while keeping offsets exact.
        while raw_start < raw_end and segment[raw_start].isspace():
            raw_start += 1
        while raw_end > raw_start and segment[raw_end - 1].isspace():
            raw_end -= 1

        if raw_end > raw_start:
            abs_start = section_start + raw_start
            abs_end = section_start + raw_end
            sentences.append(
                {
                    "sentence_idx": sent_idx,
                    "section": section_name,
                    "text": clean_text[abs_start:abs_end],
                    "start": abs_start,
                    "end": abs_end,
                }
            )
            sent_idx += 1

        seg_cursor = match.end()

    # Remaining trailing text in the section (handles missing final period)
    raw_start = seg_cursor
    raw_end = len(segment)
    while raw_start < raw_end and segment[raw_start].isspace():
        raw_start += 1
    while raw_end > raw_start and segment[raw_end - 1].isspace():
        raw_end -= 1

    if raw_end > raw_start:
        abs_start = section_start + raw_start
        abs_end = section_start + raw_end
        sentences.append(
            {
                "sentence_idx": sent_idx,
                "section": section_name,
                "text": clean_text[abs_start:abs_end],
                "start": abs_start,
                "end": abs_end,
            }
        )

    return sentences


def split_sentences_with_offsets(
    clean_text: str,
    sections: list[tuple[str, int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Split `clean_text` into sentences with exact character offsets."""
    if sections is None:
        sections = [("full", 0, len(clean_text))]

    all_sentences: list[dict[str, Any]] = []
    for section_name, sec_start, sec_end in sections:
        sec_sents = split_section_sentences(
            clean_text=clean_text,
            section_name=section_name,
            section_start=sec_start,
            section_end=sec_end,
            start_idx=len(all_sentences),
        )
        all_sentences.extend(sec_sents)

    return all_sentences


def select_default_image(proj_rows: list[dict[str, str]]) -> tuple[str | None, str | None]:
    """Select default thumbnail filename, preferring Frontal view over Lateral.

    Sorts filenames deterministically within each projection group so results
    are reproducible across runs.
    """
    if not proj_rows:
        return None, None

    frontal = sorted(
        r["filename"]
        for r in proj_rows
        if str(r.get("projection", "")).strip().lower() == "frontal"
    )
    if frontal:
        return frontal[0], "Frontal"

    others = sorted(
        (str(r.get("projection", "")).strip(), r["filename"]) for r in proj_rows
    )
    return others[0][1], others[0][0]


def parse_dataset(
    reports_csv: Path,
    projections_csv: Path,
    images_rel_dir: str = "data/images/images_normalized",
) -> list[dict[str, Any]]:
    """Load, merge, clean, and sentence-split the full Open-I dataset."""
    reports = pd.read_csv(reports_csv)
    projections = pd.read_csv(projections_csv)

    # Group projections by uid for O(1) lookup during merge
    proj_by_uid: dict[int, list[dict[str, str]]] = {}
    for row in projections.itertuples(index=False):
        uid = int(row.uid)
        proj_by_uid.setdefault(uid, []).append(
            {
                "filename": str(row.filename),
                "projection": str(row.projection),
            }
        )

    cleaned_records: list[dict[str, Any]] = []
    for row in reports.itertuples(index=False):
        uid = int(row.uid)
        findings = normalize_whitespace(getattr(row, "findings", ""))
        impression = normalize_whitespace(getattr(row, "impression", ""))
        indication = normalize_whitespace(getattr(row, "indication", ""))
        comparison = normalize_whitespace(getattr(row, "comparison", ""))

        clean_text, sections = build_clean_text(findings, impression)
        sentences = split_sentences_with_offsets(clean_text, sections)

        proj_rows = proj_by_uid.get(uid, [])
        default_image, default_projection = select_default_image(proj_rows)
        thumbnail_rel_path = (
            f"{images_rel_dir}/{default_image}" if default_image else None
        )

        xxxx_count = clean_text.count("XXXX")
        cleaned_records.append(
            {
                "uid": uid,
                "findings": findings,
                "impression": impression,
                "indication": indication,
                "comparison": comparison,
                "mesh_weak_signal": normalize_whitespace(getattr(row, "MeSH", "")),
                "problems_weak_signal": normalize_whitespace(getattr(row, "Problems", "")),
                "clean_text": clean_text,
                "sentences": sentences,
                "num_sentences": len(sentences),
                "has_findings": bool(findings),
                "has_impression": bool(impression),
                "has_report_text": bool(findings or impression),
                "has_xxxx": xxxx_count > 0,
                "xxxx_count": xxxx_count,
                "default_image": default_image,
                "default_projection": default_projection,
                "thumbnail_rel_path": thumbnail_rel_path,
                "num_images": len(proj_rows),
                "all_images": sorted(
                    proj_rows, key=lambda r: (r["projection"], r["filename"])
                ),
            }
        )

    # Sort by uid for deterministic output order
    cleaned_records.sort(key=lambda r: r["uid"])
    return cleaned_records


def save_cleaned_studies(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write cleaned study records to a JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_cleaned_studies(jsonl_path: Path) -> list[dict[str, Any]]:
    """Read cleaned study records from a JSONL file."""
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
