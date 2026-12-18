"""Phase 7: Honest 3-way evaluation (naive keyword vs frozen rules vs Gemini LLM).

Computes per-finding Precision, Recall, and F1 (for 'present' detection, which is
where negation failures show up most clearly) plus 4-class exact-match accuracy
('present', 'absent', 'uncertain', 'not_mentioned'), builds the negation
disagreement table, and saves CSV + chart in results/.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel
from sklearn.metrics import precision_recall_fscore_support

from src.extract import (
    EXTRACTOR_VERSION,
    SUPPORTED_FINDINGS,
    aggregate_study_findings,
    extract_findings_for_study,
    naive_keyword_extract_study,
)
from src.query import DEFAULT_GEMINI_MODEL, load_google_api_key

VALID_LABELS = ("present", "absent", "uncertain", "not_mentioned")
LabelLiteral = Literal["present", "absent", "uncertain", "not_mentioned"]


class LLMReportExtractionSchema(BaseModel):
    """Strict 6-finding extraction schema for Phase 7 LLM comparison."""

    pleural_effusion: LabelLiteral
    pneumothorax: LabelLiteral
    cardiomegaly: LabelLiteral
    consolidation_or_pneumonia: LabelLiteral
    pulmonary_nodule_or_mass: LabelLiteral
    atelectasis: LabelLiteral


_LLM_EXTRACT_PROMPT = """You are evaluating chest X-ray radiology reports.
For each of the 6 target findings below, assign EXACTLY one label based ONLY on the report text:
- "present": explicitly stated as present (including stable/unchanged/persistent).
- "absent": explicitly negated, cleared, resolved, or ruled out (including "lungs are clear" -> consolidation_or_pneumonia=absent; "normal heart size" / "unremarkable cardiomediastinal silhouette" -> cardiomegaly=absent).
- "uncertain": hedged/possible/questionable/cannot exclude/prior-only without confirmation.
- "not_mentioned": not mentioned or not determinable from the report.

Return JSON matching the exact schema with keys:
pleural_effusion, pneumothorax, cardiomegaly, consolidation_or_pneumonia, pulmonary_nodule_or_mass, atelectasis.
"""


def normalize_human_label(raw: Any) -> str:
    """Normalize human spreadsheet entries to one of VALID_LABELS."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        raise ValueError("Missing/blank label in labelled CSV")
    s = re.sub(r"[\s\-]+", "_", str(raw).strip().lower())
    aliases = {
        "p": "present",
        "pos": "present",
        "positive": "present",
        "a": "absent",
        "neg": "absent",
        "negative": "absent",
        "u": "uncertain",
        "unc": "uncertain",
        "n": "not_mentioned",
        "nm": "not_mentioned",
        "none": "not_mentioned",
        "not_mention": "not_mentioned",
    }
    val = aliases.get(s, s)
    if val not in VALID_LABELS:
        raise ValueError(f"Invalid label {raw!r}; expected one of {VALID_LABELS}")
    return val


def load_labelled_csv(csv_path: Path) -> pd.DataFrame:
    """Load and validate the human-labelled Phase 7 CSV."""
    df = pd.read_csv(csv_path)
    required = {"uid", *SUPPORTED_FINDINGS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Labelled CSV missing required columns: {sorted(missing)}")

    df = df.copy()
    df["uid"] = df["uid"].astype(int)
    for finding in SUPPORTED_FINDINGS:
        df[finding] = [normalize_human_label(v) for v in df[finding]]
    return df


def predict_naive_for_studies(studies_by_uid: dict[int, dict], uids: list[int]) -> dict[int, dict[str, str]]:
    return {uid: naive_keyword_extract_study(studies_by_uid[uid]) for uid in uids}


def predict_rules_for_studies(studies_by_uid: dict[int, dict], uids: list[int]) -> dict[int, dict[str, str]]:
    """Run frozen rule-based extractor + study-level aggregation for each uid.

    Maps 'conflict' to 'uncertain' for 4-class evaluation (documented honestly).
    """
    preds: dict[int, dict[str, str]] = {}
    for uid in uids:
        mentions = extract_findings_for_study(studies_by_uid[uid])
        agg = aggregate_study_findings(mentions)
        row: dict[str, str] = {}
        for f in SUPPORTED_FINDINGS:
            st = agg[f]["status"] if f in agg else "not_mentioned"
            row[f] = "uncertain" if st == "conflict" else st
        preds[uid] = row
    return preds


def predict_llm_for_studies(
    studies_by_uid: dict[int, dict],
    uids: list[int],
    model_name: str = DEFAULT_GEMINI_MODEL,
    cache_path: Path | None = None,
) -> dict[int, dict[str, str]]:
    """Run Gemini structured 6-finding extraction on the eval set (with optional disk cache)."""
    cached: dict[str, dict[str, str]] = {}
    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    key = load_google_api_key()
    if not key and any(str(u) not in cached for u in uids):
        raise RuntimeError("GOOGLE_API_KEY required to run LLM extraction on uncached reports.")

    client = None
    preds: dict[int, dict[str, str]] = {}
    for uid in uids:
        u_key = str(uid)
        if u_key in cached:
            preds[uid] = cached[u_key]
            continue

        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=key)

        report_text = studies_by_uid[uid]["clean_text"]
        resp = client.models.generate_content(
            model=model_name,
            contents=f"REPORT:\n{report_text}",
            config=types.GenerateContentConfig(
                system_instruction=_LLM_EXTRACT_PROMPT,
                response_mime_type="application/json",
                response_schema=LLMReportExtractionSchema,
                temperature=0.0,
            ),
        )
        parsed = LLMReportExtractionSchema.model_validate_json((resp.text or "").strip())
        preds[uid] = parsed.model_dump()
        cached[u_key] = preds[uid]

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")

    return preds


def compute_metrics_table(
    gold_df: pd.DataFrame,
    method_predictions: dict[str, dict[int, dict[str, str]]],
) -> pd.DataFrame:
    """Compute per-finding Precision, Recall, F1 (for 'present' detection) & 4-class accuracy."""
    uids = list(gold_df["uid"])
    rows: list[dict[str, Any]] = []

    for method_name, preds in method_predictions.items():
        all_y_true_bin: list[int] = []
        all_y_pred_bin: list[int] = []
        all_exact: list[int] = []

        for finding in SUPPORTED_FINDINGS:
            y_true = list(gold_df[finding])
            y_pred = [preds[u][finding] for u in uids]

            y_true_bin = [1 if y == "present" else 0 for y in y_true]
            y_pred_bin = [1 if y == "present" else 0 for y in y_pred]
            exact = [1 if t == p else 0 for t, p in zip(y_true, y_pred)]

            all_y_true_bin.extend(y_true_bin)
            all_y_pred_bin.extend(y_pred_bin)
            all_exact.extend(exact)

            p, r, f1, _ = precision_recall_fscore_support(
                y_true_bin, y_pred_bin, average="binary", zero_division=0
            )
            rows.append(
                {
                    "method": method_name,
                    "finding": finding,
                    "support_present": int(sum(y_true_bin)),
                    "support_absent": int(sum(1 for y in y_true if y == "absent")),
                    "precision": round(float(p), 4),
                    "recall": round(float(r), 4),
                    "f1": round(float(f1), 4),
                    "exact_4class_acc": round(float(sum(exact) / len(exact)), 4),
                }
            )

        # Micro-average across all 6 findings
        mp, mr, mf1, _ = precision_recall_fscore_support(
            all_y_true_bin, all_y_pred_bin, average="binary", zero_division=0
        )
        rows.append(
            {
                "method": method_name,
                "finding": "MICRO_AVG",
                "support_present": int(sum(all_y_true_bin)),
                "support_absent": int(
                    sum(
                        1
                        for f in SUPPORTED_FINDINGS
                        for y in gold_df[f]
                        if y == "absent"
                    )
                ),
                "precision": round(float(mp), 4),
                "recall": round(float(mr), 4),
                "f1": round(float(mf1), 4),
                "exact_4class_acc": round(float(sum(all_exact) / len(all_exact)), 4),
            }
        )

    return pd.DataFrame(rows)


def build_negation_disagreement_table(
    gold_df: pd.DataFrame,
    studies_by_uid: dict[int, dict],
    method_predictions: dict[str, dict[int, dict[str, str]]],
) -> pd.DataFrame:
    """Return rows where gold label is 'absent' (negation cases) and methods disagree."""
    method_names = list(method_predictions.keys())
    rows: list[dict[str, Any]] = []
    for _, g_row in gold_df.iterrows():
        uid = int(g_row["uid"])
        for finding in SUPPORTED_FINDINGS:
            gold_val = g_row[finding]
            if gold_val != "absent":
                continue
            preds = {m: method_predictions[m][uid][finding] for m in method_names}
            if len(set(preds.values())) > 1:
                entry = {
                    "uid": uid,
                    "finding": finding,
                    "gold": gold_val,
                    **preds,
                    "clean_text_snippet": studies_by_uid[uid]["clean_text"][:180],
                }
                rows.append(entry)
    return pd.DataFrame(rows)
