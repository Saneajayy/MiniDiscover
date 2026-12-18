"""Phase 3 & 4: Query interpretation (rule-based parser now; Gemini LLM + schema in Phase 4).

In Phase 3, `parse_query_rules()` lets the CLI and tests interpret plain-English
queries (including negation & laterality) into structured constraints + residual
free-text terms for hybrid search. Phase 4 will add the Gemini LLM interpreter
on top of this exact schema and use `parse_query_rules()` as its deterministic fallback.
"""

from __future__ import annotations

import re
from typing import Any

from src.extract import FINDING_PATTERNS, SUPPORTED_FINDINGS
from src.index import StructuredConstraint

# Additional short user-query aliases beyond report-text synonyms
_QUERY_ALIASES: dict[str, list[re.Pattern[str]]] = {
    "pleural_effusion": [
        re.compile(r"\bpleural\s+effusions?\b", re.IGNORECASE),
        re.compile(r"\bpleural\s+fluid\b", re.IGNORECASE),
        re.compile(r"\beffusions?\b", re.IGNORECASE),
    ],
    "pneumothorax": [
        re.compile(r"\bhydropneumothorax\b", re.IGNORECASE),
        re.compile(r"\bpneumothoraces\b", re.IGNORECASE),
        re.compile(r"\bpneumothorax\b", re.IGNORECASE),
        re.compile(r"\bptx\b", re.IGNORECASE),
    ],
    "cardiomegaly": [
        re.compile(r"\bcardiomegaly\b", re.IGNORECASE),
        re.compile(r"\benlarged\s+heart\b", re.IGNORECASE),
        re.compile(r"\bcardiac\s+enlargement\b", re.IGNORECASE),
    ],
    "consolidation_or_pneumonia": [
        re.compile(r"\bconsolidations?\b", re.IGNORECASE),
        re.compile(r"\bpneumonias?\b", re.IGNORECASE),
        re.compile(r"\binfiltrates?\b", re.IGNORECASE),
        re.compile(r"\bairspace\s+(?:disease|opacit(?:y|ies))\b", re.IGNORECASE),
    ],
    "pulmonary_nodule_or_mass": [
        re.compile(r"\bpulmonary\s+nodules?\b", re.IGNORECASE),
        re.compile(r"\blung\s+nodules?\b", re.IGNORECASE),
        re.compile(r"\bnodules?\b", re.IGNORECASE),
        re.compile(r"\bpulmonary\s+mass(?:es)?\b", re.IGNORECASE),
        re.compile(r"\blung\s+mass(?:es)?\b", re.IGNORECASE),
        re.compile(r"\bmass(?:es)?\b", re.IGNORECASE),
        re.compile(r"\bcavitary\s+lesions?\b", re.IGNORECASE),
    ],
    "atelectasis": [
        re.compile(r"\batelectas(?:is|es)\b", re.IGNORECASE),
        re.compile(r"\bvolume\s+loss\b", re.IGNORECASE),
    ],
}

_NEG_PREFIX_RE = re.compile(
    r"\b(?:no|without|absent|negative\s+for|not|rule\s+out|excluding|exclude|free\s+of)\b",
    re.IGNORECASE,
)
_UNCERTAIN_PREFIX_RE = re.compile(
    r"\b(?:possible|uncertain|suspected|questionable|probable|maybe)\b",
    re.IGNORECASE,
)
_LAT_BILATERAL_RE = re.compile(r"\b(?:bilateral|bibasilar|both)\b", re.IGNORECASE)
_LAT_LEFT_RE = re.compile(r"\bleft(?:[- ]sided)?\b", re.IGNORECASE)
_LAT_RIGHT_RE = re.compile(r"\bright(?:[- ]sided)?\b", re.IGNORECASE)


def parse_query_rules(query: str) -> dict[str, Any]:
    """Deterministically parse a plain-English query into constraints + free_text.

    Splits on commas / semicolons / 'with' / 'without' / 'but' / 'and' while
    keeping negation cues ('no', 'without') attached to the clause they precede.
    """
    # Split clauses on commas, semicolons, 'but', 'and', 'with'
    raw_clauses = re.split(r"(?:,|;|\bbut\b|\band\b|\bwith\b)", query, flags=re.IGNORECASE)
    # Also split when 'without' appears mid-clause so 'effusion without pneumothorax' -> two clauses
    clauses: list[str] = []
    for rc in raw_clauses:
        parts = re.split(r"(?=\bwithout\b|\bno\s+)", rc, flags=re.IGNORECASE)
        for p in parts:
            p = p.strip()
            if p:
                clauses.append(p)

    constraints: list[StructuredConstraint] = []
    seen_findings: set[str] = set()
    residual_parts: list[str] = []

    for clause in clauses:
        matched_any = False
        for finding in SUPPORTED_FINDINGS:
            patterns = _QUERY_ALIASES.get(finding, FINDING_PATTERNS[finding])
            for pat in patterns:
                m = pat.search(clause)
                if not m:
                    continue
                matched_any = True
                if finding in seen_findings:
                    break
                pre = clause[: m.start()]
                if _NEG_PREFIX_RE.search(pre):
                    status = "absent"
                elif _UNCERTAIN_PREFIX_RE.search(pre):
                    status = "uncertain"
                else:
                    status = "present"

                laterality: str | None = None
                if finding != "cardiomegaly":
                    if _LAT_BILATERAL_RE.search(clause):
                        laterality = "bilateral"
                    elif _LAT_LEFT_RE.search(clause) and _LAT_RIGHT_RE.search(clause):
                        laterality = "bilateral"
                    elif _LAT_LEFT_RE.search(clause):
                        laterality = "left"
                    elif _LAT_RIGHT_RE.search(clause):
                        laterality = "right"

                constraints.append(
                    StructuredConstraint(
                        finding=finding,
                        status=status,
                        laterality=laterality,
                    )
                )
                seen_findings.add(finding)
                break

        if not matched_any:
            residual_parts.append(clause)

    return {
        "constraints": constraints,
        "free_text": " ".join(residual_parts).strip(),
        "parser_used": "rules_fallback",
        "unsupported_terms": residual_parts,
    }
