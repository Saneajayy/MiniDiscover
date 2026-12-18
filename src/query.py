"""Phase 4: Natural-language query interpretation (Gemini LLM + strict JSON schema + rule fallback).

Converts a plain-English user query into:
  - constraints: list of StructuredConstraint (strictly limited to SUPPORTED_FINDINGS)
  - free_text: residual semantic search terms (anatomical modifiers or unsupported findings)
  - unsupported_terms: explicit list of clinical terms outside the 6 supported findings
  - parser_used: 'gemini:<model>' or 'rules_fallback'
  - fallback_reason: reason string when fallback was triggered, else None
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.extract import FINDING_PATTERNS, SUPPORTED_FINDINGS
from src.index import StructuredConstraint

# Verified against official Gemini API docs & live models.list() on 2026-12-18
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

FindingLiteral = Literal[
    "pleural_effusion",
    "pneumothorax",
    "cardiomegaly",
    "consolidation_or_pneumonia",
    "pulmonary_nodule_or_mass",
    "atelectasis",
]
StatusLiteral = Literal["present", "absent", "uncertain", "either"]
LateralityLiteral = Literal["left", "right", "bilateral"]


class ConstraintSchema(BaseModel):
    """Strict schema for a single structured finding constraint."""

    finding: FindingLiteral
    status: StatusLiteral
    laterality: LateralityLiteral | None = None


class QueryInterpretationSchema(BaseModel):
    """Strict schema returned by the LLM query interpreter."""

    constraints: list[ConstraintSchema] = Field(default_factory=list)
    free_text: str = ""
    unsupported_terms: list[str] = Field(default_factory=list)


_SYSTEM_PROMPT = """You are a strict query parser for a chest X-ray radiology report search engine.
Convert the user's plain-English query into structured JSON matching the exact schema.

SUPPORTED FINDINGS (ONLY use these 6 exact keys in `constraints`):
- pleural_effusion (synonyms: effusion, pleural fluid, costophrenic angle blunting)
- pneumothorax (synonyms: ptx, collapsed lung, hydropneumothorax)
- cardiomegaly (synonyms: enlarged heart, cardiac enlargement)
- consolidation_or_pneumonia (synonyms: consolidation, pneumonia, infiltrate, airspace disease/opacity)
- pulmonary_nodule_or_mass (synonyms: pulmonary nodule, lung nodule, lung mass, cavitary lesion)
- atelectasis (synonyms: volume loss, subsegmental atelectasis)

RULES:
1. NEVER invent findings outside the 6 keys above.
2. Any clinical finding, device, or term NOT in the 6 supported findings (e.g. emphysema, pacemaker, sternotomy wires, rib fracture, pulmonary edema, scoliosis) MUST go into BOTH `unsupported_terms` AND `free_text`.
3. Sub-lobar or descriptive modifiers (e.g. "lower lobe", "upper lobe", "apical", "large", "small") that refine a supported finding should be placed in `free_text` (not `unsupported_terms`).
4. Status mapping:
   - "present": user wants the finding present (default when affirmative).
   - "absent": user excludes the finding ("no ...", "without ...", "rule out ...", "negative for ...").
   - "uncertain": user explicitly asks for uncertain/possible/suspected cases ("possible ...", "uncertain ...").
   - "either": user asks for any mention regardless of status ("any mention of ...", "with or without ...").
5. Laterality: "left", "right", "bilateral", or null. Always null for cardiomegaly.
6. Keep `free_text` empty ("") if all user terms are fully captured by `constraints`.
"""

# Additional short user-query aliases for the deterministic rule fallback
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
        re.compile(r"\bcollapsed\s+lung\b", re.IGNORECASE),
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
_EITHER_PREFIX_RE = re.compile(
    r"\b(?:any\s+mention\s+of|with\s+or\s+without|either)\b",
    re.IGNORECASE,
)
_LAT_BILATERAL_RE = re.compile(r"\b(?:bilateral|bibasilar|both)\b", re.IGNORECASE)
_LAT_LEFT_RE = re.compile(r"\bleft(?:[- ]sided)?\b", re.IGNORECASE)
_LAT_RIGHT_RE = re.compile(r"\bright(?:[- ]sided)?\b", re.IGNORECASE)

# Anatomical/descriptive qualifiers preserved in free_text even when a structured finding matches
_MODIFIER_RE = re.compile(
    r"\b(?:lower\s+lobe|upper\s+lobe|middle\s+lobe|apical|basilar|retrocardiac|lingular)\b",
    re.IGNORECASE,
)


def load_google_api_key(env_path: Path | None = None) -> str | None:
    """Read GOOGLE_API_KEY from environment, falling back to project-root .env."""
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if key:
        return key

    candidate = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if candidate.exists():
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GOOGLE_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return None


def validate_llm_json(raw_json: str) -> QueryInterpretationSchema:
    """Strictly validate raw JSON string against QueryInterpretationSchema.

    Raises ValueError on malformed JSON or unsupported findings/fields.
    """
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON from LLM: {exc}") from exc

    try:
        parsed = QueryInterpretationSchema.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Schema validation failed: {exc}") from exc

    # Defensive check: enforce cardiomegaly laterality is always None
    cleaned_constraints: list[ConstraintSchema] = []
    seen_findings: set[str] = set()
    for c in parsed.constraints:
        if c.finding in seen_findings:
            continue
        seen_findings.add(c.finding)
        lat = None if c.finding == "cardiomegaly" else c.laterality
        cleaned_constraints.append(
            ConstraintSchema(finding=c.finding, status=c.status, laterality=lat)
        )

    return QueryInterpretationSchema(
        constraints=cleaned_constraints,
        free_text=parsed.free_text.strip(),
        unsupported_terms=[t.strip() for t in parsed.unsupported_terms if t.strip()],
    )


def parse_query_rules(query: str) -> dict[str, Any]:
    """Deterministically parse a plain-English query into constraints + free_text."""
    raw_clauses = re.split(r"(?:,|;|\bbut\b|\band\b|\bwith\b)", query, flags=re.IGNORECASE)
    clauses: list[str] = []
    for rc in raw_clauses:
        parts = re.split(r"(?=\bwithout\b|\bno\s+)", rc, flags=re.IGNORECASE)
        for p in parts:
            p = p.strip()
            if p:
                clauses.append(p)

    constraints: list[StructuredConstraint] = []
    seen_findings: set[str] = set()
    unsupported_terms: list[str] = []
    free_text_parts: list[str] = []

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
                if _EITHER_PREFIX_RE.search(pre):
                    status = "either"
                elif _NEG_PREFIX_RE.search(pre):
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

                # Preserve sub-lobar anatomical modifiers in free_text for better ranking
                for mod in _MODIFIER_RE.findall(clause):
                    if mod.lower() not in [x.lower() for x in free_text_parts]:
                        free_text_parts.append(mod)
                break

        if not matched_any:
            unsupported_terms.append(clause)
            free_text_parts.append(clause)

    return {
        "constraints": constraints,
        "free_text": " ".join(free_text_parts).strip(),
        "unsupported_terms": unsupported_terms,
        "parser_used": "rules_fallback",
        "fallback_reason": None,
    }


def interpret_query(
    query: str,
    use_llm: bool = True,
    model_name: str = DEFAULT_GEMINI_MODEL,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Interpret a user query using Gemini structured JSON output, with rule fallback."""
    query = query.strip()
    if not query:
        return {
            "constraints": [],
            "free_text": "",
            "unsupported_terms": [],
            "parser_used": "empty_query",
            "fallback_reason": None,
        }

    if not use_llm:
        res = parse_query_rules(query)
        res["fallback_reason"] = "LLM disabled by caller"
        return res

    key = api_key if api_key is not None else load_google_api_key()
    if not key:
        res = parse_query_rules(query)
        res["fallback_reason"] = "GOOGLE_API_KEY not found in environment or .env"
        return res

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model_name,
            contents=f"Query: {query}",
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=QueryInterpretationSchema,
                temperature=0.0,
            ),
        )
        raw_text = (response.text or "").strip()
        validated = validate_llm_json(raw_text)
        constraints = [
            StructuredConstraint(
                finding=c.finding,
                status=c.status,
                laterality=c.laterality,
            )
            for c in validated.constraints
        ]
        return {
            "constraints": constraints,
            "free_text": validated.free_text,
            "unsupported_terms": validated.unsupported_terms,
            "parser_used": f"gemini:{model_name}",
            "fallback_reason": None,
        }
    except Exception as exc:
        res = parse_query_rules(query)
        res["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        return res
