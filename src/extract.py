"""Phase 2: NegEx-style rule-based finding extractor with negation and uncertainty.

Extracts six target chest X-ray findings from sentence-split radiology reports:
  1. pleural_effusion
  2. pneumothorax
  3. cardiomegaly
  4. consolidation_or_pneumonia
  5. pulmonary_nodule_or_mass
  6. atelectasis

Design choices (documented for transparency & interview review):
- Clause splitting: Sentences are split on semicolons and contrast conjunctions
  ('but', 'however', 'except', 'although', 'whereas', 'while', 'yet', 'instead')
  so list negation ('No consolidation, pleural effusion, or pneumothorax')
  applies across comma/or lists, but stops at a contrast word.
- Pseudo-negation: Phrases like 'cannot exclude', 'difficult to exclude',
  'no change in', and 'not excluded' are masked before negation matching so they
  are classified as uncertain (or past) rather than absent.
- Template normals: Explicit normal templates ('The lungs are clear' ->
  consolidation_or_pneumonia=absent; 'Normal heart size' / 'cardiomediastinal
  silhouette is unremarkable' -> cardiomegaly=absent) are handled explicitly and
  flagged with is_template_normal=True.
- Past/temporal mentions: Phrases like 'previously seen', 'prior', 'history of',
  and 'unchanged' are flagged with is_past_mention=True. If explicitly negated/
  resolved ('previously seen effusion has resolved'), status='absent'; otherwise
  they are marked status='uncertain' because temporal status is ambiguous.
"""

from __future__ import annotations

import re
from typing import Any

EXTRACTOR_VERSION = "rules_v1.1"

SUPPORTED_FINDINGS: tuple[str, ...] = (
    "pleural_effusion",
    "pneumothorax",
    "cardiomegaly",
    "consolidation_or_pneumonia",
    "pulmonary_nodule_or_mass",
    "atelectasis",
)

FINDING_DISPLAY_NAMES: dict[str, str] = {
    "pleural_effusion": "Pleural Effusion",
    "pneumothorax": "Pneumothorax",
    "cardiomegaly": "Cardiomegaly",
    "consolidation_or_pneumonia": "Consolidation / Pneumonia",
    "pulmonary_nodule_or_mass": "Pulmonary Nodule / Mass",
    "atelectasis": "Atelectasis",
}

# Synonym patterns per canonical finding (ordered longer/more-specific first).
FINDING_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "pleural_effusion": [
        re.compile(r"\bpleural\s+effusions?\b", re.IGNORECASE),
        re.compile(r"\bpleural\s+fluid\b", re.IGNORECASE),
        re.compile(
            r"\bblunting\s+of\s+(?:the\s+)?(?:(?:left|right|bilateral)\s+)?costophrenic\s+(?:angles?|sulc(?:us|i))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bcostophrenic\s+(?:angles?|sulc(?:us|i))\s+blunting\b",
            re.IGNORECASE,
        ),
        # Exclude pericardial/joint effusions when matching bare 'effusion(s)'
        re.compile(r"(?<!pericardial\s)(?<!joint\s)\beffusions?\b", re.IGNORECASE),
    ],
    "pneumothorax": [
        re.compile(r"\bhydropneumothorax\b", re.IGNORECASE),
        re.compile(r"\bpneumothoraces\b", re.IGNORECASE),
        re.compile(r"\bpneumothorax\b", re.IGNORECASE),
        re.compile(r"\bptx\b", re.IGNORECASE),
    ],
    "cardiomegaly": [
        re.compile(r"\bcardiomegaly\b", re.IGNORECASE),
        re.compile(r"\bcardiac\s+enlargement\b", re.IGNORECASE),
        re.compile(r"\benlargement\s+of\s+the\s+heart\b", re.IGNORECASE),
        re.compile(r"\benlarged\s+heart\b", re.IGNORECASE),
        re.compile(r"\benlarged\s+cardiac\s+silhouette\b", re.IGNORECASE),
        re.compile(r"\benlarged\s+cardiomediastinal\s+silhouette\b", re.IGNORECASE),
        re.compile(
            r"\bheart\s+size\s+is\s+(?:mildly\s+|moderately\s+|severely\s+|slightly\s+|borderline\s+)?enlarged\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bcardiac\s+silhouette\s+is\s+(?:mildly\s+|moderately\s+|severely\s+|slightly\s+|borderline\s+)?enlarged\b",
            re.IGNORECASE,
        ),
    ],
    "consolidation_or_pneumonia": [
        re.compile(r"\bairspace\s+consolidations?\b", re.IGNORECASE),
        re.compile(r"\bairspace\s+disease\b", re.IGNORECASE),
        re.compile(r"\bairspace\s+opacit(?:y|ies)\b", re.IGNORECASE),
        re.compile(r"\bbronchopneumonia\b", re.IGNORECASE),
        re.compile(r"\bpneumonias?\b", re.IGNORECASE),
        re.compile(r"\bconsolidations?\b", re.IGNORECASE),
        re.compile(r"\bconsolidative\b", re.IGNORECASE),
        re.compile(r"\binfiltrates?\b", re.IGNORECASE),
    ],
    "pulmonary_nodule_or_mass": [
        re.compile(r"\bpulmonary\s+nodules?\b", re.IGNORECASE),
        re.compile(r"\blung\s+nodules?\b", re.IGNORECASE),
        re.compile(r"\bnodular\s+opacit(?:y|ies)\b", re.IGNORECASE),
        re.compile(r"\bpulmonary\s+mass(?:es)?\b", re.IGNORECASE),
        re.compile(r"\blung\s+mass(?:es)?\b", re.IGNORECASE),
        re.compile(r"\bcavitary\s+lesions?\b", re.IGNORECASE),
        re.compile(r"\bpulmonary\s+lesions?\b", re.IGNORECASE),
        re.compile(r"\blung\s+lesions?\b", re.IGNORECASE),
        re.compile(r"\bnodules?\b", re.IGNORECASE),
        # Avoid matching 'mass effect'
        re.compile(r"\bmass(?:es)?\b(?!\s+effect)", re.IGNORECASE),
    ],
    "atelectasis": [
        re.compile(r"\batelectas(?:is|es)\b", re.IGNORECASE),
        re.compile(r"\batelectatic\b", re.IGNORECASE),
        re.compile(r"\bvolume\s+loss\b", re.IGNORECASE),
    ],
}

# Explicit template-normal phrases implying absence of specific findings.
TEMPLATE_NORMAL_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "consolidation_or_pneumonia": [
        re.compile(
            r"\b(?:the\s+)?(?:bilateral\s+)?lungs?\s+(?:fields?\s+)?(?:are|is)\s+(?:well[- ]expanded\s+and\s+)?clear\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:well[- ]expanded\s+and\s+)?clear\s+lungs?\b", re.IGNORECASE),
        re.compile(r"\blung\s+fields?\s+(?:are|is)\s+clear\b", re.IGNORECASE),
    ],
    "cardiomegaly": [
        re.compile(r"\bnormal\s+heart\s+size\b", re.IGNORECASE),
        re.compile(
            r"\bheart\s+size\s+(?:is\s+)?(?:within\s+)?normal(?:\s+limits)?\b",
            re.IGNORECASE,
        ),
        re.compile(r"\bheart\s+is\s+normal\s+in\s+size\b", re.IGNORECASE),
        re.compile(
            r"\bcardio\s*mediastinal\s+silhouette\s+(?:and\s+pulmonary\s+vasculature\s+)?(?:is|are)\s+(?:within\s+)?(?:normal|unremarkable)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bcardiac\s+silhouette\s+(?:and\s+mediastin\w+\s+)?(?:size\s+)?(?:is|are)\s+(?:within\s+)?(?:normal|unremarkable)\b",
            re.IGNORECASE,
        ),
    ],
}

# Split sentence into clauses at semicolons or contrast conjunctions.
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;|\b(?:but|however|except|although|though|whereas|while|yet|instead)\b)",
    re.IGNORECASE,
)

# Pseudo-negations that contain 'no'/'not' but do NOT negate presence of the finding.
_PSEUDO_NEGATION_RE = re.compile(
    r"\b(?:"
    r"cannot\s+exclude|can\s+not\s+exclude|cannot\s+be\s+excluded|"
    r"difficult\s+to\s+exclude|unable\s+to\s+exclude|"
    r"cannot\s+rule\s+out|can\s+not\s+rule\s+out|not\s+ruled\s+out|not\s+excluded|"
    r"no\s+(?:significant\s+|interval\s+)?change\s+in|"
    r"without\s+(?:significant\s+|interval\s+)?change\s+in|"
    r"no\s+increase\s+in|no\s+decrease\s+in|not\s+only"
    r")\b",
    re.IGNORECASE,
)

# Pre-negation cues appearing BEFORE the finding inside the same clause.
_PRE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no\s+radiographic\s+evidence\s+of|no\s+evidence\s+of|"
    r"negative\s+for|absence\s+of|free\s+of|clear\s+of|"
    r"without\s+evidence\s+of|without|"
    r"ruled\s+out|rule\s+out|rules\s+out|"
    r"resolution\s+of|resolved|disappearance\s+of|"
    r"denies|neither|nor|absent|no"
    r")\b",
    re.IGNORECASE,
)

# Dictation-typo negation cue (rules_v1.1): 'clear' immediately before a finding
# term (e.g. 'Lungs are expanded and clear airspace disease.' missing 'of').
# Anchored at the end of pre_text so earlier clauses like 'The lungs are clear,
# moderate cardiomegaly' do not falsely negate cardiomegaly.
_IMMEDIATE_CLEAR_NEG_RE = re.compile(r"\bclear\s+$", re.IGNORECASE)

# Post-negation cues appearing AFTER the finding inside the same clause.
_POST_NEGATION_RE = re.compile(
    r"\b(?:"
    r"not\s+seen|not\s+identified|not\s+demonstrated|not\s+evident|not\s+present|"
    r"is\s+absent|are\s+absent|absent|"
    r"has\s+resolved|have\s+resolved|is\s+resolved|are\s+resolved|resolved|"
    r"has\s+cleared|have\s+cleared|cleared|is\s+clear|are\s+clear|"
    r"ruled\s+out|excluded|negative"
    r")\b",
    re.IGNORECASE,
)

# Uncertainty cues appearing before or after the finding inside the same clause.
_UNCERTAINTY_RE = re.compile(
    r"\b(?:"
    r"cannot\s+exclude|can\s+not\s+exclude|cannot\s+be\s+excluded|"
    r"difficult\s+to\s+exclude|unable\s+to\s+exclude|"
    r"cannot\s+rule\s+out|can\s+not\s+rule\s+out|not\s+ruled\s+out|not\s+excluded|"
    r"may\s+represent|could\s+represent|may|might|"
    r"possibly|possible|probable|probably|likely|unlikely|"
    r"suggestive\s+of|suggests|suggest|"
    r"questionable|question\s+of|equivocal|borderline|"
    r"suspicious\s+for|concern(?:ing)?\s+for|differential|consider|"
    r"versus|vs\.?"
    r")\b",
    re.IGNORECASE,
)

# Past / temporal ambiguity cues.
_PAST_MENTION_RE = re.compile(
    r"\b(?:"
    r"previously\s+seen|previously\s+noted|previously\s+described|previously|"
    r"prior|history\s+of|unchanged|redemonstrated|again\s+noted|again\s+seen"
    r")\b",
    re.IGNORECASE,
)

# Laterality cues.
_BILATERAL_RE = re.compile(r"\b(?:bilateral(?:ly)?|bibasilar|both\s+lungs?|both\s+sides?)\b", re.IGNORECASE)
_LEFT_RE = re.compile(r"\b(?:left(?:[- ]sided)?|lul|lll)\b", re.IGNORECASE)
_RIGHT_RE = re.compile(r"\b(?:right(?:[- ]sided)?|rul|rml|rll)\b", re.IGNORECASE)


def _split_clauses_with_offsets(sentence: str) -> list[tuple[int, int, str]]:
    """Split a sentence into (start, end, text) clauses at contrast boundaries."""
    clauses: list[tuple[int, int, str]] = []
    cursor = 0
    for match in _CLAUSE_SPLIT_RE.finditer(sentence):
        if match.start() > cursor:
            clauses.append((cursor, match.start(), sentence[cursor : match.start()]))
        cursor = match.end()
    if cursor < len(sentence):
        clauses.append((cursor, len(sentence), sentence[cursor:]))
    return clauses


def _find_clause_for_span(
    clauses: list[tuple[int, int, str]], span_start: int, span_end: int
) -> tuple[int, int, str]:
    """Return the clause containing (span_start, span_end)."""
    for c_start, c_end, c_text in clauses:
        if c_start <= span_start and span_end <= c_end:
            return c_start, c_end, c_text
    # Fallback: first clause overlapping span_start
    for c_start, c_end, c_text in clauses:
        if c_start <= span_start < c_end:
            return c_start, c_end, c_text
    return 0, len(clauses[-1][2]) if clauses else 0, ""


def _match_laterality(text: str) -> str | None:
    """Return laterality cue found in `text`, or None if none present."""
    if _BILATERAL_RE.search(text):
        return "bilateral"
    has_left = bool(_LEFT_RE.search(text))
    has_right = bool(_RIGHT_RE.search(text))
    if has_left and has_right:
        return "bilateral"
    if has_left:
        return "left"
    if has_right:
        return "right"
    return None


def _infer_laterality(
    finding: str, clause_text: str, rel_start: int, rel_end: int
) -> str:
    """Infer laterality ('left', 'right', 'bilateral', 'unspecified') near a mention.

    Checks the immediate phrase before the mention first (not crossing commas or
    'and'/'or' list separators), then the immediate phrase after the mention,
    so laterality from a neighboring finding does not bleed across list items.
    """
    if finding == "cardiomegaly":
        return "unspecified"

    # 0. Inside the matched span itself (e.g. 'blunting of the left costophrenic angle')
    lat = _match_laterality(clause_text[rel_start:rel_end])
    if lat:
        return lat

    # 1. Immediate left phrase within the same list item
    left_raw = clause_text[max(0, rel_start - 40) : rel_start]
    left_phrase = re.split(r"(?:,|\band\b|\bor\b)", left_raw, flags=re.IGNORECASE)[-1]
    lat = _match_laterality(left_phrase)
    if lat:
        return lat

    # 2. Immediate right phrase within the same list item (e.g. 'effusion on the right')
    right_raw = clause_text[rel_end : min(len(clause_text), rel_end + 30)]
    right_phrase = re.split(r"(?:,|\band\b|\bor\b)", right_raw, flags=re.IGNORECASE)[0]
    lat = _match_laterality(right_phrase)
    if lat:
        return lat

    return "unspecified"


def _classify_mention(
    clause_text: str, rel_start: int, rel_end: int
) -> tuple[str, bool]:
    """Classify a finding mention within its clause into (status, is_past_mention)."""
    pre_text = clause_text[:rel_start]
    post_text = clause_text[rel_end:]

    is_past = bool(_PAST_MENTION_RE.search(pre_text) or _PAST_MENTION_RE.search(post_text[:45]))

    # Mask pseudo-negations before checking negation cues.
    masked_pre = _PSEUDO_NEGATION_RE.sub(" ", pre_text)
    masked_post = _PSEUDO_NEGATION_RE.sub(" ", post_text[:60])

    # 1. Explicit negation (pre, immediate 'clear ', or post) wins
    #    (e.g. 'no suspicious nodules' -> absent, 'previously seen effusion has resolved' -> absent).
    if (
        _PRE_NEGATION_RE.search(masked_pre)
        or _IMMEDIATE_CLEAR_NEG_RE.search(masked_pre)
        or _POST_NEGATION_RE.search(masked_post)
    ):
        return "absent", is_past

    # 2. Uncertainty cues (including masked pseudo-negations like 'cannot exclude').
    if _UNCERTAINTY_RE.search(pre_text) or _UNCERTAINTY_RE.search(post_text[:60]):
        return "uncertain", is_past

    # 3. Ambiguous past/temporal mentions without explicit negation.
    if is_past:
        return "uncertain", True

    # 4. Default affirmative mention.
    return "present", False


def _deduplicate_spans(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Keep non-overlapping spans, preferring longer matches first."""
    # Sort by length descending, then start ascending
    ordered = sorted(spans, key=lambda x: (-(x[1] - x[0]), x[0]))
    kept: list[tuple[int, int, str]] = []
    for start, end, text in ordered:
        overlaps = any(not (end <= k_start or start >= k_end) for k_start, k_end, _ in kept)
        if not overlaps:
            kept.append((start, end, text))
    kept.sort(key=lambda x: x[0])
    return kept


def extract_findings_from_sentence(
    sentence_text: str,
    sentence_start: int = 0,
    section: str = "findings",
    uid: int | None = None,
) -> list[dict[str, Any]]:
    """Extract all target finding mentions from a single sentence.

    Character spans (`span_start`, `span_end`) are returned relative to the
    parent `clean_text` by adding `sentence_start`.
    """
    clauses = _split_clauses_with_offsets(sentence_text)
    mentions: list[dict[str, Any]] = []
    seen_findings: set[str] = set()

    for finding, patterns in FINDING_PATTERNS.items():
        raw_spans: list[tuple[int, int, str]] = []
        for pat in patterns:
            for match in pat.finditer(sentence_text):
                raw_spans.append((match.start(), match.end(), match.group(0)))

        for m_start, m_end, matched_term in _deduplicate_spans(raw_spans):
            c_start, _, c_text = _find_clause_for_span(clauses, m_start, m_end)
            rel_start = m_start - c_start
            rel_end = m_end - c_start

            status, is_past = _classify_mention(c_text, rel_start, rel_end)
            laterality = _infer_laterality(finding, c_text, rel_start, rel_end)

            seen_findings.add(finding)
            mentions.append(
                {
                    "uid": uid,
                    "finding": finding,
                    "status": status,
                    "laterality": laterality,
                    "evidence_sentence": sentence_text,
                    "section": section,
                    "matched_term": matched_term,
                    "span_start": sentence_start + m_start,
                    "span_end": sentence_start + m_end,
                    "is_template_normal": False,
                    "is_past_mention": is_past,
                    "extractor_version": EXTRACTOR_VERSION,
                }
            )

    # Apply explicit template-normal rules only for findings not already matched
    # in this sentence (avoids double-counting 'No consolidation; lungs are clear').
    for finding, patterns in TEMPLATE_NORMAL_PATTERNS.items():
        if finding in seen_findings:
            continue
        for pat in patterns:
            match = pat.search(sentence_text)
            if match:
                mentions.append(
                    {
                        "uid": uid,
                        "finding": finding,
                        "status": "absent",
                        "laterality": "unspecified",
                        "evidence_sentence": sentence_text,
                        "section": section,
                        "matched_term": match.group(0),
                        "span_start": sentence_start + match.start(),
                        "span_end": sentence_start + match.end(),
                        "is_template_normal": True,
                        "is_past_mention": False,
                        "extractor_version": EXTRACTOR_VERSION,
                    }
                )
                seen_findings.add(finding)
                break

    mentions.sort(key=lambda m: (m["span_start"], m["finding"]))
    return mentions


def extract_findings_for_study(study: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract all finding mentions across every sentence in a cleaned study record."""
    if not study.get("has_report_text", True):
        return []

    uid = int(study["uid"])
    all_mentions: list[dict[str, Any]] = []
    for sent in study.get("sentences", []):
        sent_mentions = extract_findings_from_sentence(
            sentence_text=sent["text"],
            sentence_start=int(sent["start"]),
            section=str(sent.get("section", "findings")),
            uid=uid,
        )
        all_mentions.extend(sent_mentions)
    return all_mentions


def aggregate_study_finding_status(mentions: list[dict[str, Any]]) -> str:
    """Aggregate multiple mention-level extractions for one (uid, finding) pair.

    Rules (documented for Phase 2 / Phase 3 / Phase 7):
    - 'not_mentioned': no mentions exist for this finding in the study.
    - 'present': at least one non-past mention has status == 'present' (e.g.
      'Right lung is clear' + 'Left basilar airspace disease' -> 'present').
    - 'absent': ALL mentions have status == 'absent'.
    - 'uncertain': no non-past 'present' mention, and ALL mentions have
      status == 'uncertain' (including past-only mentions). Because there is no
      contradiction with an 'absent' mention, study status remains 'uncertain'.
    - 'conflict': mixed 'absent' and 'uncertain' mentions (neither all-absent
      nor all-uncertain, and no non-past 'present' mention).
    """
    if not mentions:
        return "not_mentioned"

    has_non_past_present = any(
        m["status"] == "present" and not m.get("is_past_mention", False)
        for m in mentions
    )
    if has_non_past_present:
        return "present"

    statuses = {m["status"] for m in mentions}
    if statuses == {"absent"}:
        return "absent"
    if statuses == {"uncertain"}:
        return "uncertain"
    return "conflict"


def aggregate_study_findings(
    mentions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate all mentions for a single study into per-finding study summaries."""
    by_finding: dict[str, list[dict[str, Any]]] = {}
    for m in mentions:
        by_finding.setdefault(m["finding"], []).append(m)

    summary: dict[str, dict[str, Any]] = {}
    for finding, f_mentions in by_finding.items():
        status = aggregate_study_finding_status(f_mentions)
        statuses_seen = sorted({m["status"] for m in f_mentions})
        has_contradictory_absent = (
            status == "present" and "absent" in statuses_seen
        )

        # Aggregate laterality from mentions matching the winning status (or all if conflict)
        relevant = [m for m in f_mentions if m["status"] == status] or f_mentions
        lats = {m["laterality"] for m in relevant if m["laterality"] != "unspecified"}
        if "bilateral" in lats or ("left" in lats and "right" in lats):
            laterality = "bilateral"
        elif "left" in lats:
            laterality = "left"
        elif "right" in lats:
            laterality = "right"
        else:
            laterality = "unspecified"

        summary[finding] = {
            "finding": finding,
            "status": status,
            "laterality": laterality,
            "mention_count": len(f_mentions),
            "statuses_seen": statuses_seen,
            "has_contradictory_absent": has_contradictory_absent,
            "extractor_version": f_mentions[0]["extractor_version"],
        }
    return summary


def naive_keyword_extract_study(study: dict[str, Any]) -> dict[str, str]:
    """Baseline (Phase 7): naive keyword match ignoring negation/uncertainty.

    Returns a dict mapping each supported finding to 'present' if any synonym
    matches anywhere in clean_text, else 'not_mentioned'.
    """
    text = study.get("clean_text", "") if study.get("has_report_text", True) else ""
    result: dict[str, str] = {}
    for finding, patterns in FINDING_PATTERNS.items():
        matched = any(pat.search(text) for pat in patterns)
        result[finding] = "present" if matched else "not_mentioned"
    return result
