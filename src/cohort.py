"""Phase 5: Cohort presentation helpers, zero-extract zip thumbnails, and grounded summary.

Key principles:
- Thumbnails load from extracted `data/images/images_normalized/` if present, and
  otherwise stream directly from `data/images.zip` via `zipfile` (0 extra disk space).
- Grounded cohort summaries ONLY use retrieved report text, cite exact `[uid=...]`
  identifiers, refuse to answer when nothing is retrieved, and never add external
  medical facts.
"""

from __future__ import annotations

import html
import io
import re
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.query import DEFAULT_GEMINI_MODEL, load_google_api_key

_SUMMARY_SYSTEM_PROMPT = """You are a strictly grounded cohort summarizer for a radiology report search prototype.

RULES (MUST FOLLOW):
1. Use ONLY facts explicitly written in the RETRIEVED REPORTS provided below.
2. Cite the exact source study ID in square brackets like [uid=1234] for EVERY factual statement.
3. Do NOT add external medical knowledge, clinical advice, diagnoses, prevalence estimates, or treatment suggestions.
4. Keep the summary concise (3 to 5 bullet points or 1 short paragraph).
5. Note clearly if reports contain anonymisation tokens ('XXXX') or uncertainty language.
"""

_UID_CITE_RE = re.compile(r"\buid=(\d+)\b")


def _extract_filename(thumbnail_path_or_name: str | None) -> str | None:
    if not thumbnail_path_or_name:
        return None
    return Path(thumbnail_path_or_name).name


@lru_cache(maxsize=256)
def load_thumbnail_bytes(
    thumbnail_path_or_name: str | None,
    data_dir: str = "data",
    max_width: int = 260,
    max_height: int = 260,
) -> bytes | None:
    """Return PNG thumbnail bytes for a study image from disk or directly from images.zip."""
    filename = _extract_filename(thumbnail_path_or_name)
    if not filename:
        return None

    base = Path(data_dir)
    raw_bytes: bytes | None = None

    # 1. Check extracted folder first
    extracted = base / "images" / "images_normalized" / filename
    if extracted.exists():
        raw_bytes = extracted.read_bytes()
    else:
        # 2. Stream directly from data/images.zip (no unzip required)
        zip_path = base / "images.zip"
        if zip_path.exists():
            member_candidates = (
                f"images_normalized/{filename}",
                f"images/images_normalized/{filename}",
                filename,
            )
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    names = set(zf.namelist())
                    for candidate in member_candidates:
                        if candidate in names:
                            raw_bytes = zf.read(candidate)
                            break
            except (zipfile.BadZipFile, OSError):
                return None

    if raw_bytes is None:
        return None

    # Resize to lightweight thumbnail with Pillow
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = img.convert("RGB")
        img.thumbnail((max_width, max_height))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def format_highlighted_html(
    sentence: str, spans: list[tuple[int, int]]
) -> str:
    """Escape HTML safely and wrap matched character spans in <mark> tags."""
    if not spans:
        return html.escape(sentence)

    clean_spans = sorted(
        (max(0, s), min(len(sentence), e)) for s, e in spans if 0 <= s < e
    )
    if not clean_spans:
        return html.escape(sentence)

    parts: list[str] = []
    cursor = 0
    for s, e in clean_spans:
        if s < cursor:
            continue
        parts.append(html.escape(sentence[cursor:s]))
        parts.append(
            f'<mark style="background-color:#ffe58f;padding:0 3px;border-radius:3px;">'
            f"{html.escape(sentence[s:e])}</mark>"
        )
        cursor = e
    parts.append(html.escape(sentence[cursor:]))
    return "".join(parts)


def _extractive_fallback_summary(
    query: str, results: list[dict[str, Any]], max_studies: int = 5
) -> dict[str, Any]:
    """Deterministic grounded summary citing top retrieved studies without LLM."""
    subset = results[:max_studies]
    source_uids = [int(r["uid"]) for r in subset]
    lines = [
        f"Retrieved {len(results)} displayed studies for query `{query}` (showing verbatim evidence from top {len(subset)}):"
    ]
    for r in subset:
        ev = r["matched_evidence"][0]["sentence"] if r.get("matched_evidence") else r["clean_text"][:160]
        lines.append(f"- [uid={r['uid']}]: {ev}")

    return {
        "summary": "\n".join(lines),
        "grounded": True,
        "source_uids": source_uids,
        "cited_uids": source_uids,
        "invalid_cited_uids": [],
        "generator_used": "extractive_fallback",
        "fallback_reason": None,
    }


def generate_grounded_summary(
    query: str,
    results: list[dict[str, Any]],
    use_llm: bool = True,
    model_name: str = DEFAULT_GEMINI_MODEL,
    api_key: str | None = None,
    max_studies: int = 8,
) -> dict[str, Any]:
    """Generate a short cohort summary grounded strictly in retrieved report texts.

    Refuses to answer when `results` is empty (never calls the LLM).
    """
    if not results:
        return {
            "summary": (
                "No studies were retrieved for this query. "
                "Refusing to generate a summary because there is no retrieved report evidence."
            ),
            "grounded": False,
            "source_uids": [],
            "cited_uids": [],
            "invalid_cited_uids": [],
            "generator_used": "refusal_empty_cohort",
            "fallback_reason": None,
        }

    subset = results[:max_studies]
    allowed_uids = {int(r["uid"]) for r in subset}

    if not use_llm:
        out = _extractive_fallback_summary(query, results, max_studies=min(5, max_studies))
        out["fallback_reason"] = "LLM disabled by caller"
        return out

    key = api_key if api_key is not None else load_google_api_key()
    if not key:
        out = _extractive_fallback_summary(query, results, max_studies=min(5, max_studies))
        out["fallback_reason"] = "GOOGLE_API_KEY not found"
        return out

    context_blocks = [
        f"--- STUDY [uid={r['uid']}] ---\n{r['clean_text']}"
        for r in subset
    ]
    prompt = (
        f"USER QUERY: {query}\n"
        f"NUMBER OF RETRIEVED STUDIES PROVIDED: {len(subset)}\n\n"
        "RETRIEVED REPORTS:\n"
        + "\n\n".join(context_blocks)
        + "\n\nWrite a concise grounded cohort summary citing [uid=...] for every claim."
    )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SUMMARY_SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )
        summary_text = (response.text or "").strip()
        if not summary_text:
            raise ValueError("Empty summary response from Gemini")

        cited = sorted({int(m) for m in _UID_CITE_RE.findall(summary_text)})
        invalid = [u for u in cited if u not in allowed_uids]

        return {
            "summary": summary_text,
            "grounded": len(cited) > 0 and len(invalid) == 0,
            "source_uids": sorted(allowed_uids),
            "cited_uids": cited,
            "invalid_cited_uids": invalid,
            "generator_used": f"gemini:{model_name}",
            "fallback_reason": None,
        }
    except Exception as exc:
        out = _extractive_fallback_summary(query, results, max_studies=min(5, max_studies))
        out["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        return out
