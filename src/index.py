"""Phase 3: Hybrid BM25 + dense FAISS retrieval with Reciprocal Rank Fusion (RRF)
and SQLite structured finding filters.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Prevent macOS OpenMP/MPS segfaults when torch and faiss-cpu coexist in one process.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.extract import FINDING_PATTERNS, SUPPORTED_FINDINGS
from src.parsing import load_cleaned_studies
from src.store import DEFAULT_DB_PATH, get_connection

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR = Path("data/index")
RRF_K = 60

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {"a", "an", "and", "are", "at", "by", "for", "in", "is", "no", "of", "on", "or", "the", "to", "with"}
)


@dataclass(frozen=True)
class StructuredConstraint:
    """One structured filter constraint applied against SQLite study_findings."""

    finding: str
    status: str = "present"  # 'present', 'absent', 'uncertain', 'either'
    laterality: str | None = None  # 'left', 'right', 'bilateral', or None (any)

    def validate(self) -> None:
        if self.finding not in SUPPORTED_FINDINGS:
            raise ValueError(f"Unsupported finding: {self.finding!r}")
        if self.status not in ("present", "absent", "uncertain", "either"):
            raise ValueError(f"Unsupported status: {self.status!r}")
        if self.laterality not in (None, "left", "right", "bilateral", "unspecified"):
            raise ValueError(f"Unsupported laterality: {self.laterality!r}")


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    bm25_order: list[int],
    dense_order: list[int],
    k: int = RRF_K,
) -> dict[int, float]:
    """Combine two ranked lists of study uids using Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for rank, uid in enumerate(bm25_order, start=1):
        scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + rank)
    for rank, uid in enumerate(dense_order, start=1):
        scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + rank)
    return scores


def _load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME):
    """Load local SentenceTransformer model on CPU (offline-first if cached)."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device="cpu")


def build_hybrid_index(
    cleaned_jsonl: Path = Path("data/cleaned_studies.jsonl"),
    index_dir: Path = DEFAULT_INDEX_DIR,
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Build and persist BM25 + FAISS dense embedding indices over study clean_text."""
    import faiss
    from rank_bm25 import BM25Okapi

    studies = load_cleaned_studies(cleaned_jsonl)
    uids = [int(s["uid"]) for s in studies]
    texts = [str(s["clean_text"]) for s in studies]

    # 1. BM25 index
    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    # 2. Dense embeddings (L2-normalized -> inner product == cosine similarity)
    model = _load_embedding_model(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    dim = int(embeddings.shape[1])
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)

    # 3. Persist to disk
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(faiss_index, str(index_dir / "studies.faiss"))
    with (index_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)
    meta = {
        "model_name": model_name,
        "num_studies": len(uids),
        "embedding_dim": dim,
        "rrf_k": RRF_K,
        "uids": uids,
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "num_studies": len(uids),
        "embedding_dim": dim,
        "model_name": model_name,
        "index_dir": str(index_dir),
    }


def filter_uids_by_constraints(
    conn: sqlite3.Connection,
    constraints: list[StructuredConstraint],
    all_uids: list[int],
) -> set[int]:
    """Apply structured finding constraints against SQLite study_findings.

    Notes on semantics:
    - status='present': study_findings.status == 'present' (and optional laterality match;
      'bilateral' matches 'left' or 'right' queries? No — keep exact laterality match
      plus allow 'bilateral' to satisfy 'bilateral' only, or document clearly: exact match
      on study_findings.laterality when laterality is specified, OR checking ai_findings
      mentions for that laterality so a study with bilateral effusion is not missed if
      desired. Here we match exact laterality OR 'bilateral' when querying 'left'/'right'.)
    - status='absent': study_findings.status == 'absent' (explicitly negated in report).
    - status='uncertain': study_findings.status == 'uncertain'.
    - status='either': any mention in study_findings (present, absent, uncertain, conflict).
    """
    if not constraints:
        return set(all_uids)

    allowed: set[int] | None = None
    for c in constraints:
        c.validate()
        if c.status == "either":
            rows = conn.execute(
                "SELECT uid FROM study_findings WHERE finding = ?",
                (c.finding,),
            ).fetchall()
        elif c.laterality and c.laterality != "unspecified":
            # For left/right queries, accept exact match or bilateral; for bilateral, exact match.
            if c.laterality in ("left", "right"):
                rows = conn.execute(
                    """
                    SELECT uid FROM study_findings
                    WHERE finding = ? AND status = ? AND laterality IN (?, 'bilateral')
                    """,
                    (c.finding, c.status, c.laterality),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT uid FROM study_findings
                    WHERE finding = ? AND status = ? AND laterality = ?
                    """,
                    (c.finding, c.status, c.laterality),
                ).fetchall()
        else:
            rows = conn.execute(
                "SELECT uid FROM study_findings WHERE finding = ? AND status = ?",
                (c.finding, c.status),
            ).fetchall()

        matched_uids = {int(r["uid"]) for r in rows}
        allowed = matched_uids if allowed is None else (allowed & matched_uids)
        if not allowed:
            return set()

    return allowed if allowed is not None else set(all_uids)


def _highlight_sentence(sentence: str, terms: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Return sentence with [[matched]] markers and exact (start, end) character spans."""
    spans: list[tuple[int, int]] = []
    for term in terms:
        if not term:
            continue
        for m in re.finditer(re.escape(term), sentence, re.IGNORECASE):
            spans.append((m.start(), m.end()))

    if not spans:
        return sentence, []

    # Merge overlapping spans
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    # Build highlighted string
    out_parts: list[str] = []
    cursor = 0
    for s, e in merged:
        out_parts.append(sentence[cursor:s])
        out_parts.append(f"[[{sentence[s:e]}]]")
        cursor = e
    out_parts.append(sentence[cursor:])
    return "".join(out_parts), merged


class HybridRetriever:
    """Loads persisted BM25 + FAISS indices and executes hybrid + structured search."""

    def __init__(
        self,
        index_dir: Path = DEFAULT_INDEX_DIR,
        db_path: Path = DEFAULT_DB_PATH,
        model: Any | None = None,
    ) -> None:
        import faiss

        self.index_dir = index_dir
        self.db_path = db_path

        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        self.uids: list[int] = [int(u) for u in meta["uids"]]
        self.model_name: str = meta["model_name"]
        self.rrf_k: int = int(meta.get("rrf_k", RRF_K))

        with (index_dir / "bm25.pkl").open("rb") as f:
            self.bm25 = pickle.load(f)
        self.faiss_index = faiss.read_index(str(index_dir / "studies.faiss"))
        self.model = model if model is not None else _load_embedding_model(self.model_name)

    def _build_ranking_query(
        self, free_text: str, constraints: list[StructuredConstraint]
    ) -> str:
        """Build ranking query text from free_text plus positive structured constraints."""
        parts: list[str] = []
        if free_text.strip():
            parts.append(free_text.strip())
        for c in constraints:
            if c.status in ("present", "uncertain", "either"):
                label = c.finding.replace("_", " ")
                if c.laterality and c.laterality != "unspecified":
                    parts.append(f"{c.laterality} {label}")
                else:
                    parts.append(label)
        if not parts:
            # All constraints are 'absent' with no free text -> use finding names neutrally
            parts = [c.finding.replace("_", " ") for c in constraints]
        return " ".join(parts).strip()

    def search(
        self,
        free_text: str = "",
        constraints: list[StructuredConstraint] | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Run hybrid BM25 + dense RRF retrieval, then apply SQLite structured filters."""
        constraints = constraints or []
        conn = get_connection(self.db_path)
        try:
            allowed_uids = filter_uids_by_constraints(conn, constraints, self.uids)
            if not allowed_uids:
                return {
                    "total_matches": 0,
                    "keyword_match_count": 0,
                    "results": [],
                    "ranking_query": self._build_ranking_query(free_text, constraints),
                }

            ranking_query = self._build_ranking_query(free_text, constraints)
            keyword_match_count = len(allowed_uids)
            if ranking_query:
                # BM25 scores over all studies
                q_tokens = tokenize(ranking_query)
                bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
                bm25_idx = np.argsort(-bm25_scores, kind="mergesort")
                bm25_order = [self.uids[int(i)] for i in bm25_idx]
                bm25_rank_map = {u: r for r, u in enumerate(bm25_order, start=1)}

                # Count how many allowed studies actually match free-text content keywords (BM25 > 0)
                if free_text.strip():
                    ft_tokens = [t for t in tokenize(free_text) if t not in _STOPWORDS] or tokenize(free_text)
                    ft_scores = np.asarray(self.bm25.get_scores(ft_tokens), dtype=np.float32)
                    keyword_match_count = sum(
                        1
                        for i, u in enumerate(self.uids)
                        if u in allowed_uids and float(ft_scores[i]) > 0.0
                    )
                else:
                    keyword_match_count = sum(
                        1
                        for i, u in enumerate(self.uids)
                        if u in allowed_uids and float(bm25_scores[i]) > 0.0
                    )

                # Dense FAISS search over all studies
                q_emb = self.model.encode(
                    [ranking_query],
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                ).astype(np.float32)
                dense_scores_arr, dense_idx_arr = self.faiss_index.search(
                    q_emb, len(self.uids)
                )
                dense_order = [self.uids[int(i)] for i in dense_idx_arr[0]]
                dense_rank_map = {u: r for r, u in enumerate(dense_order, start=1)}
                dense_score_map = {
                    self.uids[int(i)]: float(s)
                    for i, s in zip(dense_idx_arr[0], dense_scores_arr[0])
                }

                rrf_scores = reciprocal_rank_fusion(
                    bm25_order, dense_order, k=self.rrf_k
                )
            else:
                bm25_rank_map = {}
                dense_rank_map = {}
                dense_score_map = {}
                rrf_scores = {u: 0.0 for u in allowed_uids}

            # Filter to allowed_uids and sort deterministically by (-rrf_score, uid)
            ranked_uids = sorted(
                allowed_uids,
                key=lambda u: (-rrf_scores.get(u, 0.0), u),
            )
            top_uids = ranked_uids[:top_k]

            results = self._hydrate_results(
                conn=conn,
                top_uids=top_uids,
                constraints=constraints,
                free_text=free_text,
                rrf_scores=rrf_scores,
                bm25_rank_map=bm25_rank_map,
                dense_rank_map=dense_rank_map,
                dense_score_map=dense_score_map,
            )
            return {
                "total_matches": len(ranked_uids),
                "keyword_match_count": int(keyword_match_count),
                "results": results,
                "ranking_query": ranking_query,
            }
        finally:
            conn.close()

    def _hydrate_results(
        self,
        conn: sqlite3.Connection,
        top_uids: list[int],
        constraints: list[StructuredConstraint],
        free_text: str,
        rrf_scores: dict[int, float],
        bm25_rank_map: dict[int, int],
        dense_rank_map: dict[int, int],
        dense_score_map: dict[int, float],
    ) -> list[dict[str, Any]]:
        """Fetch study text, highlighted evidence sentences, structured findings, and thumbnails."""
        constraint_findings = {c.finding for c in constraints}
        query_tokens = [t for t in tokenize(free_text) if len(t) >= 3]
        results: list[dict[str, Any]] = []

        for uid in top_uids:
            study_row = conn.execute(
                "SELECT uid, clean_text, thumbnail_rel_path, default_projection, has_xxxx FROM studies WHERE uid = ?",
                (uid,),
            ).fetchone()
            if study_row is None:
                continue

            sf_rows = conn.execute(
                """
                SELECT finding, status, laterality, mention_count, has_contradictory_absent, extractor_version
                FROM study_findings
                WHERE uid = ?
                ORDER BY finding
                """,
                (uid,),
            ).fetchall()

            ai_rows = conn.execute(
                """
                SELECT id, finding, status, laterality, evidence_sentence, section,
                       matched_term, span_start, span_end, is_template_normal,
                       is_past_mention, extractor_version
                FROM ai_findings
                WHERE uid = ?
                ORDER BY span_start
                """,
                (uid,),
            ).fetchall()

            # Pick best evidence sentences:
            # 1. If free_text terms exist, include the best matching sentence from clean_text.
            # 2. Prioritize positive/uncertain constraint mentions over absent constraint mentions.
            evidence_items: list[dict[str, Any]] = []
            seen_sents: set[str] = set()

            if query_tokens:
                # Find sentence in clean_text with highest query_token overlap
                best_sent = None
                best_hits = 0
                for raw_sent in re.split(r"(?<=[.!?])\s+|\n+", str(study_row["clean_text"])):
                    s_clean = re.sub(r"^(?:Findings|Impression):\s*", "", raw_sent.strip())
                    if not s_clean:
                        continue
                    s_low = s_clean.lower()
                    hits = sum(1 for tok in query_tokens if tok in s_low)
                    if hits > best_hits:
                        best_hits = hits
                        best_sent = s_clean
                if best_sent and best_hits > 0:
                    seen_sents.add(best_sent)
                    highlighted, spans = _highlight_sentence(best_sent, query_tokens)
                    evidence_items.append(
                        {
                            "sentence": best_sent,
                            "highlighted": highlighted,
                            "spans": spans,
                            "finding": None,
                            "status": None,
                            "laterality": None,
                            "section": "free_text_match",
                        }
                    )

            positive_findings = {
                c.finding for c in constraints if c.status in ("present", "uncertain", "either")
            }
            absent_findings = {c.finding for c in constraints if c.status == "absent"}

            def _mention_priority(r: sqlite3.Row) -> tuple[int, int]:
                f = r["finding"]
                st = r["status"]
                if f in positive_findings and st in ("present", "uncertain"):
                    return (0, int(r["span_start"]))
                if f in absent_findings and st == "absent":
                    return (1, int(r["span_start"]))
                if f in constraint_findings:
                    return (2, int(r["span_start"]))
                return (3, int(r["span_start"]))

            prioritized_mentions = sorted(ai_rows, key=_mention_priority)

            for r in prioritized_mentions:
                if len(evidence_items) >= 3:
                    break
                if not constraint_findings and evidence_items:
                    # Pure free-text query already has its matched sentence
                    break
                sent = r["evidence_sentence"]
                if sent in seen_sents:
                    continue
                seen_sents.add(sent)
                terms = [r["matched_term"]] + query_tokens
                highlighted, spans = _highlight_sentence(sent, terms)
                evidence_items.append(
                    {
                        "sentence": sent,
                        "highlighted": highlighted,
                        "spans": spans,
                        "finding": r["finding"],
                        "status": r["status"],
                        "laterality": r["laterality"],
                        "section": r["section"],
                    }
                )

            # Fallback if study had no ai_findings (pure free-text query)
            if not evidence_items:
                snippet = str(study_row["clean_text"])[:220]
                highlighted, spans = _highlight_sentence(snippet, query_tokens)
                evidence_items.append(
                    {
                        "sentence": snippet,
                        "highlighted": highlighted,
                        "spans": spans,
                        "finding": None,
                        "status": None,
                        "laterality": None,
                        "section": "clean_text",
                    }
                )

            results.append(
                {
                    "uid": uid,
                    "score": round(rrf_scores.get(uid, 0.0), 6),
                    "bm25_rank": bm25_rank_map.get(uid),
                    "dense_rank": dense_rank_map.get(uid),
                    "dense_score": round(dense_score_map.get(uid, 0.0), 4),
                    "matched_evidence": evidence_items,
                    "structured_findings": [dict(r) for r in sf_rows],
                    "ai_mentions": [dict(r) for r in ai_rows],
                    "thumbnail_path": study_row["thumbnail_rel_path"],
                    "default_projection": study_row["default_projection"],
                    "has_xxxx": bool(study_row["has_xxxx"]),
                    "clean_text": study_row["clean_text"],
                }
            )

        return results
