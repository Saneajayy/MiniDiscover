"""Report-to-Cohort: Final Single-Page Streamlit App (Phase 9).

Features:
- Plain-English search with Gemini (`gemini-3.8-flash`) + deterministic rule fallback.
- Transparent, EDITABLE interpretation chips (edit finding/status/laterality, add/remove
  filters, edit free-text terms, and re-run cohort retrieval immediately).
- Hybrid BM25 + dense FAISS (all-MiniLM-L6-v2) retrieval with Reciprocal Rank Fusion
  and SQLite structured filters.
- Highlighted evidence spans (<mark>), zero-extract X-ray thumbnails from data/images.zip,
  and optional citation-grounded cohort summary (refuses when empty).
- AI-vs-Approved human review layer writing ONLY to `approved_labels` without ever
  altering `ai_findings`.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from src.cohort import (
    format_highlighted_html,
    generate_grounded_summary,
    load_thumbnail_bytes,
)
from src.extract import EXTRACTOR_VERSION, FINDING_DISPLAY_NAMES, SUPPORTED_FINDINGS
from src.index import DEFAULT_INDEX_DIR, HybridRetriever, StructuredConstraint
from src.query import DEFAULT_GEMINI_MODEL, interpret_query
from src.store import (
    DEFAULT_DB_PATH,
    get_connection,
    get_latest_reviews_for_uids,
    get_recent_approved_labels,
    record_review_decision,
)

NOTICE = "Research prototype. Not a diagnostic device. Outputs are not diagnoses."
STATUS_OPTIONS = ["present", "absent", "uncertain", "either"]
LATERALITY_OPTIONS = ["any", "left", "right", "bilateral"]


@st.cache_resource
def get_retriever() -> HybridRetriever:
    return HybridRetriever(index_dir=DEFAULT_INDEX_DIR, db_path=DEFAULT_DB_PATH)


def get_dataset_stats() -> dict[str, int]:
    """Fetch live counts from SQLite (not cached so review counts update immediately)."""
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        n_studies = conn.execute("SELECT COUNT(*) FROM studies").fetchone()[0]
        n_mentions = conn.execute("SELECT COUNT(*) FROM ai_findings").fetchone()[0]
        n_approved = conn.execute("SELECT COUNT(*) FROM approved_labels").fetchone()[0]
        return {
            "studies": int(n_studies),
            "ai_mentions": int(n_mentions),
            "approved_labels": int(n_approved),
        }
    finally:
        conn.close()


def _badge_html(text: str, bg: str, fg: str, border: str) -> str:
    return (
        f'<span style="display:inline-block;padding:2px 8px;margin-right:6px;'
        f'border-radius:12px;font-size:0.8rem;font-weight:600;'
        f'background:{bg};color:{fg};border:1px solid {border};">'
        f"{html.escape(text)}</span>"
    )


def _review_badge(review: dict | None) -> str:
    if review is None:
        return _badge_html("AI-derived, unreviewed", "#fff7e6", "#ad6800", "#ffd591")
    ts = str(review["reviewed_at"])[:19].replace("T", " ")
    if review["decision"] == "accepted":
        return _badge_html(
            f"Approved · {review['reviewer_name']} ({ts}Z)",
            "#f6ffed",
            "#237804",
            "#b7eb8f",
        )
    return _badge_html(
        f"Rejected · {review['reviewer_name']} ({ts}Z)",
        "#fff1f0",
        "#a8071a",
        "#ffa39e",
    )


def _sync_interpretation_state(query: str, use_llm: bool, force: bool = False) -> None:
    """Run query interpreter when query/mode changes and store editable chips in session_state."""
    sig = (query.strip(), bool(use_llm))
    if not force and st.session_state.get("last_parsed_sig") == sig:
        return

    parsed = interpret_query(query, use_llm=use_llm)
    st.session_state["last_parsed_sig"] = sig
    st.session_state["parse_gen"] = st.session_state.get("parse_gen", 0) + 1
    st.session_state["parser_used"] = parsed["parser_used"]
    st.session_state["fallback_reason"] = parsed.get("fallback_reason")
    st.session_state["unsupported_terms"] = list(parsed.get("unsupported_terms", []))
    st.session_state["editable_constraints"] = [
        {
            "finding": c.finding,
            "status": c.status,
            "laterality": c.laterality or "any",
        }
        for c in parsed["constraints"]
    ]
    st.session_state["editable_free_text"] = parsed.get("free_text", "")
    st.session_state["chips_edited"] = False


def render_app() -> None:
    st.set_page_config(
        page_title="Report-to-Cohort (Mini Discover)",
        layout="wide",
    )

    st.title("Report-to-Cohort")
    st.caption(
        "Natural-language cohort discovery over public Open-I chest X-ray radiology reports "
        "(learning prototype inspired by the public description of Discover)."
    )
    st.warning(f"**Notice:** {NOTICE}")

    stats = get_dataset_stats()

    # Sidebar: dataset stats, settings, reviewer identity, and notice
    with st.sidebar:
        st.header("Dataset & Pipeline")
        st.metric("Studies indexed", f"{stats['studies']:,}")
        st.metric("AI finding mentions (immutable)", f"{stats['ai_mentions']:,}")
        st.metric("Human review decisions", f"{stats['approved_labels']:,}")
        st.caption(f"Extractor version: `{EXTRACTOR_VERSION}` (frozen)")
        st.caption(f"LLM model: `{DEFAULT_GEMINI_MODEL}`")
        st.divider()
        reviewer_name = st.text_input("Reviewer name", value="Ajay Kumar")
        use_llm = st.toggle("Use Gemini LLM for query parsing", value=True)
        top_k = st.slider(
            "Max studies to display", min_value=5, max_value=50, value=10, step=5
        )
        st.divider()
        st.info(NOTICE)

    # Search input + re-parse button
    q_col, btn_col = st.columns([5, 1])
    with q_col:
        query = st.text_input(
            "Describe the cohort you want to find (plain English):",
            value="right pleural effusion, no pneumothorax",
            placeholder="e.g., right pleural effusion, no pneumothorax",
        )
    with btn_col:
        st.write("")
        st.write("")
        reparse_clicked = st.button("Interpret Query", width="stretch")

    if not query.strip():
        st.info("Enter a plain-English query above to search radiology reports.")
        return

    _sync_interpretation_state(query, use_llm=use_llm, force=reparse_clicked)

    # --- Transparent & Editable Query Interpretation Chips ---
    st.subheader("Query Interpretation (Editable)")
    parser_label = st.session_state.get("parser_used", "unknown")
    if st.session_state.get("chips_edited"):
        parser_label = f"{parser_label} + manual edits"
    st.caption(f"Parser path: `{parser_label}`")
    if st.session_state.get("fallback_reason"):
        st.caption(f"Fallback reason: {st.session_state['fallback_reason']}")

    unsupported: list[str] = st.session_state.get("unsupported_terms", [])
    if unsupported:
        st.warning(
            f"Unsupported terms outside the 6 structured findings ({', '.join(unsupported)}) "
            "are searched via free-text BM25 + dense embeddings, not structured filters."
        )

    editable_list: list[dict[str, Any]] = st.session_state.get("editable_constraints", [])
    updated_list: list[dict[str, Any]] = []
    remove_idx: int | None = None
    gen = st.session_state.get("parse_gen", 0)

    if editable_list:
        for idx, item in enumerate(editable_list):
            c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
            with c1:
                f_val = st.selectbox(
                    "Finding",
                    options=list(SUPPORTED_FINDINGS),
                    index=list(SUPPORTED_FINDINGS).index(item["finding"]),
                    format_func=lambda k: FINDING_DISPLAY_NAMES.get(k, k),
                    key=f"chip_f_{gen}_{idx}",
                    label_visibility="collapsed" if idx > 0 else "visible",
                )
            with c2:
                s_val = st.selectbox(
                    "Status",
                    options=STATUS_OPTIONS,
                    index=STATUS_OPTIONS.index(item["status"]),
                    key=f"chip_s_{gen}_{idx}",
                    label_visibility="collapsed" if idx > 0 else "visible",
                )
            with c3:
                lat_opts = ["any"] if f_val == "cardiomegaly" else LATERALITY_OPTIONS
                cur_lat = item["laterality"] if item["laterality"] in lat_opts else "any"
                l_val = st.selectbox(
                    "Laterality",
                    options=lat_opts,
                    index=lat_opts.index(cur_lat),
                    key=f"chip_l_{gen}_{idx}",
                    label_visibility="collapsed" if idx > 0 else "visible",
                )
            with c4:
                if idx == 0:
                    st.write("")
                if st.button("✕", key=f"chip_del_{gen}_{idx}", help="Remove this filter"):
                    remove_idx = idx
            updated_list.append({"finding": f_val, "status": s_val, "laterality": l_val})

        if remove_idx is not None:
            updated_list.pop(remove_idx)
            st.session_state["editable_constraints"] = updated_list
            st.session_state["parse_gen"] = gen + 1
            st.session_state["chips_edited"] = True
            st.rerun()
        elif updated_list != editable_list:
            st.session_state["editable_constraints"] = updated_list
            st.session_state["chips_edited"] = True
    else:
        st.caption("No structured finding filters active (searching by free-text semantic + keyword retrieval).")

    # Add filter + edit free-text row
    add_col, ft_col = st.columns([1, 4])
    with add_col:
        st.write("")
        if st.button("+ Add Filter", width="stretch"):
            used = {x["finding"] for x in st.session_state["editable_constraints"]}
            next_f = next((f for f in SUPPORTED_FINDINGS if f not in used), SUPPORTED_FINDINGS[0])
            st.session_state["editable_constraints"].append(
                {"finding": next_f, "status": "present", "laterality": "any"}
            )
            st.session_state["parse_gen"] = gen + 1
            st.session_state["chips_edited"] = True
            st.rerun()
    with ft_col:
        free_text = st.text_input(
            "Free-text semantic terms (optional — refines BM25 + dense ranking):",
            value=st.session_state.get("editable_free_text", ""),
            key=f"free_text_input_{gen}",
        )
        if free_text != st.session_state.get("editable_free_text", ""):
            st.session_state["editable_free_text"] = free_text
            st.session_state["chips_edited"] = True

    # Build final StructuredConstraint list from edited chips
    constraints = [
        StructuredConstraint(
            finding=item["finding"],
            status=item["status"],
            laterality=None if item["laterality"] == "any" else item["laterality"],
        )
        for item in st.session_state.get("editable_constraints", [])
    ]

    # Execute hybrid retrieval + structured SQLite filters
    retriever = get_retriever()
    search_out = retriever.search(
        free_text=free_text,
        constraints=constraints,
        top_k=top_k,
    )
    total_matches = search_out["total_matches"]
    keyword_match_count = search_out.get("keyword_match_count", total_matches)
    results = search_out["results"]

    st.divider()
    if constraints and free_text.strip():
        st.subheader(
            f"Retrieved Cohort ({total_matches:,} match structured filters; "
            f"{keyword_match_count:,} also match free-text keywords — showing top {len(results)})"
        )
    elif not constraints and free_text.strip():
        st.subheader(
            f"Retrieved Cohort (ranked {total_matches:,} studies by semantic + keyword similarity; "
            f"{keyword_match_count:,} contain query keywords — showing top {len(results)})"
        )
    else:
        st.subheader(
            f"Retrieved Cohort ({total_matches:,} matching studies; showing top {len(results)})"
        )

    # Graceful empty-results handling
    if not results:
        st.info(
            "No studies matched all of your active constraints. Try removing a filter "
            "chip or relaxing laterality/status above."
        )
        if st.button("Generate Grounded Cohort Summary"):
            refusal = generate_grounded_summary(query, results=[], use_llm=use_llm)
            st.warning(refusal["summary"])
        return

    # Load latest human review statuses from approved_labels (kept separate from ai_findings)
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        latest_reviews = get_latest_reviews_for_uids(
            conn, [int(r["uid"]) for r in results]
        )
        recent_log = get_recent_approved_labels(conn, limit=30)
    finally:
        conn.close()

    # Optional grounded cohort summary
    with st.expander(
        "Optional: Generate Grounded Cohort Summary (strictly from retrieved reports)",
        expanded=False,
    ):
        st.caption(
            "Summarizes only the retrieved report texts with `[uid=...]` citations. "
            "Never adds external medical facts and refuses when nothing is retrieved."
        )
        if st.button("Generate Grounded Summary", key="gen_summary_btn"):
            with st.spinner("Generating grounded summary from retrieved reports..."):
                summary_out = generate_grounded_summary(
                    query=query,
                    results=results,
                    use_llm=use_llm,
                )
            st.markdown(summary_out["summary"])
            st.caption(
                f"Generator: `{summary_out['generator_used']}` | "
                f"Cited UIDs: {summary_out['cited_uids']}"
            )
            if summary_out["invalid_cited_uids"]:
                st.error(
                    f"Warning: summary cited unexpected UIDs: {summary_out['invalid_cited_uids']}"
                )

    # Compact overview table of studies
    table_rows = []
    for rank, r in enumerate(results, 1):
        n_rev = sum(1 for m in r["ai_mentions"] if m["id"] in latest_reviews)
        sf_summary = ", ".join(
            f"{FINDING_DISPLAY_NAMES.get(sf['finding'], sf['finding'])}: {sf['status']}"
            + (f" ({sf['laterality']})" if sf["laterality"] != "unspecified" else "")
            for sf in r["structured_findings"]
        )
        top_ev = r["matched_evidence"][0]["sentence"] if r["matched_evidence"] else ""
        table_rows.append(
            {
                "Rank": rank,
                "Study UID": r["uid"],
                "RRF Score": r["score"],
                "View": r["default_projection"] or "—",
                "Reviewed Mentions": f"{n_rev}/{len(r['ai_mentions'])}",
                "Structured Findings (AI-derived)": sf_summary or "—",
                "Top Evidence Sentence": top_ev,
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    # Detailed per-study cohort cards with thumbnails, highlighted evidence & review buttons
    st.subheader("Study Evidence, Thumbnails & Human Review Layer")
    st.caption(
        "Every extraction starts as **AI-derived, unreviewed** (`ai_findings`). "
        "Clicking **Accept** or **Reject** writes a timestamped decision to the separate "
        "`approved_labels` table without ever altering `ai_findings`."
    )

    for rank, r in enumerate(results, 1):
        with st.container(border=True):
            c_img, c_body = st.columns([1, 4])
            with c_img:
                thumb = load_thumbnail_bytes(r["thumbnail_path"])
                if thumb:
                    st.image(
                        thumb,
                        caption=f"UID {r['uid']} ({r['default_projection']})",
                        width="stretch",
                    )
                else:
                    st.caption(f"Thumbnail unavailable\n(`{r['thumbnail_path']}`)")

            with c_body:
                st.markdown(
                    f"**#{rank} — Study UID `{r['uid']}`** &nbsp;|&nbsp; "
                    f"RRF `{r['score']:.5f}` (BM25 `#{r['bm25_rank']}`, Dense `#{r['dense_rank']}`, cos `{r['dense_score']:.3f}`)"
                )

                for ev in r["matched_evidence"]:
                    ev_html = format_highlighted_html(ev["sentence"], ev["spans"])
                    st.markdown(f"&bull; {ev_html}", unsafe_allow_html=True)

                if r["ai_mentions"]:
                    st.markdown("**Extracted Findings (AI vs Human Review):**")
                    for m in r["ai_mentions"]:
                        ai_id = int(m["id"])
                        review = latest_reviews.get(ai_id)
                        name = FINDING_DISPLAY_NAMES.get(m["finding"], m["finding"])
                        lat = (
                            f" · {m['laterality']}"
                            if m["laterality"] != "unspecified"
                            else ""
                        )

                        col_desc, col_acc, col_rej = st.columns([5, 1, 1])
                        with col_desc:
                            badge = _review_badge(review)
                            st.markdown(
                                f"{badge} **{name}**: `{m['status']}`{lat} "
                                f"— *\"{m['evidence_sentence']}\"*",
                                unsafe_allow_html=True,
                            )
                        with col_acc:
                            if st.button(
                                "Accept",
                                key=f"acc_{ai_id}_{rank}",
                                width="stretch",
                            ):
                                wconn = get_connection(DEFAULT_DB_PATH)
                                try:
                                    record_review_decision(
                                        wconn,
                                        ai_finding_id=ai_id,
                                        decision="accepted",
                                        reviewer_name=reviewer_name,
                                    )
                                finally:
                                    wconn.close()
                                st.rerun()
                        with col_rej:
                            if st.button(
                                "Reject",
                                key=f"rej_{ai_id}_{rank}",
                                width="stretch",
                            ):
                                wconn = get_connection(DEFAULT_DB_PATH)
                                try:
                                    record_review_decision(
                                        wconn,
                                        ai_finding_id=ai_id,
                                        decision="rejected",
                                        reviewer_name=reviewer_name,
                                    )
                                finally:
                                    wconn.close()
                                st.rerun()

                with st.expander("Full cleaned report text"):
                    st.text(r["clean_text"])

    # Separate Human Review Audit Log
    st.divider()
    with st.expander(
        f"Human Review Audit Log (`approved_labels` table — {stats['approved_labels']} total decisions)",
        expanded=False,
    ):
        if recent_log:
            st.dataframe(pd.DataFrame(recent_log), width="stretch", hide_index=True)
        else:
            st.caption(
                "No human review decisions recorded yet. Click Accept or Reject on any AI finding above."
            )


if __name__ == "__main__":
    render_app()
