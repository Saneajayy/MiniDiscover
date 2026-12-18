"""Report-to-Cohort: Streamlit App (Phase 5: Cohort View & Grounded Summary).

Phase 6 will add the AI-vs-Approved human review layer, and Phase 9 will add
editable interpretation chips and final polish.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.cohort import (
    format_highlighted_html,
    generate_grounded_summary,
    load_thumbnail_bytes,
)
from src.extract import EXTRACTOR_VERSION, FINDING_DISPLAY_NAMES
from src.index import DEFAULT_INDEX_DIR, HybridRetriever
from src.query import DEFAULT_GEMINI_MODEL, interpret_query
from src.store import DEFAULT_DB_PATH, get_connection

NOTICE = "Research prototype. Not a diagnostic device. Outputs are not diagnoses."


@st.cache_resource
def get_retriever() -> HybridRetriever:
    return HybridRetriever(index_dir=DEFAULT_INDEX_DIR, db_path=DEFAULT_DB_PATH)


@st.cache_data
def get_dataset_stats() -> dict[str, int]:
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


def render_app() -> None:
    st.set_page_config(
        page_title="Report-to-Cohort (Mini Discover)",
        layout="wide",
    )

    st.title("Report-to-Cohort")
    st.caption(
        "Natural-language cohort discovery over public Open-I chest X-ray radiology reports."
    )
    st.warning(f"**Notice:** {NOTICE}")

    stats = get_dataset_stats()

    # Sidebar: dataset stats, settings, and notice
    with st.sidebar:
        st.header("Dataset & Pipeline")
        st.metric("Studies indexed", f"{stats['studies']:,}")
        st.metric("AI finding mentions", f"{stats['ai_mentions']:,}")
        st.metric("Human review decisions", f"{stats['approved_labels']:,}")
        st.caption(f"Extractor version: `{EXTRACTOR_VERSION}`")
        st.caption(f"LLM model: `{DEFAULT_GEMINI_MODEL}`")
        st.divider()
        use_llm = st.toggle("Use Gemini LLM for query parsing", value=True)
        top_k = st.slider("Max studies to display", min_value=5, max_value=50, value=10, step=5)
        st.divider()
        st.info(NOTICE)

    # Search input
    query = st.text_input(
        "Describe the cohort you want to find (plain English):",
        value="right pleural effusion, no pneumothorax",
        placeholder="e.g., right pleural effusion, no pneumothorax",
    )

    if not query.strip():
        st.info("Enter a plain-English query above to search radiology reports.")
        return

    parsed = interpret_query(query, use_llm=use_llm)
    constraints = parsed["constraints"]
    free_text = parsed["free_text"]
    unsupported = parsed["unsupported_terms"]

    # Transparent query interpretation block
    st.subheader("Query Interpretation")
    col_path, col_chips = st.columns([1, 3])
    with col_path:
        st.markdown(f"**Parser:** `{parsed['parser_used']}`")
        if parsed.get("fallback_reason"):
            st.caption(f"Fallback reason: {parsed['fallback_reason']}")
    with col_chips:
        if constraints:
            chip_parts = []
            for c in constraints:
                label = FINDING_DISPLAY_NAMES.get(c.finding, c.finding)
                lat_part = f" | side={c.laterality}" if c.laterality else ""
                chip_parts.append(f"`{label}: {c.status}{lat_part}`")
            st.markdown(" **Filters:** " + " &nbsp; ".join(chip_parts))
        else:
            st.markdown("**Filters:** *(none — free-text semantic + keyword search only)*")

        if free_text:
            st.markdown(f"**Free-text semantic terms:** `{free_text}`")
        if unsupported:
            st.warning(
                f"Terms outside the 6 structured findings ({', '.join(unsupported)}) "
                "are searched via free-text BM25 + dense embeddings, not structured filters."
            )

    # Execute hybrid retrieval + structured SQLite filters
    retriever = get_retriever()
    search_out = retriever.search(
        free_text=free_text,
        constraints=constraints,
        top_k=top_k,
    )
    total_matches = search_out["total_matches"]
    results = search_out["results"]

    st.divider()
    st.subheader(f"Retrieved Cohort ({total_matches:,} matching studies; showing top {len(results)})")

    # Graceful empty-results handling
    if not results:
        st.info(
            "No studies matched all of your constraints. Try relaxing a laterality "
            "or status filter, or removing one of the findings."
        )
        if st.button("Generate Grounded Cohort Summary"):
            refusal = generate_grounded_summary(query, results=[], use_llm=use_llm)
            st.warning(refusal["summary"])
        return

    # Optional grounded cohort summary
    with st.expander("Optional: Generate Grounded Cohort Summary (strictly from retrieved reports)", expanded=False):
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
                "Structured Findings (AI-derived, unreviewed)": sf_summary or "—",
                "Top Evidence Sentence": top_ev,
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # Detailed per-study cohort cards with thumbnails & highlighted evidence
    st.subheader("Study Evidence & Thumbnails")
    for rank, r in enumerate(results, 1):
        with st.container(border=True):
            c_img, c_body = st.columns([1, 4])
            with c_img:
                thumb = load_thumbnail_bytes(r["thumbnail_path"])
                if thumb:
                    st.image(
                        thumb,
                        caption=f"UID {r['uid']} ({r['default_projection']})",
                        use_container_width=True,
                    )
                else:
                    st.caption(f"Thumbnail unavailable\n(`{r['thumbnail_path']}`)")

            with c_body:
                st.markdown(
                    f"**#{rank} — Study UID `{r['uid']}`** &nbsp;|&nbsp; "
                    f"RRF `{r['score']:.5f}` (BM25 `#{r['bm25_rank']}`, Dense `#{r['dense_rank']}`, cos `{r['dense_score']:.3f}`)"
                )

                # Highlighted evidence sentences
                for ev in r["matched_evidence"]:
                    ev_html = format_highlighted_html(ev["sentence"], ev["spans"])
                    st.markdown(f"&bull; {ev_html}", unsafe_allow_html=True)

                # Structured findings badges (AI-derived, unreviewed)
                if r["structured_findings"]:
                    badges = []
                    for sf in r["structured_findings"]:
                        name = FINDING_DISPLAY_NAMES.get(sf["finding"], sf["finding"])
                        lat = f" · {sf['laterality']}" if sf["laterality"] != "unspecified" else ""
                        badges.append(f"`{name}: {sf['status']}{lat} [AI-derived, unreviewed]`")
                    st.markdown("**Structured findings:** " + " ".join(badges))

                with st.expander("Full cleaned report text"):
                    st.text(r["clean_text"])


if __name__ == "__main__":
    render_app()
