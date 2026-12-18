# Progress Log — Report-to-Cohort

## Phase Status
- [x] **Phase 0: Setup and data audit** — Completed (2026-12-18)
- [x] **Phase 1: Parsing and cleaning** — Completed (2026-12-18)
- [x] **Phase 2: Finding extraction with negation and uncertainty** — Completed (2026-12-18, `rules_v1.2` ready to freeze)
- [x] **Phase 3: Indexing and retrieval** — Completed (2026-12-18)
- [x] **Phase 4: Query interpretation** — Completed (2026-12-18)
- [x] **Phase 5: Cohort view and grounded summary** — Completed (2026-12-18)
- [x] **Phase 6: Review layer (AI vs approved)** — Completed (2026-12-18)
- [x] **Phase 7: Honest evaluation** — Completed (2026-12-18)
- [-] **Phase 8: Optional add-ons** — Skipped (per user request)
- [x] **Phase 9: Streamlit app, README and demo** — Completed (2026-12-18)

---

## Phase 0 Summary & Audit Findings
- **Environment:** Python 3.12.x in `.venv/`, pinned dependencies in `requirements.txt`.
- **Dataset loaded:**
  - `data/indiana_reports.csv`: 3,851 rows × 8 columns (`uid`, `MeSH`, `Problems`, `image`, `indication`, `comparison`, `findings`, `impression`), 0 duplicate `uid`s.
  - `data/indiana_projections.csv`: 7,466 rows × 3 columns (`uid`, `filename`, `projection`), 3,851 unique `uid`s (100% overlap with reports; 1–5 images per study, median 2.0).
- **Key data quirks / surprises to handle in Phase 1+:**
  1. **25 studies have both `findings` and `impression` missing** (489 missing `findings` only; 6 missing `impression` only).
  2. **162 studies have no `Frontal` projection** (3,818 `Frontal`, 3,648 `Lateral` rows total) — default thumbnail logic must fall back to `Lateral` and record the chosen view.
  3. **`image` column in `indiana_reports.csv` is free-text exam metadata**, not an image filename; actual PNG filenames live in `indiana_projections.csv` (`filename`).
  4. **High `XXXX` anonymisation token rate:** present in 1,426 `findings` and 644 `impression` fields.
  5. **Punctuation quirks:** double periods (`..`) and missing trailing periods appear in real reports; sentence splitter must preserve exact character offsets.
  6. **Images not yet downloaded:** `data/images/images_normalized/` is not present yet (CSVs-only mode is sufficient for Phases 0–2; PNGs will be wired in when downloaded).

## Decisions
- Use `/opt/homebrew/bin/python3.12` for `.venv` to meet Python 3.10+ requirement (system `/usr/bin/python3` is 3.9.6).
- Install packages incrementally as phases need them and keep `requirements.txt` pinned via `pip freeze`.
- Keep `data/` git-ignored.
- **Phase 1 (25 empty studies):** Studies missing both `findings` and `impression` (where `indication` and `comparison` are also `NaN`) are kept with `has_report_text=False` and `clean_text="[No findings or impression text available.]"` instead of silently dropping them or leaking auto-coded `MeSH`/`Problems`.
- **Phase 1 (storage format):** Save cleaned studies to `data/cleaned_studies.jsonl` so nested sentence lists (`{sentence_idx, section, text, start, end}`) and image lists stay native JSON without extra dependencies.
- **Phase 1 (thumbnails):** Prefer `Frontal` view sorted deterministically by filename (3,689 studies); fall back to `Lateral` for the 162 studies with no Frontal view, recording `default_projection`.

## Phase 1 Summary
- Implemented `src/parsing.py`, CLI `scripts/run_parsing.py`, and tests `tests/test_parsing.py` (+ `pyproject.toml` for `pytest` import path).
- Generated `data/cleaned_studies.jsonl`: 3,851 studies, 22,383 sentences (avg 5.81/study), 1,780 studies flagged with `has_xxxx=True`.
- Verified all 5 unit + full-dataset offset tests pass (`clean_text[start:end] == sentence["text"]` for all 22,383 sentences).

## Phase 2 Summary
- Implemented NegEx-style extractor (`src/extract.py`, bumped to **`EXTRACTOR_VERSION="rules_v1.2"`** — **ready to freeze** before Phase 7 hand-labelling), SQLite storage (`src/store.py` with `studies`, `ai_findings`, `study_findings`, and separate `approved_labels`), CLIs (`scripts/run_extraction.py`, `scripts/spot_check.py`), and 47 unit tests (`tests/test_extract.py`; 52 total tests passing).
- **`rules_v1.1` → `rules_v1.2` upgrades:**
  1. Immediate `'clear '` before finding term → `absent`; clause-wide `'cleared'`, `'resolved'`, `'no longer'` → `absent`.
  2. `'unchanged'`, `'stable'`, `'persistent'`, `'again noted'`, `'no (significant) change in'` → `present`; `'prior'`, `'previously'`, `'history of'` stay past-uncertain (`is_past_mention=True`).
  3. Uncertainty cues only affect findings *after* the cue (plus `'versus'`/`'vs.'` before or after); post-finding etiology phrases (`suggest`, `suggestive of`, `concerning for`, `compatible with`) do not make the finding uncertain.
  4. `'difficult to (completely/entirely) exclude'` → `uncertain`.
  5. `'does not appear (to be)'` and `'unlikely'` → `absent`.
  6. `'evaluation for X is limited'` / `'evaluation for X is desired'` → not determinable (skipped).
  7. False-positive guards for `thyroid`/`pericardial`/`pleural`/`chest-wall`/`soft-tissue`/`breast`/`mediastinal` mass.
- **Documented known limitations (`rules_v1.2`):**
  - `'X or Y'` differential hedges (e.g., `"airspace consolidation or effusion"`) remain ambiguous without full syntactic parsing.
  - `'XXXX'`-hidden de-identification tokens can mask negation or uncertainty cues (e.g., `"most XXXX representing"`).
- **Study-level counts (`rules_v1.2`) per finding:**
  - `pleural_effusion`: 142 present | 2,721 absent | 32 uncertain | **2 conflict** (6 present+absent)
  - `pneumothorax`: 22 present | 2,598 absent | 2 uncertain | **1 conflict** (0 present+absent)
  - `cardiomegaly`: 288 present | 1,700 absent | 25 uncertain | **0 conflict** (1 present+absent)
  - `consolidation_or_pneumonia`: 228 present | 2,931 absent | 52 uncertain | **7 conflict** (31 present+absent)
  - `pulmonary_nodule_or_mass`: 144 present | 196 absent | 19 uncertain | **1 conflict** (12 present+absent)
  - `atelectasis`: 294 present | 13 absent | 79 uncertain | **0 conflict** (1 present+absent)
- **Rule-freeze commitment (anti-leakage):** `rules_v1.2` is ready to freeze before Phase 7 hand-labelling begins. Any post-labelling change must be versioned separately (e.g., `rules_v1.3`) and reported side-by-side with the frozen version.

## Phase 3 Summary
- Built hybrid retrieval engine (`src/index.py`), rule-based query parser (`src/query.py` — also ready as Phase 4 fallback), index builder (`scripts/build_index.py`), search CLI (`scripts/search_cli.py`), 12-query smoke test (`scripts/test_10_queries.py`), and unit/integration tests (`tests/test_index.py`; 57/57 total tests passing).
- Indexed all 3,851 studies in `data/index/` with `BM25Okapi` (`rank_bm25`) + L2-normalized `sentence-transformers/all-MiniLM-L6-v2` (384-dim) in `faiss.IndexFlatIP`, fused via Reciprocal Rank Fusion (`k=60`) and filtered against SQLite `study_findings`.
- Fixed macOS arm64 OpenMP/MPS segfault between `torch` and `faiss-cpu` by pinning `OMP_NUM_THREADS=1` and loading `SentenceTransformer` on `device="cpu"` (builds in 22s).
- Tested 12 diverse queries (negation, laterality, uncertainty, multi-constraint, and unsupported free-text terms); documented known weaknesses (pure free-text queries report `total_matches=3851` since no hard filter applies; anatomical sub-lobar qualifiers like `"lower lobe"` are not yet kept in `free_text` by the simple rule parser — Phase 4 LLM interpreter will handle this cleanly).

## Phase 4 Summary
- Implemented Gemini structured JSON query interpreter (`src/query.py`, default model **`gemini-3.8-flash`**, verified against official Gemini API docs and live `client.models.list()`) using `google-genai` + strict Pydantic `QueryInterpretationSchema` (`Literal` enum over only the 6 supported findings) + automatic `rules_fallback` when API fails, JSON is invalid, or `GOOGLE_API_KEY` is missing.
- Updated `parse_query_rules()` to preserve sub-lobar anatomical modifiers (`lower lobe`, `upper lobe`, `apical`, etc.) in `free_text`, and added `.env.example` + `.env` loader (`GOOGLE_API_KEY` stays git-ignored in `.env`).
- Evaluated on **18 benchmark queries** (`scripts/eval_query_parser.py --live` & `tests/test_query.py`):
  - **Rule-based fallback:** `18/18 (100.0%)`
  - **Live `gemini-3.8-flash`:** `18/18 (100.0%)` (`18/18` live API calls succeeded without fallback).
- Added unit tests for schema validation (rejects invented findings like `emphysema` and malformed JSON) and clean fallback behavior; **62/62 tests passing**.

## Phase 5 Summary
- Built cohort presentation & grounded summary module (`src/cohort.py`), Streamlit cohort UI (`app.py`), live smoke-test (`scripts/test_grounded_summary.py`), and unit tests (`tests/test_cohort.py`; **66/66 tests passing**).
- Implemented zero-extract thumbnail loading (`load_thumbnail_bytes`): checks `data/images/images_normalized/` first, then streams PNGs directly from `data/images.zip` via `zipfile` + Pillow resizing (`<=260px`) with 0 extra disk usage.
- Implemented `generate_grounded_summary()` using `gemini-3.8-flash` (with deterministic `extractive_fallback`): cites `[uid=...]` for every claim, validates cited UIDs against the retrieved set, and **refuses without calling the LLM** when the retrieved cohort is empty.
- Streamlit UI (`app.py`) displays the required non-diagnostic notice, dataset stats sidebar, transparent query interpretation, result count, overview table, optional grounded summary, graceful empty state, and per-study cards with X-ray thumbnails, `<mark>` highlighted evidence, and structured findings.

## Phase 6 Summary
- Wired the human review layer into `src/store.py` (`get_latest_reviews_for_uids`, `get_recent_approved_labels`, `record_review_decision`) and `app.py` (reviewer name input, distinct color-coded badges for `AI-derived, unreviewed` vs `Approved · <reviewer>` vs `Rejected · <reviewer>`, per-mention Accept/Reject buttons, and a separate `approved_labels` audit log panel).
- Added `tests/test_review.py` verifying row-for-row immutability of `ai_findings` before and after multiple Accept/Reject decisions; **68/68 tests passing**.

## Phase 7 Summary (Completed)
- **`rules_v1.2` is formally FROZEN** as git tag **`rules-v1.2-frozen`** (commit `d96e918`) prior to hand-labelling.
- Evaluated 80 unseen hand-labelled reports (`data/eval_labelled.csv`, **175 previously seen UIDs excluded** in `results/eval_excluded_uids.json`) with one reproducible command (`.venv/bin/python scripts/run_eval.py`):
  - **`naive_keyword`:** Micro-F1 = **0.3498** (P=0.2120, R=1.0000, 4-class acc=53.8%)
  - **`rules_rules_v1.2` (frozen):** Micro-F1 = **0.8810** (P=0.8222, R=0.9487, 4-class acc=91.0%)
  - **`llm_gemini-3.8-flash`:** Micro-F1 = **0.8409** (P=0.7551, R=0.9487, 4-class acc=93.5%)
- Saved `results/eval_metrics.csv`, `results/negation_disagreements.csv` (206 rows), `results/eval_f1_comparison.png`, `results/llm_eval_cache_gemini-3.8-flash.json`, and `results/error_analysis.md` (with real UIDs and honest small-sample caveats: `pneumothorax` has only 1 present case in the held-out set).

## Phase 9 Summary (Completed)
- Upgraded `app.py` with **editable query interpretation chips** (edit finding/status/laterality, add/remove filters, edit free-text terms, and re-run immediately), alongside thumbnails streamed from `data/images.zip`, `<mark>` highlighted evidence, optional `[uid]`-grounded summary, AI-vs-Approved human review buttons, and visible non-diagnostic notice.
- Completed `README.md` with all required sections, CC BY-NC-ND 4.0 dataset licence, architecture diagram, one-command stage runners, real Phase 7 metrics table & chart, real failure cases, honest limitations, and future work.
- Created 90-second `docs/demo_script.md` with 3 real working queries + 1 honest failure (`emphysema with cardiomegaly` + held-out `uid=3694`).
- Streamlit app launched on `http://localhost:8501` for Ajay to take screenshots into `results/`. All **71/71 tests passing**.

## Known Issues / Open Items
- Dataset licence from Kaggle & Open-I needs to be verified by Ajay and recorded in `README.md`.
- Full PNG archive (`data/images/images_normalized/`) pending download for thumbnails in UI phases.
