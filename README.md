# Report-to-Cohort (Mini Project Q Discover)

> **Research prototype. Not a diagnostic device. Outputs are not diagnoses.**

## What It Is and Why
Training medical imaging AI models requires thousands of clinician-labelled studies, which is slow and expensive, yet hospital radiology reports already contain rich free-text findings that naive keyword search fails to mine because of **negation** (e.g., *"no pneumothorax"* accounts for >95% of pneumothorax mentions) and **uncertainty**. **Report-to-Cohort** is a learning prototype inspired by the publicly described "Discover" stage of Drongo AI's Project Q: a user enters a plain-English cohort query, sees the structured interpretation transparently as editable chips, retrieves matching chest X-ray studies via hybrid BM25 + dense search with highlighted evidence spans and thumbnails, reviews findings in a human-in-the-loop layer that keeps AI output strictly separate from approved labels, and measures extraction accuracy honestly on 80 unseen hand-labelled reports.

## What It Is Not
- **Not a diagnostic tool or clinical device.** Outputs are research metadata derived from report text, never diagnoses.
- **Not a copy of Project Q / Agent Q.** We do not know how Drongo AI's internal platform is built and make no claim to replicate it.
- **Public data only.** Uses zero proprietary data, assets, or branding.

## Dataset and Licence
- **Dataset:** Indiana University Chest X-ray Collection (Open-I, Kaggle copy: `indiana_reports.csv` — 3,851 studies; `indiana_projections.csv` — 7,466 images; `images.zip` — normalized PNG chest X-rays).
- **Licence:** [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/) — non-commercial research/learning use with attribution to the Indiana University / NLM Open-I collection.
- **Data quirks handled explicitly:** 25 studies missing both `findings` and `impression` (flagged `has_report_text=False` with an explicit placeholder); 162 studies without a `Frontal` view (fall back to `Lateral` with `default_projection` recorded); 1,780 studies containing `XXXX` de-identification tokens (preserved with `has_xxxx=True`); `MeSH`/`Problems` columns treated strictly as weak signals, never as ground truth.

## Architecture

```text
indiana_reports.csv + indiana_projections.csv
        │
        ▼  Phase 1 (src/parsing.py)
Cleaned studies JSONL (3,851 studies, 22,383 offset-exact sentences)
        │
        ├──▶ Phase 2 (src/extract.py, rules_v1.2 frozen)
        │       NegEx-style negation, uncertainty, template normals, laterality
        │       └──▶ SQLite (data/cohort.db):
        │              • studies
        │              • ai_findings       (immutable AI extractions)
        │              • study_findings    (study-level aggregated status)
        │              • approved_labels   (separate human Accept/Reject log)
        │
        └──▶ Phase 3 (src/index.py)
                BM25Okapi + all-MiniLM-L6-v2 (384-dim) in FAISS IndexFlatIP
                        │
Plain-English Query ──▶ Phase 4 (src/query.py: gemini-3.8-flash JSON + rules_fallback)
                        │
                        ▼  Editable Interpretation Chips (app.py)
                Hybrid RRF (k=60) + SQLite Structured Filters
                        │
                        ▼  Phases 5, 6 & 9 (src/cohort.py + app.py)
                Cohort Table + <mark> Evidence + Zip Thumbnails
                + Optional [uid]-Grounded Summary (refuses if empty)
                + Human Accept/Reject Review Layer (approved_labels)
```

## How to Run

### 1. Environment setup
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Place `indiana_reports.csv`, `indiana_projections.csv`, and `images.zip` (or extracted `images/images_normalized/*.png`) inside `data/` (git-ignored). For live Gemini query interpretation and grounded summaries, put `GOOGLE_API_KEY=...` in `.env` (git-ignored; the app also works offline via `rules_fallback`).

### 2. Run each pipeline stage (one command each)
```bash
# Phase 0: Audit raw CSVs
.venv/bin/python scripts/audit_data.py

# Phase 1: Parse, clean, and split sentences with exact character offsets
.venv/bin/python scripts/run_parsing.py

# Phase 2: Extract structured findings into SQLite (rules_v1.2)
.venv/bin/python scripts/run_extraction.py

# Phase 3: Build BM25 + FAISS dense index
.venv/bin/python scripts/build_index.py

# Phase 4: Evaluate query interpreter (18 benchmark queries; add --live for Gemini)
.venv/bin/python scripts/eval_query_parser.py --live

# Phase 7: Regenerate all evaluation metrics, negation disagreements, and chart
.venv/bin/python scripts/run_eval.py

# Run full unit & integration test suite (71 tests)
.venv/bin/pytest -v

# Launch the Streamlit app
.venv/bin/streamlit run app.py
```

## Phase 7 Evaluation Results

Evaluated on **80 unseen hand-labelled studies** (`data/eval_labelled.csv`, `seed=42`) after **programmatically excluding all 175 UIDs seen during Phases 0–5** (`results/eval_excluded_uids.json`) and freezing the rule extractor at git tag **`rules-v1.2-frozen`** (`d96e918`). Every number below is generated directly by `.venv/bin/python scripts/run_eval.py` (`results/eval_metrics.csv`):

| Finding (present / absent) | Naive Keyword F1 | Frozen `rules_v1.2` F1 | `gemini-3.8-flash` F1 |
| :--- | :---: | :---: | :---: |
| `pleural_effusion` (5 / 43) | 0.1818 | **0.9091** | **0.9091** |
| `pneumothorax` (1 / 44) | 0.0426 | 0.0000 | **1.0000** |
| `cardiomegaly` (16 / 54) | 0.9697 | **1.0000** | **1.0000** |
| `consolidation_or_pneumonia` (6 / 57) | 0.2400 | **0.8571** | 0.8000 |
| `pulmonary_nodule_or_mass` (3 / 7) | 0.3750 | **0.6667** | 0.3750 |
| `atelectasis` (8 / 1) | 0.7273 | 0.8235 | **0.9412** |
| **MICRO_AVG (39 / 206)** | **0.3498** *(P=0.212, R=1.000)* | **0.8810** *(P=0.822, R=0.949)* | **0.8409** *(P=0.755, R=0.949)* |
| **4-Class Exact Accuracy** | **53.8%** | **91.0%** | **93.5%** |

![Phase 7 F1 Comparison](results/eval_f1_comparison.png)

*Query interpretation benchmark (Phase 4, 18 queries):* **18/18 (100.0%)** on `rules_fallback` and **18/18 (100.0%)** on live `gemini-3.8-flash`.

## Failure Analysis (Real Examples)
Full details in [results/error_analysis.md](results/error_analysis.md) and [results/negation_disagreements.csv](results/negation_disagreements.csv) (206 negation disagreement rows):
1. **Temporal-cue false trigger in `rules_v1.2` (`uid=3694`, `pneumothorax`):** *"Small residual left apical pneumothorax has increased slightly in size the prior exam..."* — the word `"prior"` inside `"the prior exam"` fell within the 45-char post-window of `_PAST_MENTION_RE`, flipping a real, enlarging pneumothorax to `uncertain` (causing `0.00` F1 on the 1 unseen pneumothorax case).
2. **Preposition gap in pseudo-negation (`uid=3103`, `atelectasis`):** *"redemonstration without significant interval change of mild subsegmental atelectasis"* — regex matched `...change in` but not `...change of`, so `"without"` negated a `present` finding.
3. **Uncaptured phrasing variants (`uid=3997`, `uid=2268`):** `"does not look like an acute infiltrate"` and `"Suspicion for ... bilateral pleural effusions"` were missed by `rules_v1.2` (both handled accurately by `gemini-3.8-flash`).
4. **LLM taxonomy boundary on calcified granulomas (`pulmonary_nodule_or_mass`):** Across 7 unseen reports (`uid=1943, 3097, 3356, 334, 2847, 1357, 711`), `gemini-3.8-flash` mapped benign calcified granulomas to `pulmonary_nodule_or_mass = present`, lowering LLM precision to `0.2308` even when explicit nodule negation appeared (`uid=3097`).

## Limitations
- **Small hand-labelled evaluation set:** 80 unseen reports (with only 1 `present` pneumothorax and 3 `present` nodule/mass cases after excluding 175 previously seen UIDs) means per-finding F1 on rare classes has wide confidence intervals.
- **Rule coverage & sentence-level scope:** Rules only cover 6 structured findings and operate within single sentences; `'X or Y'` differential hedges, cross-sentence resolution, and `XXXX`-masked cues remain hard edge cases.
- **English-only & single US public dataset:** Open-I (Indiana University, ~2013–2016) does not represent Indian clinical reporting templates, abbreviations, scanner diversity, or disease prevalence (e.g., tuberculosis burden).
- **Single-annotator ground truth:** Labels were created by a student (not a board-certified radiologist) solely to evaluate report-text extraction, not clinical truth on the X-ray pixels.

## Future Work
- **Hybrid rule + LLM adjudication:** Run fast zero-cost rules first and invoke an LLM only on `uncertain`/`conflict` mentions or low-confidence clauses.
- **Versioned cohort manifest export:** Export a reproducible JSON manifest (query, edited filters, `rules_v1.2` version, seed, timestamps, and per-study AI vs approved lineage).
- **Visual similarity & QA flags:** Add pretrained image embeddings (e.g., DINOv2 / ResNet) in FAISS for duplicate/similar-case search and automated image-orientation quality checks.
- **Multi-reviewer adjudication:** Track inter-annotator agreement across multiple reviewers in `approved_labels`.
