# Progress Log — Report-to-Cohort

## Phase Status
- [x] **Phase 0: Setup and data audit** — Completed (2026-12-18)
- [x] **Phase 1: Parsing and cleaning** — Completed (2026-12-18)
- [x] **Phase 2: Finding extraction with negation and uncertainty** — Completed (2026-12-18)
- [ ] **Phase 3: Indexing and retrieval**
- [ ] **Phase 4: Query interpretation**
- [ ] **Phase 5: Cohort view and grounded summary**
- [ ] **Phase 6: Review layer (AI vs approved)**
- [ ] **Phase 7: Honest evaluation**
- [ ] **Phase 8: Optional add-ons**
- [ ] **Phase 9: Streamlit app, README and demo**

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
- Implemented NegEx-style extractor (`src/extract.py`, `EXTRACTOR_VERSION="rules_v1.0"`), SQLite storage (`src/store.py`), CLI (`scripts/run_extraction.py`), and 31 unit tests (`tests/test_extract.py`).
- Populated `data/cohort.db` with 3,851 studies and 12,928 `ai_findings` mentions (2,899 template-normal, 95 past/temporal). `approved_labels` table created separately for Phase 6.
- Per-finding counts (mentions / unique studies):
  - `pleural_effusion`: 210 (134) present | 2,757 (2,729) absent | 67 (51) uncertain
  - `pneumothorax`: 34 (24) present | 2,629 (2,598) absent | 5 (4) uncertain
  - `cardiomegaly`: 392 (274) present | 1,712 (1,701) absent | 62 (56) uncertain
  - `consolidation_or_pneumonia`: 330 (212) present | 3,401 (2,965) absent | 179 (119) uncertain
  - `pulmonary_nodule_or_mass`: 180 (123) present | 353 (210) absent | 87 (70) uncertain
  - `atelectasis`: 374 (281) present | 13 (13) absent | 143 (117) uncertain
- Documented rule choices:
  - Clause splitting on `;` and contrast conjunctions (`but`, `however`, `except`, `although`, etc.) scopes list negation without bleeding past contrasts.
  - Pseudo-negations (`cannot exclude`, `no change in`, etc.) masked before negation matching.
  - Template normals (`lungs are clear` -> `consolidation_or_pneumonia=absent`; `normal heart size` / `cardiomediastinal silhouette is unremarkable` -> `cardiomegaly=absent`) flagged with `is_template_normal=True`.
  - Past/temporal mentions (`previously seen`, `unchanged`, `prior`, `history of`) flagged with `is_past_mention=True` and marked `uncertain` unless explicitly negated/resolved (`absent`).
- Known weakness spotted in real data: dictation typos omitting prepositions (e.g., `uid=3440`: `"Lungs are expanded and clear airspace disease."` missing `"of"`) can cause a false-positive `present` extraction.

## Known Issues / Open Items
- Dataset licence from Kaggle & Open-I needs to be verified by Ajay and recorded in `README.md`.
- Full PNG archive (`data/images/images_normalized/`) pending download for thumbnails in UI phases.
