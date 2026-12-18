# Progress Log — Report-to-Cohort

## Phase Status
- [x] **Phase 0: Setup and data audit** — Completed (2026-12-18)
- [ ] **Phase 1: Parsing and cleaning**
- [ ] **Phase 2: Finding extraction with negation and uncertainty**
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

## Known Issues / Open Items
- Dataset licence from Kaggle & Open-I needs to be verified by Ajay and recorded in `README.md`.
- Full PNG archive (`data/images/images_normalized/`) pending download for thumbnails in UI phases.
