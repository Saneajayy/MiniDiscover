# 90-Second Demo Script — Report-to-Cohort

**Goal:** Walk through the end-to-end "Discover" workflow in 90 seconds using **three real queries that work well** and **one that fails honestly**, grounded in real numbers from our evaluation.

**Setup before starting:**
```bash
.venv/bin/streamlit run app.py
```

---

### 0:00–0:15 — Framing & Non-Diagnostic Notice
* Point to the visible notice banner (`Research prototype. Not a diagnostic device. Outputs are not diagnoses.`) and the sidebar stats (**3,851 Open-I studies**, **12,917 immutable AI mentions**, **`rules_v1.2` frozen**).
* One-line framing: *"This is a learning prototype inspired by the public description of Discover. It searches radiology reports with negation awareness, shows every filter transparently, and separates AI output from human-approved labels."*

---

### 0:15–0:35 — Query 1 (Works Well): Negation + Laterality
* **Type:** `right pleural effusion, no pneumothorax`
* **Show:**
  1. **Editable interpretation chips:** `Pleural Effusion: present (right)` and `Pneumothorax: absent`, with parser path (`gemini:gemini-3.8-flash` or `rules_fallback`).
  2. **Cohort count:** **46 matching studies** (out of 3,851 — naive keyword search fails here because >95% of pneumothorax mentions in Open-I are negated).
  3. **Evidence & Thumbnail:** Top hit `uid=3090` shows the frontal chest X-ray thumbnail streamed directly from `images.zip` and `<mark>` highlighted evidence (*"Right sided pleural effusion."*).
  4. **Live chip edit:** Briefly toggle `Pneumothorax` or remove a chip to show the cohort updates immediately.

---

### 0:35–0:50 — Query 2 (Works Well): Multi-Constraint Exclusion
* **Type:** `cardiomegaly, no pleural effusion, no consolidation`
* **Show:**
  1. Three clean structured chips (`Cardiomegaly: present`, `Pleural Effusion: absent`, `Consolidation / Pneumonia: absent`) returning **148 studies** (e.g., `uid=2208`: *"Persistent cardiomegaly."*).
  2. Open **"Optional: Generate Grounded Cohort Summary"** to show `[uid=...]` citations strictly from retrieved reports.

---

### 0:50–1:05 — Query 3 (Works Well) + Human Review Layer
* **Type:** `left pneumothorax`
* **Show:**
  1. Rare positive cohort: **3 matching studies** (`uid=3945`, `uid=253`, `uid=1525`) with highlighted evidence.
  2. Click **Accept** on one `AI-derived, unreviewed` finding badge → watch the badge turn green (`Approved · Ajay Kumar`), the sidebar **Human review decisions** counter increment, and the separate **`approved_labels`** audit log update — while `ai_findings` remains untouched.

---

### 1:05–1:20 — Query 4 (Fails Honestly): Unsupported Term + Real Rule Edge Case
* **Type:** `emphysema with cardiomegaly`
* **Show the honest failure:**
  1. The UI explicitly warns: *"Unsupported terms outside the 6 structured findings (`emphysema`) are searched via free-text BM25 + dense embeddings, not structured filters."*
  2. Because `emphysema` only re-ranks rather than hard-filtering, the cohort count stays **288** (all cardiomegaly-present studies) and top results like `uid=2208` don't necessarily mention emphysema.
  3. Also mention our **real held-out failure case (`uid=3694`)**: in our 80 unseen hand-labelled reports, `rules_v1.2` missed the 1 unseen pneumothorax because `"the prior exam"` triggered the temporal-past rule (`uncertain` instead of `present`).

---

### 1:20–1:30 — Closing with Honest Numbers
* *"On 80 completely unseen hand-labelled reports (175 seen UIDs excluded, rules frozen at `rules-v1.2-frozen`), naive keyword search got **0.35 F1**, frozen `rules_v1.2` got **0.88 F1**, and `gemini-3.8-flash` got **0.84 F1** (93.5% 4-class accuracy). I'd love to learn how your team handles negation, taxonomy boundaries, and human adjudication at scale."*
