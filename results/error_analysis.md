# Phase 7 Error Analysis — Report-to-Cohort (80 Unseen Hand-Labelled Studies)

**Evaluation protocol:**
- **Dataset:** 80 unseen, stratified studies (`data/eval_labelled.csv`, `seed=42`) with **175 previously seen UIDs excluded** (`results/eval_excluded_uids.json`).
- **Frozen rules:** `rules_v1.2` (git tag `rules-v1.2-frozen`, commit `d96e918`) — zero post-labelling rule changes.
- **Methods compared:**
  1. `naive_keyword`: synonym regex match ignoring negation/uncertainty.
  2. `rules_rules_v1.2`: frozen NegEx-style rule extractor + study-level aggregation.
  3. `llm_gemini-3.8-flash`: Gemini 3.8 Flash structured 6-finding extraction (`temperature=0.0`, cached in `results/llm_eval_cache_gemini-3.8-flash.json`).

---

## Summary Metrics (Present Detection + 4-Class Exact Accuracy)

| Method | Micro Precision | Micro Recall | **Micro F1** | 4-Class Exact Acc |
| :--- | :---: | :---: | :---: | :---: |
| `naive_keyword` | 0.2120 | 1.0000 | **0.3498** | 0.5375 |
| `rules_rules_v1.2` (frozen) | **0.8222** | 0.9487 | **0.8810** | 0.9104 |
| `llm_gemini-3.8-flash` | 0.7551 | 0.9487 | **0.8409** | **0.9354** |

> **Honest small-sample caveat:** Because all 175 previously seen UIDs (including the 22 seen pneumothorax-present studies) were excluded to prevent leakage, `pneumothorax` has only **1** `present` case in this 80-study held-out set, and `pulmonary_nodule_or_mass` has only **3** `present` cases. Per-finding F1 on those rare classes has very wide variance and should not be over-interpreted.

---

## Real Failure Cases

### 1. Frozen `rules_v1.2` Failure Cases
1. **Temporal-cue false trigger on `prior` (`uid=3694`, `pneumothorax`: gold=`present`, rules=`uncertain`, LLM=`present`):**
   - *Text:* `"Small residual left apical pneumothorax has increased slightly in size the prior exam, now measuring approximately 0.9 cm..."`
   - *Why it failed:* The word `"prior"` in `"the prior exam"` fell within the 45-character post-window of `_PAST_MENTION_RE`, flipping a real, enlarging pneumothorax to `uncertain` (causing `0.00` F1 on the 1 unseen pneumothorax case).
2. **Preposition mismatch in pseudo-negation (`uid=3103`, `atelectasis`: gold=`present`, rules=`absent`, LLM=`present`):**
   - *Text:* `"There is redemonstration without significant interval change of mild subsegmental atelectasis..."`
   - *Why it failed:* `_PSEUDO_NEGATION_RE` matched `"without significant interval change in"` but not `"...of"`, so `"without"` triggered negation.
3. **Uncaptured negation/uncertainty phrasings (`uid=3997`, `uid=2268`):**
   - `uid=3997`: `"This does not look like an acute infiltrate"` → rules missed `"does not look like"` (marked `present`; LLM correctly marked `absent`).
   - `uid=2268`: `"Suspicion for at XXXX XXXX bilateral pleural effusions"` → rules had `"suspicious for"` but not `"suspicion for"` (marked `present`; LLM correctly marked `uncertain`).
4. **Template-normal coverage gap on `cardiomegaly` (4-class acc `68.8%` vs LLM `97.5%`):**
   - Both rules and LLM achieved **1.00 F1** on `cardiomegaly` present detection, but `rules_v1.2` missed some normal-heart templates (e.g., `"Heart size and mediastinal contours are normal"`) and output `not_mentioned` instead of `absent`.

### 2. `gemini-3.8-flash` Failure Cases
1. **Taxonomy boundary on calcified granulomas (`pulmonary_nodule_or_mass` Precision `0.2308` vs rules `0.5000`):**
   - Across 7 unseen reports (`uid=1943, 3097, 3356, 334, 2847, 1357, 711`), reports mentioned **calcified granulomas** (labelled `not_mentioned` or `absent` by the human annotator), which Gemini mapped to `pulmonary_nodule_or_mass = present`. On `uid=3097` (*"Calcified granuloma is present... No XXXX nodules are seen"*), Gemini even overrode the explicit negation of nodules.
2. **Over-hedging on stable/mild findings (`uid=1691`, `uid=3387`):**
   - On `consolidation_or_pneumonia` (`Recall = 0.6667` vs rules `1.0000`), Gemini labelled two `present` cases as `uncertain`.

### 3. Naive Keyword Failure (Negation Collapse)
- Across **206 gold `absent` finding instances**, `naive_keyword` falsely predicted `present` whenever a finding synonym appeared in a negated sentence (e.g., `pleural_effusion` Precision = `0.1000`, `pneumothorax` Precision = `0.0217`, `consolidation_or_pneumonia` Precision = `0.1364`). All 206 negation disagreement rows are saved in `results/negation_disagreements.csv`.
