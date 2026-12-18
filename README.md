# Report-to-Cohort (Mini Project Q Discover)

> **Research prototype. Not a diagnostic device. Outputs are not diagnoses.**

## What it is and why
Report-to-Cohort is a learning prototype inspired by the publicly described "Discover" stage of Drongo AI's Project Q. It lets a user search public chest X-ray radiology reports in plain English, transparently displays how the query was interpreted, retrieves a cohort of matching studies with highlighted evidence spans, separates AI-derived extractions from human-approved labels, and evaluates negation-aware extraction honestly against a hand-labelled subset.

## What it is not
- Not a diagnostic tool or medical device.
- Not a copy or claim of how Drongo AI's internal Project Q / Agent Q system is built.
- Uses only public data (Indiana University Chest X-ray / Open-I collection).

## Dataset & Licence
- **Dataset:** Indiana University Chest X-ray collection (Open-I, Kaggle copy: `indiana_reports.csv`, `indiana_projections.csv`, and `images/images_normalized/*.png`).
- **Licence:** *Pending user verification from Kaggle and Open-I source pages (to be recorded here).*

## Status
Currently completing **Phase 0: Setup and data audit**. See [PROGRESS.md](PROGRESS.md) for phase-by-phase status, decisions, and known issues.

## How to run (Phase 0)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/audit_data.py
```
