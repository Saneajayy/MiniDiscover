"""Phase 0: Data audit script for the Indiana University Chest X-ray (Open-I) dataset.

Prints real columns, row counts, missing-value counts, join checks, anonymisation
('XXXX') statistics, and 5 deterministic sample reports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SEED = 42


def audit_csv(name: str, path: Path) -> pd.DataFrame:
    """Load a CSV and print schema, row count, and missing-value diagnostics."""
    print(f"\n{'=' * 72}")
    print(f"FILE: {name} ({path})")
    print("=" * 72)

    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}")

    df = pd.read_csv(path)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print("\nMissing values per column (NaN or empty/whitespace string):")
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        empty_str_count = 0
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            empty_str_count = int(
                df[col].dropna().astype(str).str.strip().eq("").sum()
            )
        total_missing = null_count + empty_str_count
        pct = (total_missing / len(df) * 100.0) if len(df) else 0.0
        print(
            f"  - {col:15s}: {total_missing:4d} ({pct:5.1f}%) "
            f"[NaN={null_count}, blank={empty_str_count}]"
        )

    if "uid" in df.columns:
        n_unique = int(df["uid"].nunique(dropna=True))
        n_dups = int(df["uid"].duplicated().sum())
        print(f"\nUnique uids: {n_unique} (duplicate uid rows: {n_dups})")

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Open-I chest X-ray CSV files.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing indiana_reports.csv and indiana_projections.csv",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed for deterministic sample report selection.",
    )
    args = parser.parse_args()

    reports_path = args.data_dir / "indiana_reports.csv"
    projections_path = args.data_dir / "indiana_projections.csv"

    reports = audit_csv("indiana_reports.csv", reports_path)
    projections = audit_csv("indiana_projections.csv", projections_path)

    # Cross-table join and dataset-specific checks
    print(f"\n{'=' * 72}")
    print("CROSS-TABLE & QUIRK CHECKS")
    print("=" * 72)

    if "uid" in reports.columns and "uid" in projections.columns:
        rep_uids = set(reports["uid"].dropna())
        proj_uids = set(projections["uid"].dropna())
        only_in_rep = rep_uids - proj_uids
        only_in_proj = proj_uids - rep_uids
        print(f"Reports uids: {len(rep_uids)}")
        print(f"Projections uids: {len(proj_uids)}")
        print(f"uids in reports but NOT in projections: {len(only_in_rep)}")
        print(f"uids in projections but NOT in reports: {len(only_in_proj)}")

        imgs_per_uid = projections.groupby("uid").size()
        print(
            "Images per study (uid): "
            f"min={imgs_per_uid.min()}, median={imgs_per_uid.median():.1f}, "
            f"max={imgs_per_uid.max()}"
        )

    if "projection" in projections.columns:
        print("\nProjection value counts:")
        for val, cnt in projections["projection"].value_counts(dropna=False).items():
            print(f"  - {val}: {cnt}")
        if "uid" in projections.columns:
            frontal_uids = set(
                projections.loc[
                    projections["projection"].astype(str).str.lower() == "frontal",
                    "uid",
                ]
            )
            no_frontal = len(set(reports["uid"].dropna()) - frontal_uids)
            print(f"Studies without a 'Frontal' projection: {no_frontal}")

    # Check both findings and impression missing together
    if "findings" in reports.columns and "impression" in reports.columns:
        both_missing = int(
            (reports["findings"].isna() & reports["impression"].isna()).sum()
        )
        only_findings_missing = int(
            (reports["findings"].isna() & reports["impression"].notna()).sum()
        )
        only_impression_missing = int(
            (reports["findings"].notna() & reports["impression"].isna()).sum()
        )
        print("\nText availability (findings vs impression):")
        print(f"  - Both findings & impression missing: {both_missing}")
        print(f"  - Only findings missing (impression present): {only_findings_missing}")
        print(f"  - Only impression missing (findings present): {only_impression_missing}")

    # Check 'XXXX' anonymisation tokens
    text_cols = [c for c in ["indication", "comparison", "findings", "impression"] if c in reports.columns]
    if text_cols:
        print("\nAnonymisation ('XXXX') token prevalence:")
        for col in text_cols:
            count_xxxx = int(
                reports[col].fillna("").astype(str).str.contains("XXXX", regex=False).sum()
            )
            print(f"  - {col:12s}: {count_xxxx} reports contain 'XXXX'")

    # Check whether image files are already downloaded
    img_dir = args.data_dir / "images" / "images_normalized"
    if img_dir.exists():
        n_png = sum(1 for _ in img_dir.glob("*.png"))
        print(f"\nImage directory found ({img_dir}): {n_png} PNG files")
    else:
        print(f"\nImage directory NOT yet present at {img_dir} (CSVs-only mode for now).")

    # Print 5 deterministic sample reports
    print(f"\n{'=' * 72}")
    print(f"5 SAMPLE REPORTS (seed={args.seed})")
    print("=" * 72)
    sample = reports.sample(n=min(5, len(reports)), random_state=args.seed)
    for idx, row in sample.iterrows():
        print(f"\n--- Sample row_idx={idx} | uid={row.get('uid')} ---")
        for col in reports.columns:
            if col == "uid":
                continue
            val = row[col]
            val_str = "<NaN>" if pd.isna(val) else str(val).replace("\n", " ")
            print(f"  {col}: {val_str}")


if __name__ == "__main__":
    main()
