"""Phase 7 (Step 2) CLI: Run 3-way evaluation on data/eval_labelled.csv and save CSV + chart."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval import (
    build_negation_disagreement_table,
    compute_metrics_table,
    load_labelled_csv,
    predict_llm_for_studies,
    predict_naive_for_studies,
    predict_rules_for_studies,
)
from src.extract import EXTRACTOR_VERSION, SUPPORTED_FINDINGS
from src.parsing import load_cleaned_studies
from src.query import DEFAULT_GEMINI_MODEL


def save_f1_chart(metrics_df, out_png: Path) -> None:
    """Save grouped bar chart comparing F1 across methods per finding."""
    import matplotlib.pyplot as plt
    import numpy as np

    findings = list(SUPPORTED_FINDINGS) + ["MICRO_AVG"]
    methods = list(metrics_df["method"].unique())
    x = np.arange(len(findings))
    width = 0.8 / max(1, len(methods))

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, m in enumerate(methods):
        sub = metrics_df[metrics_df["method"] == m].set_index("finding")
        vals = [float(sub.loc[f, "f1"]) for f in findings]
        bars = ax.bar(x + (i - (len(methods) - 1) / 2) * width, vals, width, label=m)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("F1 Score (Present Detection)")
    ax.set_title("Phase 7 Evaluation: Naive Keyword vs Negation-Aware Rules vs Gemini LLM")
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", "\n") for f in findings], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 7 3-way evaluation on hand-labelled CSV.")
    parser.add_argument("--labelled", type=Path, default=Path("data/eval_labelled.csv"))
    parser.add_argument("--cleaned", type=Path, default=Path("data/cleaned_studies.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--skip-llm", action="store_true", help="Skip Gemini LLM extraction.")
    args = parser.parse_args()

    if not args.labelled.exists():
        print(f"ERROR: Labelled file not found at {args.labelled}")
        print("First hand-label data/eval_to_label.csv and save it as data/eval_labelled.csv.")
        sys.exit(1)

    gold_df = load_labelled_csv(args.labelled)
    studies = load_cleaned_studies(args.cleaned)
    studies_by_uid = {int(s["uid"]): s for s in studies}
    uids = list(gold_df["uid"])

    method_preds = {
        "naive_keyword": predict_naive_for_studies(studies_by_uid, uids),
        f"rules_{EXTRACTOR_VERSION}": predict_rules_for_studies(studies_by_uid, uids),
    }
    if not args.skip_llm:
        cache_path = args.results_dir / f"llm_eval_cache_{args.model}.json"
        method_preds[f"llm_{args.model}"] = predict_llm_for_studies(
            studies_by_uid, uids, model_name=args.model, cache_path=cache_path
        )

    metrics_df = compute_metrics_table(gold_df, method_preds)
    neg_df = build_negation_disagreement_table(gold_df, studies_by_uid, method_preds)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = args.results_dir / "eval_metrics.csv"
    neg_csv = args.results_dir / "negation_disagreements.csv"
    chart_png = args.results_dir / "eval_f1_comparison.png"

    metrics_df.to_csv(metrics_csv, index=False)
    neg_df.to_csv(neg_csv, index=False)

    print(f"Evaluated {len(gold_df)} hand-labelled studies.")
    print(f"Saved metrics to {metrics_csv}")
    print(f"Saved negation disagreements ({len(neg_df)} rows) to {neg_csv}")
    print("\n" + metrics_df.to_string(index=False))

    try:
        save_f1_chart(metrics_df, chart_png)
        print(f"\nSaved F1 chart to {chart_png}")
    except ImportError:
        print("\nNote: matplotlib not installed yet; install matplotlib to generate eval_f1_comparison.png.")


if __name__ == "__main__":
    main()
