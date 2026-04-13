"""
run_baselines.py
CLI entry point to run all three baselines, print metrics, and save comparisons.

Usage
-----
    python scripts/run_baselines.py [--data_dir data/synthetic_large]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)

from src.baselines import IsolationForestBaseline, LOFBaseline, StatisticalBaseline
from src.visualization import plot_roc_curve, plot_pr_curve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all baseline models.")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to data directory (default: data/synthetic)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir_kwarg = {}
    if args.data_dir is not None:
        data_dir_kwarg["data_dir"] = Path(args.data_dir)

    baselines = {
        "IsolationForest": IsolationForestBaseline(),
        "LOF":             LOFBaseline(),
        "Statistical":     StatisticalBaseline(),
    }

    all_results: dict = {}
    comparison_rows: list = []

    for name, baseline in baselines.items():
        print(f"\n── Running {name} baseline ──")
        result = baseline.fit_predict(**data_dir_kwarg)
        all_results[name] = result

        m = result["metrics"]
        print(
            f"  Accuracy={m['accuracy']:.4f}  Precision={m['precision']:.4f}  "
            f"Recall={m['recall']:.4f}  F1={m['f1']:.4f}  "
            f"AUROC={m['auroc']:.4f}  AUPRC={m['auprc']:.4f}"
        )

        comparison_rows.append({
            "method":    name,
            "accuracy":  m["accuracy"],
            "precision": m["precision"],
            "recall":    m["recall"],
            "f1":        m["f1"],
            "auroc":     m["auroc"],
            "auprc":     m["auprc"],
        })

    # ── save comparison table ─────────────────────────────────────────────
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = RESULTS_DIR / "baseline_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\nBaseline comparison table saved → {comparison_path}")
    print(comparison_df.to_string(index=False))

    # ── ROC and PR curve plots ────────────────────────────────────────────
    plot_roc_curve(
        results_dict=all_results,
        save_path=RESULTS_DIR / "figures" / "baselines_roc_curve.png",
    )
    plot_pr_curve(
        results_dict=all_results,
        save_path=RESULTS_DIR / "figures" / "baselines_pr_curve.png",
    )


if __name__ == "__main__":
    main()
