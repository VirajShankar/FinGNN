"""
evaluate.py
CLI entry point for evaluating the best UPSI-Graph checkpoint.

Usage
-----
    python scripts/evaluate.py [--checkpoint best]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from src.model import Trainer
from src.evaluation import compute_metrics, print_report
from src.visualization import plot_score_distribution, plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the best UPSI-Graph checkpoint."
    )
    parser.add_argument(
        "--checkpoint", type=str, default="best",
        help="Checkpoint to load ('best' uses checkpoints/best_model.pt)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    trainer = Trainer()
    trainer.setup()

    print(f"Loading checkpoint: {args.checkpoint}")
    trainer.load_best()

    # ── predict scores for all 300 insiders ──────────────────────────────
    y_score = trainer.predict_scores()                           # (300,)
    y_true  = trainer.data["insider"].y.cpu().numpy()           # (300,)

    # ── metrics on full dataset (using tuned threshold, not 0.5) ─────────
    threshold = trainer.threshold
    print(f"\nUsing decision threshold: {threshold:.4f}")
    metrics = compute_metrics(y_true, y_score, threshold=threshold)
    print("\n── Full-Dataset Evaluation Metrics ──")
    print_report(metrics)

    # ── save scores CSV ──────────────────────────────────────────────────
    y_pred = (y_score >= threshold).astype(int)

    # insider_id = row index (0–299)
    insider_ids = np.arange(len(y_score))

    scores_df = pd.DataFrame({
        "insider_id":     insider_ids,
        "anomaly_score":  y_score,
        "predicted_label": y_pred,
        "true_label":     y_true,
    })
    scores_path = RESULTS_DIR / "gnn_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"\nScores saved → {scores_path}")

    # ── optional visualizations ───────────────────────────────────────────
    plot_score_distribution(
        y_true=y_true,
        y_score=y_score,
        title="GNN Anomaly Score Distribution",
        save_path=RESULTS_DIR / "figures" / "gnn_score_distribution.png",
    )
    plot_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        title="GNN Confusion Matrix",
        save_path=RESULTS_DIR / "figures" / "gnn_confusion_matrix.png",
    )


if __name__ == "__main__":
    main()
