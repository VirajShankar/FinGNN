"""
metrics.py
Evaluation metrics for the UPSI-Graph insider anomaly detection task.
"""

import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    confusion_matrix,
)


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Compute a comprehensive set of binary classification metrics.

    Parameters
    ----------
    y_true     : ground-truth labels (0/1), shape (N,)
    y_score    : anomaly probability scores, shape (N,)
    threshold  : decision threshold (default 0.5)

    Returns
    -------
    dict with keys:
        precision, recall, f1, auroc, auprc, accuracy, confusion_matrix
    """
    y_pred = (y_score >= threshold).astype(int)

    try:
        auroc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auroc = 0.5

    try:
        auprc = float(average_precision_score(y_true, y_score))
    except ValueError:
        auprc = 0.0

    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "accuracy":         float(accuracy_score(y_true, y_pred)),
        "precision":        float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":           float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":               float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc":            auroc,
        "auprc":            auprc,
        "confusion_matrix": cm,
    }


def precision_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int,
) -> float:
    """
    Precision@K: fraction of true anomalies among the top-k scored instances.

    Parameters
    ----------
    y_true  : ground-truth labels (0/1)
    y_score : anomaly scores
    k       : number of top predictions to consider

    Returns
    -------
    float in [0, 1]
    """
    if k <= 0:
        return 0.0
    k = min(k, len(y_score))
    top_k_idx = np.argsort(y_score)[::-1][:k]
    return float(np.sum(y_true[top_k_idx]) / k)


def print_report(metrics: dict) -> None:
    """Pretty-print a metrics dict returned by compute_metrics."""
    print("=" * 45)
    print("  UPSI-Graph Evaluation Report")
    print("=" * 45)
    for key, val in metrics.items():
        if key == "confusion_matrix":
            print(f"  {'confusion_matrix':<20}")
            cm = val
            print(f"    TN={cm[0][0]:>5}  FP={cm[0][1]:>5}")
            print(f"    FN={cm[1][0]:>5}  TP={cm[1][1]:>5}")
        else:
            print(f"  {key:<20} {val:.4f}")
    print("=" * 45)
