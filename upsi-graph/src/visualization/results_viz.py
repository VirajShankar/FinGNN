"""
results_viz.py
Visualization functions for model evaluation results.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

FIGURES_DIR = Path(__file__).resolve().parents[3] / "results" / "figures"


def _ensure_figures_dir() -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


def plot_roc_curve(
    results_dict: dict,
    save_path: Path | None = None,
) -> None:
    """
    Plot ROC curves for multiple methods on the same axes.

    Parameters
    ----------
    results_dict : dict  {method_name: {"y_true": ..., "y_score": ...}}
    save_path    : file path to save figure (default: results/figures/roc_curve.png)
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for method_name, result in results_dict.items():
        y_true  = np.asarray(result["y_true"])
        y_score = np.asarray(result["y_score"])
        try:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(y_true, y_score)
            ax.plot(fpr, tpr, label=f"{method_name} (AUC={auc:.3f})", linewidth=2)
        except ValueError:
            continue  # skip if only one class

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — UPSI Anomaly Detection", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is None:
        save_path = _ensure_figures_dir() / "roc_curve.png"
    else:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved ROC curve → {save_path}")


def plot_pr_curve(
    results_dict: dict,
    save_path: Path | None = None,
) -> None:
    """
    Plot Precision-Recall curves for multiple methods on the same axes.

    Parameters
    ----------
    results_dict : dict  {method_name: {"y_true": ..., "y_score": ...}}
    save_path    : file path to save figure (default: results/figures/pr_curve.png)
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for method_name, result in results_dict.items():
        y_true  = np.asarray(result["y_true"])
        y_score = np.asarray(result["y_score"])
        try:
            prec, rec, _ = precision_recall_curve(y_true, y_score)
            from sklearn.metrics import average_precision_score
            ap = average_precision_score(y_true, y_score)
            ax.plot(rec, prec, label=f"{method_name} (AP={ap:.3f})", linewidth=2)
        except ValueError:
            continue

    # baseline: random classifier line = prevalence
    prevalence = np.mean(
        [np.mean(r["y_true"]) for r in results_dict.values() if "y_true" in r]
    )
    ax.axhline(y=prevalence, color="k", linestyle="--", linewidth=1,
               label=f"Random (AP={prevalence:.3f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — UPSI Anomaly Detection", fontsize=13)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is None:
        save_path = _ensure_figures_dir() / "pr_curve.png"
    else:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved PR curve → {save_path}")


def plot_score_distribution(
    y_true: np.ndarray,
    y_score: np.ndarray,
    title: str = "",
    save_path: Path | None = None,
) -> None:
    """
    Histogram of anomaly scores split by true label.

    Parameters
    ----------
    y_true    : ground-truth labels (0/1)
    y_score   : anomaly probability scores
    title     : figure title
    save_path : save path (default: results/figures/score_distribution.png)
    """
    y_true  = np.asarray(y_true)
    y_score = np.asarray(y_score)

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 31)

    ax.hist(y_score[y_true == 0], bins=bins, alpha=0.6, color="steelblue",
            label="Normal (y=0)", density=True)
    ax.hist(y_score[y_true == 1], bins=bins, alpha=0.7, color="crimson",
            label="Anomalous (y=1)", density=True)

    ax.set_xlabel("Anomaly Score", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(title or "Anomaly Score Distribution", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is None:
        save_path = _ensure_figures_dir() / "score_distribution.png"
    else:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved score distribution plot → {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "",
    save_path: Path | None = None,
) -> None:
    """
    Plot a colour-mapped confusion matrix with annotation.

    Parameters
    ----------
    y_true    : ground-truth labels (0/1)
    y_pred    : predicted labels (0/1)
    title     : figure title
    save_path : save path (default: results/figures/confusion_matrix.png)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(y_true, y_pred)
    labels = ["Normal", "Anomalous"]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title(title or "Confusion Matrix", fontsize=13)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14, fontweight="bold",
            )

    plt.tight_layout()

    if save_path is None:
        save_path = _ensure_figures_dir() / "confusion_matrix.png"
    else:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix → {save_path}")
