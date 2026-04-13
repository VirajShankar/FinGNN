"""
embedding_viz.py
t-SNE and UMAP visualizations of insider subgraph embeddings.

Produces:
  paper/figures/embedding_tsne.pdf  — t-SNE coloured by score + cluster
  paper/figures/embedding_umap.pdf  — UMAP coloured by score + cluster
"""

import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("pdf")            # vector PDF output
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

try:
    import umap as umap_lib
    _UMAP_AVAILABLE = True
except ImportError:
    _UMAP_AVAILABLE = False
    warnings.warn("umap-learn not installed; UMAP plot will be skipped.")

_PROJECT_ROOT   = Path(__file__).resolve().parents[2]  # upsi-graph/
RESULTS_DIR     = _PROJECT_ROOT / "results"
DATA_DIR        = _PROJECT_ROOT / "data" / "synthetic"
PAPER_FIGS      = _PROJECT_ROOT / "paper" / "figures"
EMBEDDINGS_PATH = RESULTS_DIR / "embeddings.npy"

_CLUSTER_LABELS: dict[int, str] = {
    0: "Normal",
    1: "Family ring",
    2: "Tippee chain",
    3: "Cross-company",
    4: "Volume spike",
    5: "Temporal burst",
    6: "Mirror trading",
}


def _load_embeddings(path: Path, n_expected: int, seed: int) -> np.ndarray:
    """
    Load embeddings from .npy file, or generate Gaussian placeholders.

    Parameters
    ----------
    path       : path to embeddings.npy
    n_expected : expected number of insiders (used for placeholder shape)
    seed       : random seed for placeholder generation
    """
    if path.exists():
        arr = np.load(path)
        if arr.shape[0] != n_expected:
            arr = arr[:n_expected]
        return arr
    print(f"[embedding_viz] {path.name} not found — using random placeholder embeddings.")
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_expected, 64))


def _scatter_score(
    ax: plt.Axes,
    xy: np.ndarray,
    scores: np.ndarray,
    top10_mask: np.ndarray,
    names: list[str],
    title: str,
) -> None:
    """Scatter coloured by continuous anomaly score with top-10 annotated."""
    sc = ax.scatter(
        xy[:, 0], xy[:, 1],
        c=scores, cmap="plasma",
        s=40, alpha=0.75, linewidths=0,
    )
    ax.scatter(
        xy[top10_mask, 0], xy[top10_mask, 1],
        facecolors="none", edgecolors="black",
        s=130, linewidths=1.5, label="Top-10 anomalies", zorder=3,
    )
    for i, flag in enumerate(top10_mask):
        if flag:
            ax.annotate(
                names[i],
                xy=(xy[i, 0], xy[i, 1]),
                xytext=(6, 4), textcoords="offset points",
                fontsize=6,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="grey"),
            )
    plt.colorbar(sc, ax=ax, label="Anomaly Score", shrink=0.85)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Dim 1", fontsize=10)
    ax.set_ylabel("Dim 2", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(False)


def _scatter_cluster(
    ax: plt.Axes,
    xy: np.ndarray,
    cluster_ids: np.ndarray,
    top10_mask: np.ndarray,
    title: str,
) -> None:
    """Scatter coloured by categorical cluster_id."""
    cmap = plt.get_cmap("tab10")
    for cid in sorted(set(cluster_ids)):
        mask  = cluster_ids == cid
        label = _CLUSTER_LABELS.get(int(cid), f"Cluster {cid}")
        color = "lightgray" if cid == 0 else cmap(int(cid))
        ax.scatter(
            xy[mask, 0], xy[mask, 1],
            color=color, label=label,
            alpha=0.4 if cid == 0 else 0.85,
            s=30 if cid == 0 else 65,
            linewidths=0,
        )
    ax.scatter(
        xy[top10_mask, 0], xy[top10_mask, 1],
        facecolors="none", edgecolors="black",
        s=130, linewidths=1.5, zorder=3,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Dim 1", fontsize=10)
    ax.set_ylabel("Dim 2", fontsize=10)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.grid(False)


def _load_metadata(
    scores_path: Path,
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load anomaly scores, cluster IDs, and insider names.

    Returns
    -------
    anomaly_scores : (N,) float array
    cluster_ids    : (N,) int array
    names          : list of N name strings
    """
    scores_df = pd.read_csv(scores_path)
    gt_df     = pd.read_csv(data_dir / "ground_truth.csv")
    names_df  = pd.read_csv(data_dir / "insiders.csv")

    merged = (
        scores_df
        .merge(gt_df[["insider_id", "cluster_id"]], on="insider_id", how="left")
        .merge(names_df[["insider_id", "name"]], on="insider_id", how="left")
    )
    merged["cluster_id"] = merged["cluster_id"].fillna(0).astype(int)

    return (
        merged["anomaly_score"].values,
        merged["cluster_id"].values,
        merged["name"].fillna("Unknown").tolist(),
    )


def _top10_mask(scores: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(scores)[::-1][:10]] = True
    return mask


def plot_embedding_tsne(
    embeddings_path: Path = EMBEDDINGS_PATH,
    data_dir: Path = DATA_DIR,
    scores_path: Path = RESULTS_DIR / "gnn_scores.csv",
    paper_figs_dir: Path = PAPER_FIGS,
    perplexity: int = 30,
    random_state: int = 42,
) -> None:
    """
    Generate and save a t-SNE plot of insider subgraph embeddings.

    Two side-by-side panels: (1) coloured by anomaly score, (2) by cluster.
    Top-10 anomalies are circled and labelled in both panels.

    Parameters
    ----------
    embeddings_path : path to embeddings.npy — shape (N_insiders, embed_dim)
    data_dir        : path to synthetic data directory
    scores_path     : path to gnn_scores.csv
    paper_figs_dir  : output directory
    perplexity      : t-SNE perplexity (≤ N/3 recommended)
    random_state    : reproducibility seed
    """
    scores, cluster_ids, names = _load_metadata(scores_path, data_dir)
    n = len(scores)

    embeddings = _load_embeddings(embeddings_path, n, random_state)
    mask       = _top10_mask(scores)

    print("Running t-SNE…")
    xy = TSNE(n_components=2, perplexity=min(perplexity, n // 3),
              random_state=random_state, n_iter=1000).fit_transform(embeddings)

    paper_figs_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    _scatter_score(axes[0], xy, scores, mask, names,
                   title="t-SNE — Coloured by Anomaly Score")
    _scatter_cluster(axes[1], xy, cluster_ids, mask,
                     title="t-SNE — Coloured by Anomaly Cluster")
    plt.suptitle("Insider Subgraph Embedding Space (t-SNE)", fontsize=14, y=1.01)
    plt.tight_layout()

    save_path = paper_figs_dir / "embedding_tsne.pdf"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved t-SNE plot → {save_path}")


def plot_embedding_umap(
    embeddings_path: Path = EMBEDDINGS_PATH,
    data_dir: Path = DATA_DIR,
    scores_path: Path = RESULTS_DIR / "gnn_scores.csv",
    paper_figs_dir: Path = PAPER_FIGS,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> None:
    """
    Generate and save a UMAP plot of insider subgraph embeddings.

    Skipped gracefully when umap-learn is not installed.

    Parameters
    ----------
    embeddings_path : path to embeddings.npy
    data_dir        : path to synthetic data directory
    scores_path     : path to gnn_scores.csv
    paper_figs_dir  : output directory
    n_neighbors     : UMAP n_neighbors
    min_dist        : UMAP min_dist
    random_state    : reproducibility seed
    """
    if not _UMAP_AVAILABLE:
        print("Skipping UMAP plot — install umap-learn to enable.")
        return

    scores, cluster_ids, names = _load_metadata(scores_path, data_dir)
    n = len(scores)

    embeddings = _load_embeddings(embeddings_path, n, random_state)
    mask       = _top10_mask(scores)

    print("Running UMAP…")
    reducer = umap_lib.UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                            random_state=random_state)
    xy = reducer.fit_transform(embeddings)

    paper_figs_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    _scatter_score(axes[0], xy, scores, mask, names,
                   title="UMAP — Coloured by Anomaly Score")
    _scatter_cluster(axes[1], xy, cluster_ids, mask,
                     title="UMAP — Coloured by Anomaly Cluster")
    plt.suptitle("Insider Subgraph Embedding Space (UMAP)", fontsize=14, y=1.01)
    plt.tight_layout()

    save_path = paper_figs_dir / "embedding_umap.pdf"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved UMAP plot → {save_path}")


if __name__ == "__main__":
    plot_embedding_tsne()
    plot_embedding_umap()
