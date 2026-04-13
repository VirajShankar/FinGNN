"""
graph_viz.py
Visualizations for the insider connection graph and trade bipartite graph.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

DATA_DIR    = Path(__file__).resolve().parents[3] / "data" / "synthetic"
FIGURES_DIR = Path(__file__).resolve().parents[3] / "results" / "figures"


def _ensure_figures_dir() -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


def plot_insider_subgraph(
    data_dir: Path = DATA_DIR,
    highlight_anomalous: bool = True,
    max_nodes: int = 80,
    save_path: Path | None = None,
) -> None:
    """
    Draw the insider–insider social connection graph.

    Anomalous nodes are coloured red; normal nodes are steelblue.
    Only up to `max_nodes` insiders (with the most connections) are shown.

    Parameters
    ----------
    data_dir            : path to synthetic data
    highlight_anomalous : colour anomalous nodes red
    max_nodes           : cap on number of nodes to plot (for readability)
    save_path           : if given, save figure here; otherwise show interactively
    """
    data_dir = Path(data_dir)
    connections  = pd.read_csv(data_dir / "connections.csv")
    ground_truth = pd.read_csv(data_dir / "ground_truth.csv")
    anomalous_set = set(ground_truth.loc[ground_truth["is_anomalous"] == 1, "insider_id"])

    G = nx.Graph()
    G.add_edges_from(
        zip(connections["insider_id_1"], connections["insider_id_2"])
    )

    # keep the top-max_nodes nodes by degree
    if G.number_of_nodes() > max_nodes:
        top_nodes = sorted(G.degree, key=lambda x: x[1], reverse=True)[:max_nodes]
        keep = {n for n, _ in top_nodes}
        G = G.subgraph(keep).copy()

    node_colors = [
        "crimson" if n in anomalous_set else "steelblue"
        for n in G.nodes()
    ]
    node_sizes = [
        120 if n in anomalous_set else 60
        for n in G.nodes()
    ]

    fig, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(G, seed=42, k=0.5)
    nx.draw_networkx(
        G, pos=pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edge_color="#aaaaaa",
        with_labels=False,
        alpha=0.85,
    )
    ax.set_title(
        f"Insider Social Connection Graph\n"
        f"(showing {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges)",
        fontsize=13,
    )
    # legend
    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="crimson",
                   markersize=10, label="Anomalous insider"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue",
                   markersize=8, label="Normal insider"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")
    plt.tight_layout()

    if save_path is None:
        save_path = _ensure_figures_dir() / "insider_subgraph.png"
    else:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved insider subgraph plot → {save_path}")


def plot_trade_bipartite(
    data_dir: Path = DATA_DIR,
    top_k_insiders: int = 30,
    save_path: Path | None = None,
) -> None:
    """
    Bipartite plot of top-k insiders (by total trade volume) vs stocks traded.

    Parameters
    ----------
    data_dir        : path to synthetic data
    top_k_insiders  : how many insiders to include
    save_path       : if given, save figure here; otherwise save to results/figures/
    """
    data_dir = Path(data_dir)
    trades       = pd.read_csv(data_dir / "trades.csv")
    ground_truth = pd.read_csv(data_dir / "ground_truth.csv")
    anomalous_set = set(ground_truth.loc[ground_truth["is_anomalous"] == 1, "insider_id"])

    # pick top-k insiders by total trade value
    top_insiders = (
        trades.groupby("insider_id")["value"]
        .sum()
        .nlargest(top_k_insiders)
        .index.tolist()
    )
    sub_trades = trades[trades["insider_id"].isin(top_insiders)]
    involved_stocks = sub_trades["stock_id"].unique().tolist()

    B = nx.Graph()
    insider_nodes = [f"I_{i}" for i in top_insiders]
    stock_nodes   = [f"S_{s}" for s in involved_stocks]
    B.add_nodes_from(insider_nodes, bipartite=0)
    B.add_nodes_from(stock_nodes,   bipartite=1)

    for _, row in sub_trades.groupby(["insider_id", "stock_id"]).agg(
        total_value=("value", "sum")
    ).reset_index().iterrows():
        B.add_edge(f"I_{int(row['insider_id'])}", f"S_{int(row['stock_id'])}",
                   weight=row["total_value"])

    # positions: insiders on left, stocks on right
    pos = {}
    for j, nd in enumerate(insider_nodes):
        pos[nd] = (0, j)
    for j, nd in enumerate(stock_nodes):
        pos[nd] = (1, j * (len(insider_nodes) / max(len(stock_nodes), 1)))

    insider_colors = [
        "crimson" if int(n.split("_")[1]) in anomalous_set else "steelblue"
        for n in insider_nodes
    ]
    stock_colors = ["#f0a500"] * len(stock_nodes)

    fig, ax = plt.subplots(figsize=(10, max(12, len(insider_nodes) // 2)))
    nx.draw_networkx_nodes(B, pos, nodelist=insider_nodes,
                           node_color=insider_colors, node_size=200, ax=ax)
    nx.draw_networkx_nodes(B, pos, nodelist=stock_nodes,
                           node_color=stock_colors, node_size=200, ax=ax,
                           node_shape="s")
    nx.draw_networkx_edges(B, pos, alpha=0.4, edge_color="#888888", ax=ax)
    nx.draw_networkx_labels(B, pos, font_size=6, ax=ax)
    ax.set_title(
        f"Trade Bipartite Graph — Top-{top_k_insiders} Insiders vs Stocks",
        fontsize=12,
    )
    ax.axis("off")

    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="crimson",
                   markersize=9, label="Anomalous insider"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue",
                   markersize=9, label="Normal insider"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#f0a500",
                   markersize=9, label="Stock"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    plt.tight_layout()

    if save_path is None:
        save_path = _ensure_figures_dir() / "trade_bipartite.png"
    else:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved trade bipartite plot → {save_path}")
