"""
subgraph_viz.py
Ego-subgraph NetworkX plots for top-K anomalous insiders.

For each top-K anomalous insider, draws their 2-hop ego-subgraph:
  - Purple circular nodes for insiders (size proportional to anomaly score)
  - Amber square nodes for stocks
  - Teal diamond nodes for companies
  - Edge colors: amber for trades, pink for connected_to, teal for affiliated_with
  - Edge width proportional to trade volume
  - Title: "Insider {name} — Anomaly Score: {score:.3f}"
  - Saved to paper/figures/subgraph_{insider_id}.pdf
"""

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("pdf")            # vector PDF output
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

_PROJECT_ROOT  = Path(__file__).resolve().parents[2]   # upsi-graph/
DATA_DIR       = _PROJECT_ROOT / "data" / "synthetic"
SCORES_PATH    = _PROJECT_ROOT / "results" / "gnn_scores.csv"
PAPER_FIGS     = _PROJECT_ROOT / "paper" / "figures"

# ── visual constants ──────────────────────────────────────────────────────────
_INSIDER_COLOR     = "#7B2FBE"   # purple
_STOCK_COLOR       = "#F5A623"   # amber
_COMPANY_COLOR     = "#00897B"   # teal
_TRADE_COLOR       = "#F5A623"   # amber
_CONN_COLOR        = "#FF69B4"   # pink
_AFFIL_COLOR       = "#00897B"   # teal
_BASE_INSIDER_SIZE = 400
_MAX_INSIDER_SIZE  = 1800


def _load_synthetic(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all synthetic CSVs needed for subgraph construction."""
    return {
        "insiders":     pd.read_csv(data_dir / "insiders.csv"),
        "trades":       pd.read_csv(data_dir / "trades.csv"),
        "connections":  pd.read_csv(data_dir / "connections.csv"),
        "affiliations": pd.read_csv(data_dir / "affiliations.csv"),
        "stocks":       pd.read_csv(data_dir / "stocks.csv"),
    }


def _build_ego_subgraph(
    center_id: int,
    dfs: dict[str, pd.DataFrame],
    num_hops: int = 2,
) -> nx.MultiGraph:
    """
    Build a k-hop ego-subgraph around an insider node via BFS on HeteroData edges.

    Node label convention:
      "I_{id}" — insider
      "S_{id}" — stock
      "C_{id}" — company

    Each edge carries a ``kind`` attribute: "trades", "connected_to", or "affiliated_with".
    Trade edges also carry ``weight`` (total value) and ``qty`` (total quantity).

    Parameters
    ----------
    center_id : insider_id of the ego node
    dfs       : dict of DataFrames from _load_synthetic
    num_hops  : BFS depth (2 recommended)

    Returns
    -------
    NetworkX MultiGraph with node/edge attributes.
    """
    G: nx.MultiGraph = nx.MultiGraph()

    insiders_seen:  set[int] = set()
    stocks_seen:    set[int] = set()
    companies_seen: set[int] = set()

    def _add_insider(iid: int) -> None:
        if iid not in insiders_seen:
            row  = dfs["insiders"][dfs["insiders"]["insider_id"] == iid]
            name = row["name"].values[0] if len(row) else f"Insider {iid}"
            G.add_node(f"I_{iid}", kind="insider", label=name, raw_id=iid)
            insiders_seen.add(iid)

    def _add_stock(sid: int) -> None:
        if sid not in stocks_seen:
            row = dfs["stocks"][dfs["stocks"]["stock_id"] == sid]
            sym = row["symbol"].values[0] if len(row) else f"STOCK{sid:02d}"
            G.add_node(f"S_{sid}", kind="stock", label=sym, raw_id=sid)
            stocks_seen.add(sid)

    def _add_company(cid: int) -> None:
        if cid not in companies_seen:
            G.add_node(f"C_{cid}", kind="company", label=f"Co.{cid}", raw_id=cid)
            companies_seen.add(cid)

    # aggregate trades so edge weight = total value per (insider, stock) pair
    trades_agg = (
        dfs["trades"]
        .groupby(["insider_id", "stock_id"])
        .agg(total_value=("value", "sum"), total_qty=("quantity", "sum"))
        .reset_index()
    )

    _add_insider(center_id)
    insider_frontier: set[int] = {center_id}
    stock_frontier:   set[int] = set()
    company_frontier: set[int] = set()

    for _hop in range(num_hops):
        new_insiders:  set[int] = set()
        new_stocks:    set[int] = set()
        new_companies: set[int] = set()

        # insider ↔ insider (connected_to)
        for iid in insider_frontier:
            mask = (
                (dfs["connections"]["insider_id_1"] == iid) |
                (dfs["connections"]["insider_id_2"] == iid)
            )
            for _, row in dfs["connections"][mask].iterrows():
                other = int(
                    row["insider_id_2"] if row["insider_id_1"] == iid
                    else row["insider_id_1"]
                )
                _add_insider(other)
                G.add_edge(f"I_{iid}", f"I_{other}",
                           kind="connected_to", rel=row["relationship_type"])
                new_insiders.add(other)

        # insider → stock (trades)
        for iid in insider_frontier:
            sub = trades_agg[trades_agg["insider_id"] == iid]
            for _, row in sub.iterrows():
                sid = int(row["stock_id"])
                _add_stock(sid)
                G.add_edge(f"I_{iid}", f"S_{sid}",
                           kind="trades",
                           weight=float(row["total_value"]),
                           qty=float(row["total_qty"]))
                new_stocks.add(sid)

        # insider → company (affiliated_with)
        for iid in insider_frontier:
            sub = dfs["affiliations"][dfs["affiliations"]["insider_id"] == iid]
            for _, row in sub.iterrows():
                cid = int(row["company_id"])
                _add_company(cid)
                G.add_edge(f"I_{iid}", f"C_{cid}",
                           kind="affiliated_with", role=row["role"])
                new_companies.add(cid)

        # stock → insider (reverse trades from hop-1 stocks)
        for sid in stock_frontier:
            sub = trades_agg[trades_agg["stock_id"] == sid]
            for _, row in sub.iterrows():
                iid = int(row["insider_id"])
                _add_insider(iid)
                G.add_edge(f"S_{sid}", f"I_{iid}",
                           kind="trades",
                           weight=float(row["total_value"]),
                           qty=float(row["total_qty"]))
                new_insiders.add(iid)

        # company → insider (affiliated_with, from hop-1 companies)
        for cid in company_frontier:
            sub = dfs["affiliations"][dfs["affiliations"]["company_id"] == cid]
            for _, row in sub.iterrows():
                iid = int(row["insider_id"])
                _add_insider(iid)
                G.add_edge(f"C_{cid}", f"I_{iid}",
                           kind="affiliated_with", role=row["role"])
                new_insiders.add(iid)

        insider_frontier  = new_insiders  - insiders_seen
        stock_frontier    = new_stocks    - stocks_seen
        company_frontier  = new_companies - companies_seen

    return G


def _draw_subgraph(
    G: nx.MultiGraph,
    center_id: int,
    anomaly_score: float,
    insider_name: str,
    anomaly_scores: dict[int, float],
    save_path: Path,
) -> None:
    """
    Render a single ego-subgraph and save to PDF.

    Parameters
    ----------
    G              : the ego-subgraph (from _build_ego_subgraph)
    center_id      : insider_id of the ego node
    anomaly_score  : anomaly score for the center node
    insider_name   : display name for the title
    anomaly_scores : mapping {insider_id → score} for sizing all insider nodes
    save_path      : output PDF path
    """
    if G.number_of_nodes() == 0:
        return

    insider_nodes  = [n for n, d in G.nodes(data=True) if d.get("kind") == "insider"]
    stock_nodes    = [n for n, d in G.nodes(data=True) if d.get("kind") == "stock"]
    company_nodes  = [n for n, d in G.nodes(data=True) if d.get("kind") == "company"]

    def _isize(node: str) -> float:
        rid   = G.nodes[node].get("raw_id", -1)
        score = anomaly_scores.get(rid, 0.1)
        return _BASE_INSIDER_SIZE + score * (_MAX_INSIDER_SIZE - _BASE_INSIDER_SIZE)

    insider_sizes  = [_isize(n) for n in insider_nodes]

    try:
        pos = nx.spring_layout(G, seed=42, k=0.9)
    except Exception:
        pos = nx.random_layout(G, seed=42)

    trade_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "trades"]
    conn_edges  = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "connected_to"]
    affil_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "affiliated_with"]

    if trade_edges:
        raw_weights  = [G[u][v][0].get("weight", 1.0) for u, v in trade_edges]
        w_max        = max(raw_weights) if raw_weights else 1.0
        trade_widths = [1.0 + 4.0 * (w / w_max) for w in raw_weights]
    else:
        trade_widths = []

    fig, ax = plt.subplots(figsize=(14, 10))

    if insider_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=insider_nodes,
                               node_color=_INSIDER_COLOR, node_size=insider_sizes,
                               node_shape="o", alpha=0.9, ax=ax)
    if stock_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=stock_nodes,
                               node_color=_STOCK_COLOR, node_size=300,
                               node_shape="s", alpha=0.9, ax=ax)
    if company_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=company_nodes,
                               node_color=_COMPANY_COLOR, node_size=300,
                               node_shape="D", alpha=0.9, ax=ax)

    if trade_edges:
        nx.draw_networkx_edges(G, pos, edgelist=trade_edges,
                               edge_color=_TRADE_COLOR, width=trade_widths,
                               alpha=0.7, ax=ax)
    if conn_edges:
        nx.draw_networkx_edges(G, pos, edgelist=conn_edges,
                               edge_color=_CONN_COLOR, width=1.5,
                               style="dashed", alpha=0.8, ax=ax)
    if affil_edges:
        nx.draw_networkx_edges(G, pos, edgelist=affil_edges,
                               edge_color=_AFFIL_COLOR, width=1.5,
                               style="dotted", alpha=0.8, ax=ax)

    labels = {n: G.nodes[n].get("label", n) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=7, ax=ax)

    # thicker border ring on the center ego node
    center_key = f"I_{center_id}"
    if center_key in pos:
        cx, cy = pos[center_key]
        ax.scatter([cx], [cy],
                   s=_isize(center_key) * 1.6,
                   facecolors="none", edgecolors="black",
                   linewidths=2.5, zorder=5)

    ax.set_title(
        f"Insider {insider_name} \u2014 Anomaly Score: {anomaly_score:.3f}",
        fontsize=13, fontweight="bold",
    )
    ax.axis("off")

    legend_elements = [
        mpatches.Patch(color=_INSIDER_COLOR, label="Insider"),
        mpatches.Patch(color=_STOCK_COLOR,   label="Stock"),
        mpatches.Patch(color=_COMPANY_COLOR, label="Company"),
        plt.Line2D([0], [0], color=_TRADE_COLOR,  linewidth=2,
                   label="Trades (width \u221d volume)"),
        plt.Line2D([0], [0], color=_CONN_COLOR,   linewidth=2,
                   linestyle="--", label="Connected to"),
        plt.Line2D([0], [0], color=_AFFIL_COLOR,  linewidth=2,
                   linestyle=":",  label="Affiliated with"),
    ]
    ax.legend(handles=legend_elements, loc="upper right",
              fontsize=9, framealpha=0.9)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved subgraph plot \u2192 {save_path}")


def plot_top_k_subgraphs(
    top_k: int = 10,
    data_dir: Path = DATA_DIR,
    scores_path: Path = SCORES_PATH,
    paper_figs_dir: Path = PAPER_FIGS,
    num_hops: int = 2,
) -> None:
    """
    Plot and save ego-subgraph PDFs for the top-K highest anomaly-score insiders.

    Parameters
    ----------
    top_k          : number of anomalous insiders to visualize
    data_dir       : path to the synthetic data directory
    scores_path    : path to gnn_scores.csv (insider_id, anomaly_score, ...)
    paper_figs_dir : directory in which to save the PDFs
    num_hops       : BFS depth for ego-subgraph extraction
    """
    dfs    = _load_synthetic(data_dir)
    scores = pd.read_csv(scores_path).sort_values("anomaly_score", ascending=False)

    anomaly_scores: dict[int, float] = dict(
        zip(scores["insider_id"].astype(int), scores["anomaly_score"])
    )
    insider_names: dict[int, str] = dict(
        zip(dfs["insiders"]["insider_id"].astype(int), dfs["insiders"]["name"])
    )

    for _, row in scores.head(top_k).iterrows():
        iid   = int(row["insider_id"])
        score = float(row["anomaly_score"])
        name  = insider_names.get(iid, f"Insider {iid}")

        G         = _build_ego_subgraph(iid, dfs, num_hops=num_hops)
        save_path = paper_figs_dir / f"subgraph_{iid}.pdf"
        _draw_subgraph(G, iid, score, name, anomaly_scores, save_path)


if __name__ == "__main__":
    plot_top_k_subgraphs()
