"""
graph_builder.py
Build a PyG HeteroData object from the synthetic CSV files.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic"

# ── canonical category / sector / market-cap orderings ─────────────────────
INSIDER_CATEGORIES = [
    "Promoter", "Director", "KMP",
    "Immediate_Relative", "Designated_Person", "Other",
]
SECTORS = [
    "Financial_Services", "Information_Technology", "Healthcare",
    "Energy", "Consumer_Goods", "Industrials",
    "Materials", "Real_Estate", "Utilities",
    "Communication_Services", "Consumer_Discretionary", "Other",
]
MARKET_CAP_BUCKETS = ["small", "mid", "large"]


def _one_hot(series: pd.Series, categories: list) -> np.ndarray:
    """Return a (len(series), len(categories)) float32 one-hot array."""
    n = len(series)
    k = len(categories)
    out = np.zeros((n, k), dtype=np.float32)
    cat2idx = {c: i for i, c in enumerate(categories)}
    for row, val in enumerate(series):
        idx = cat2idx.get(val, len(categories) - 1)
        out[row, idx] = 1.0
    return out


def build_graph(data_dir: Path = DATA_DIR) -> HeteroData:
    """
    Build and return a PyG HeteroData object from CSV files in data_dir.

    Node types
    ----------
    insider  : 300 nodes, 10-dim features
    company  : 50 nodes,  15-dim features
    stock    : 50 nodes,  14-dim features

    Edge types (7 total)
    --------------------
    (insider, connected_to,       insider)
    (insider, affiliated_with,    company)
    (company, rev_affiliated_with,insider)
    (company, has_stock,          stock)
    (stock,   rev_has_stock,      company)
    (insider, trades,             stock)
    (stock,   rev_trades,         insider)
    """
    data_dir = Path(data_dir)

    # ── load CSVs ────────────────────────────────────────────────────────────
    insiders      = pd.read_csv(data_dir / "insiders.csv")
    companies     = pd.read_csv(data_dir / "companies.csv")
    stocks        = pd.read_csv(data_dir / "stocks.csv")
    trades        = pd.read_csv(data_dir / "trades.csv")
    connections   = pd.read_csv(data_dir / "connections.csv")
    affiliations  = pd.read_csv(data_dir / "affiliations.csv")
    stock_prices  = pd.read_csv(data_dir / "stock_prices.csv")
    ground_truth  = pd.read_csv(data_dir / "ground_truth.csv")

    # Ensure sorted by id
    insiders   = insiders.sort_values("insider_id").reset_index(drop=True)
    companies  = companies.sort_values("company_id").reset_index(drop=True)
    stocks     = stocks.sort_values("stock_id").reset_index(drop=True)
    ground_truth = ground_truth.sort_values("insider_id").reset_index(drop=True)

    n_insiders  = len(insiders)   # 300
    n_companies = len(companies)  # 50
    n_stocks    = len(stocks)     # 50

    # ── insider features (10-dim) ─────────────────────────────────────────
    # [0:6]  category one-hot (6 categories)
    # [6:10] num_trades/50, avg_value/1e6, avg_qty/1000, buy_ratio
    insider_cat_oh = _one_hot(insiders["category"], INSIDER_CATEGORIES)  # (300,6)

    # aggregate per insider from trades
    agg = trades.groupby("insider_id").agg(
        num_trades=("trade_id",  "count"),
        avg_value =("value",     "mean"),
        avg_qty   =("quantity",  "mean"),
        buy_ratio =("is_buy",    "mean"),
    ).reindex(insiders["insider_id"], fill_value=0.0).reset_index(drop=True)

    trade_feats = np.stack([
        agg["num_trades"].values / 50.0,
        agg["avg_value"].values  / 1e6,
        agg["avg_qty"].values    / 1000.0,
        agg["buy_ratio"].values,
    ], axis=1).astype(np.float32)  # (300,4)

    insider_x = np.concatenate([insider_cat_oh, trade_feats], axis=1)  # (300,10)

    # ── company features (15-dim) ─────────────────────────────────────────
    # [0:12] sector one-hot (12 sectors)
    # [12:15] market_cap_bucket one-hot (3 buckets)
    company_sector_oh = _one_hot(companies["sector"], SECTORS)               # (50,12)
    company_cap_oh    = _one_hot(companies["market_cap_bucket"], MARKET_CAP_BUCKETS)  # (50,3)
    company_x = np.concatenate([company_sector_oh, company_cap_oh], axis=1)  # (50,15)

    # ── stock features (14-dim) ───────────────────────────────────────────
    # [0:12] sector one-hot (12 sectors)
    # [12:14] mean_return×100, std_return×100
    stock_sector_oh = _one_hot(stocks["sector"], SECTORS)  # (50,12)

    price_stats = stock_prices.groupby("stock_id")["weekly_return"].agg(["mean", "std"]).reindex(
        stocks["stock_id"], fill_value=0.0
    ).reset_index(drop=True)

    stock_return_feats = np.stack([
        price_stats["mean"].values * 100.0,
        price_stats["std"].fillna(0.0).values * 100.0,
    ], axis=1).astype(np.float32)  # (50,2)

    stock_x = np.concatenate([stock_sector_oh, stock_return_feats], axis=1)  # (50,14)

    # ── build HeteroData ──────────────────────────────────────────────────
    data = HeteroData()

    data["insider"].x  = torch.from_numpy(insider_x)
    data["company"].x  = torch.from_numpy(company_x)
    data["stock"].x    = torch.from_numpy(stock_x)

    # ground truth labels (0/1)
    data["insider"].y = torch.tensor(
        ground_truth["is_anomalous"].values, dtype=torch.long
    )

    # ── edge type 1: insider ─connected_to─> insider ──────────────────────
    src1 = torch.tensor(connections["insider_id_1"].values, dtype=torch.long)
    dst1 = torch.tensor(connections["insider_id_2"].values, dtype=torch.long)
    # undirected: add both directions
    src_conn = torch.cat([src1, dst1])
    dst_conn = torch.cat([dst1, src1])
    data["insider", "connected_to", "insider"].edge_index = torch.stack(
        [src_conn, dst_conn], dim=0
    )

    # ── edge type 2 & 3: insider ─affiliated_with─> company (+ reverse) ──
    src_aff = torch.tensor(affiliations["insider_id"].values, dtype=torch.long)
    dst_aff = torch.tensor(affiliations["company_id"].values, dtype=torch.long)
    data["insider", "affiliated_with", "company"].edge_index = torch.stack(
        [src_aff, dst_aff], dim=0
    )
    data["company", "rev_affiliated_with", "insider"].edge_index = torch.stack(
        [dst_aff, src_aff], dim=0
    )

    # ── edge type 4 & 5: company ─has_stock─> stock (+ reverse) ──────────
    # Use the company_id column from stocks; company_id == stock_id (1:1)
    stock_company_ids = stocks["company_id"].values
    src_cs = torch.tensor(stock_company_ids, dtype=torch.long)
    dst_cs = torch.arange(n_stocks, dtype=torch.long)
    data["company", "has_stock", "stock"].edge_index = torch.stack(
        [src_cs, dst_cs], dim=0
    )
    data["stock", "rev_has_stock", "company"].edge_index = torch.stack(
        [dst_cs, src_cs], dim=0
    )

    # ── edge type 6 & 7: insider ─trades─> stock (+ reverse) ─────────────
    # Aggregate per (insider_id, stock_id) pair
    trade_agg = (
        trades.groupby(["insider_id", "stock_id"])
        .agg(
            num_trades=("trade_id",  "count"),
            avg_value =("value",     "mean"),
            avg_qty   =("quantity",  "mean"),
            buy_ratio =("is_buy",    "mean"),
        )
        .reset_index()
    )

    # normalise each column by its max (avoid div-by-zero)
    for col in ["num_trades", "avg_value", "avg_qty"]:
        col_max = trade_agg[col].max()
        if col_max > 0:
            trade_agg[col] = trade_agg[col] / col_max

    edge_attr_trades = torch.tensor(
        trade_agg[["num_trades", "avg_value", "avg_qty", "buy_ratio"]].values,
        dtype=torch.float32,
    )

    src_tr = torch.tensor(trade_agg["insider_id"].values, dtype=torch.long)
    dst_tr = torch.tensor(trade_agg["stock_id"].values,   dtype=torch.long)

    data["insider", "trades", "stock"].edge_index = torch.stack(
        [src_tr, dst_tr], dim=0
    )
    data["insider", "trades", "stock"].edge_attr = edge_attr_trades

    data["stock", "rev_trades", "insider"].edge_index = torch.stack(
        [dst_tr, src_tr], dim=0
    )
    data["stock", "rev_trades", "insider"].edge_attr = edge_attr_trades

    return data


if __name__ == "__main__":
    g = build_graph()
    print("insider x:", g["insider"].x.shape)
    print("company x:", g["company"].x.shape)
    print("stock   x:", g["stock"].x.shape)
    print("insider y:", g["insider"].y.shape, "| anomalous:", g["insider"].y.sum().item())
    for et in g.edge_types:
        ei = g[et].edge_index
        print(f"  {et}: {ei.shape}")
