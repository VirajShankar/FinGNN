"""
real_graph_builder.py
Build a PyG HeteroData object from the real NSE disclosure data.

Input files (data/real/):
    disclosures.csv        — 14,860 NSE SEBI-PIT disclosure records
    stock_prices_real.csv  — daily OHLCV for 49 Nifty-50 stocks
    tickers_meta.csv       — sector / industry / market-cap metadata

What this module does
---------------------
1.  Assigns integer IDs to insiders, companies (= listed companies), stocks.
2.  Normalises category labels to match the synthetic schema.
3.  Aggregates disclosure records → trade-level features per (insider, stock).
4.  Converts daily stock prices → weekly OHLCV + weekly_return.
5.  Infers edges:
      • insider ─ affiliated_with ─> company   (from disclosure records)
      • insider ─ connected_to ─> insider       (co-company + same category
                                                 OR "Immediate relative" filings)
      • insider ─ trades ─> stock               (from disclosure records)
      • company ─ has_stock ─> stock            (1:1 via NSE symbol)
6.  Generates pseudo-labels using IsolationForest on per-insider aggregate
    features, since no ground truth is available for real data.
    These labels are used to *train* the GNN to detect structural anomalies.

Usage
-----
    from src.data.real_graph_builder import build_real_graph
    graph, insider_df = build_real_graph()
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from torch_geometric.data import HeteroData

REAL_DIR = Path(__file__).resolve().parents[2] / "data" / "real"

# ── Category normalisation ─────────────────────────────────────────────────────
CATEGORY_MAP = {
    "Promoters":                      "Promoter",
    "Promoter Group":                 "Promoter",
    "Director":                       "Director",
    "Key Managerial Personnel":       "KMP",
    "Immediate relative":             "Immediate_Relative",
    "Employees/Designated Employees": "Designated_Person",
    "Connected Person":               "Other",
    "Other":                          "Other",
    "-":                              "Other",
}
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

# NSE sector → internal sector
SECTOR_MAP = {
    "Financial Services":    "Financial_Services",
    "Technology":            "Information_Technology",
    "Healthcare":            "Healthcare",
    "Energy":                "Energy",
    "Consumer Defensive":    "Consumer_Goods",
    "Consumer Cyclical":     "Consumer_Discretionary",
    "Industrials":           "Industrials",
    "Basic Materials":       "Materials",
    "Real Estate":           "Real_Estate",
    "Utilities":             "Utilities",
    "Communication Services":"Communication_Services",
}

MARKET_CAP_BUCKETS = ["small", "mid", "large"]


def _one_hot(series: pd.Series, categories: list) -> np.ndarray:
    n, k = len(series), len(categories)
    out = np.zeros((n, k), dtype=np.float32)
    cat2idx = {c: i for i, c in enumerate(categories)}
    for row, val in enumerate(series):
        idx = cat2idx.get(val, k - 1)
        out[row, idx] = 1.0
    return out


# ── Daily → weekly price aggregation ──────────────────────────────────────────

def _daily_to_weekly(prices_df: pd.DataFrame, start_date: pd.Timestamp) -> pd.DataFrame:
    """
    Aggregate daily OHLCV into ISO weeks numbered from start_date.
    Adds columns: week, weekly_return.
    """
    df = prices_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week"] = ((df["date"] - start_date).dt.days // 7).astype(int)
    df = df[df["week"] >= 0]

    agg = (
        df.groupby(["symbol", "week"])
        .agg(
            open   =("open",   "first"),
            high   =("high",   "max"),
            low    =("low",    "min"),
            close  =("close",  "last"),
            volume =("volume", "sum"),
        )
        .reset_index()
    )
    # weekly return = (last close - first open) / first open
    first_open = df.groupby(["symbol", "week"])["open"].first().reset_index(name="open_first")
    agg = agg.merge(first_open, on=["symbol", "week"], how="left")
    agg["weekly_return"] = (agg["close"] - agg["open_first"]) / (agg["open_first"] + 1e-9)
    agg.drop(columns=["open_first"], inplace=True)
    return agg


# ── Pseudo-label generation ────────────────────────────────────────────────────

def _generate_pseudo_labels(
    insider_agg: pd.DataFrame,
    contamination: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """
    Run IsolationForest on per-insider aggregate features.
    Returns binary array (1 = anomalous, 0 = normal).
    """
    feat_cols = [c for c in insider_agg.columns
                 if c not in ("insider_id", "insider_name")]
    X = insider_agg[feat_cols].fillna(0.0).values.astype(np.float32)

    clf = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=seed,
    )
    preds = clf.fit_predict(X)          # +1 = inlier, -1 = outlier
    labels = (preds == -1).astype(int)  # 1 = anomalous
    return labels


# ── Main builder ───────────────────────────────────────────────────────────────

def build_real_graph(
    data_dir: Path = REAL_DIR,
    contamination: float = 0.05,
    seed: int = 42,
) -> tuple[HeteroData, pd.DataFrame]:
    """
    Build a PyG HeteroData graph from real NSE disclosure data.

    Returns
    -------
    (HeteroData, insider_index_df)
        insider_index_df has columns [insider_id, insider_name, category,
                                      is_anomalous] for result interpretation.
    """
    data_dir = Path(data_dir)

    # ── 1. Load raw files ─────────────────────────────────────────────────────
    disc  = pd.read_csv(data_dir / "disclosures.csv")
    meta  = pd.read_csv(data_dir / "tickers_meta.csv")
    price_daily = pd.read_csv(data_dir / "stock_prices_real.csv")

    # ── 2. Normalise disclosures ──────────────────────────────────────────────
    disc["category"] = disc["category"].map(CATEGORY_MAP).fillna("Other")
    disc["is_buy"] = disc["transaction_type"].map(
        lambda x: 1 if str(x).upper() == "BUY" else 0
    )
    disc["quantity"] = pd.to_numeric(disc["quantity"], errors="coerce").fillna(0.0)
    disc["value"]    = pd.to_numeric(disc["value"],    errors="coerce").fillna(0.0)
    disc["acq_from_date"] = pd.to_datetime(disc["acq_from_date"], errors="coerce")

    # Drop rows with no usable date or insider name
    disc = disc.dropna(subset=["insider_name", "acq_from_date"]).copy()
    disc = disc[disc["symbol"].notna() & (disc["symbol"] != "")].copy()

    # ── 3. Assign integer IDs ─────────────────────────────────────────────────
    # Insiders
    insider_names = sorted(disc["insider_name"].unique())
    insider2id    = {n: i for i, n in enumerate(insider_names)}
    disc["insider_id"] = disc["insider_name"].map(insider2id)

    # Stocks (only those in stock_prices_real)
    valid_symbols = sorted(price_daily["symbol"].unique())
    symbol2id     = {s: i for i, s in enumerate(valid_symbols)}
    disc_with_price = disc[disc["symbol"].isin(valid_symbols)].copy()
    disc_with_price["stock_id"] = disc_with_price["symbol"].map(symbol2id)

    # Companies = unique company_name values
    company_names = sorted(disc["company_name"].dropna().unique())
    company2id    = {c: i for i, c in enumerate(company_names)}
    disc["company_id"]            = disc["company_name"].map(company2id)
    disc_with_price["company_id"] = disc_with_price["company_name"].map(company2id)

    n_insiders  = len(insider_names)
    n_stocks    = len(valid_symbols)
    n_companies = len(company_names)

    print(f"  Insiders  : {n_insiders}")
    print(f"  Companies : {n_companies}")
    print(f"  Stocks    : {n_stocks}")
    print(f"  Disclosure records (with price data): {len(disc_with_price)}")

    # ── 4. Weekly start date ──────────────────────────────────────────────────
    start_date = pd.Timestamp(disc_with_price["acq_from_date"].min().date())
    start_date -= pd.Timedelta(days=start_date.dayofweek)  # snap to Monday
    disc_with_price["week"] = (
        (disc_with_price["acq_from_date"] - start_date).dt.days // 7
    ).astype(int)

    # ── 5. Insider node features ──────────────────────────────────────────────
    # category one-hot (6-dim)
    insider_df = pd.DataFrame({
        "insider_id":   range(n_insiders),
        "insider_name": insider_names,
    })
    # Majority-vote category per insider
    cat_mode = (
        disc.groupby("insider_id")["category"]
        .agg(lambda x: x.mode()[0])
        .reindex(range(n_insiders), fill_value="Other")
        .reset_index(drop=True)
    )
    insider_df["category"] = cat_mode

    insider_cat_oh = _one_hot(insider_df["category"], INSIDER_CATEGORIES)  # (N,6)

    # Aggregate trade features per insider (from disc_with_price only)
    agg = (
        disc_with_price.groupby("insider_id")
        .agg(
            num_trades = ("insider_id",  "count"),
            avg_value  = ("value",       "mean"),
            avg_qty    = ("quantity",    "mean"),
            buy_ratio  = ("is_buy",      "mean"),
        )
        .reindex(range(n_insiders), fill_value=0.0)
        .reset_index(drop=True)
    )

    # Normalise
    for col, scale in [("num_trades", 50.0), ("avg_value", 1e6), ("avg_qty", 1000.0)]:
        agg[col] = agg[col] / scale

    trade_feats = agg[["num_trades", "avg_value", "avg_qty", "buy_ratio"]].values.astype(np.float32)
    insider_x   = np.concatenate([insider_cat_oh, trade_feats], axis=1)  # (N, 10)

    # ── 6. Pseudo-labels (IsolationForest) ───────────────────────────────────
    pseudo_labels = _generate_pseudo_labels(
        agg.copy().assign(insider_id=range(n_insiders)),
        contamination=contamination,
        seed=seed,
    )
    insider_df["is_anomalous"] = pseudo_labels
    n_anom = pseudo_labels.sum()
    print(f"  Pseudo-anomalous insiders: {n_anom} / {n_insiders}  ({100*n_anom/n_insiders:.1f}%)")

    # ── 7. Company node features ──────────────────────────────────────────────
    # Map sector from tickers_meta where possible, else "Other"
    meta_sym = meta.copy()
    meta_sym["sector_norm"] = meta_sym["sector"].map(SECTOR_MAP).fillna("Other")
    meta_sym["market_cap_bucket"] = meta_sym["market_cap"].apply(
        lambda x: "large" if pd.notna(x) and x > 1e11
                  else ("mid" if pd.notna(x) and x > 1e10 else "small")
    )
    # symbol → company_name join
    sym_meta = disc_with_price[["symbol", "company_name"]].drop_duplicates()
    sym_meta = sym_meta.merge(
        meta_sym[["symbol", "sector_norm", "market_cap_bucket"]],
        on="symbol", how="left"
    ).fillna({"sector_norm": "Other", "market_cap_bucket": "small"})
    # company_name → sector (first match wins)
    comp_sector = sym_meta.groupby("company_name").first().reset_index()[
        ["company_name", "sector_norm", "market_cap_bucket"]
    ]
    comp_df = pd.DataFrame({"company_name": company_names})
    comp_df = comp_df.merge(comp_sector, on="company_name", how="left").fillna(
        {"sector_norm": "Other", "market_cap_bucket": "small"}
    )

    company_sector_oh = _one_hot(comp_df["sector_norm"],        SECTORS)            # (C,12)
    company_cap_oh    = _one_hot(comp_df["market_cap_bucket"],  MARKET_CAP_BUCKETS) # (C,3)
    company_x         = np.concatenate([company_sector_oh, company_cap_oh], axis=1) # (C,15)

    # ── 8. Stock node features ────────────────────────────────────────────────
    weekly_prices = _daily_to_weekly(price_daily, start_date)

    # Map stock sector from meta
    stock_df = pd.DataFrame({"symbol": valid_symbols, "stock_id": range(n_stocks)})
    stock_df = stock_df.merge(
        meta_sym[["symbol", "sector_norm"]].drop_duplicates("symbol"),
        on="symbol", how="left"
    ).fillna("Other")

    stock_sector_oh = _one_hot(stock_df["sector_norm"], SECTORS)   # (S,12)

    price_stats = (
        weekly_prices.groupby("symbol")["weekly_return"]
        .agg(["mean", "std"])
        .reindex(valid_symbols, fill_value=0.0)
        .reset_index(drop=True)
    )
    stock_ret_feats = np.stack([
        price_stats["mean"].values * 100.0,
        price_stats["std"].fillna(0.0).values * 100.0,
    ], axis=1).astype(np.float32)

    stock_x = np.concatenate([stock_sector_oh, stock_ret_feats], axis=1)  # (S,14)

    # ── 9. Build HeteroData ───────────────────────────────────────────────────
    graph = HeteroData()

    graph["insider"].x = torch.from_numpy(insider_x)
    graph["company"].x = torch.from_numpy(company_x)
    graph["stock"].x   = torch.from_numpy(stock_x)

    graph["insider"].y = torch.tensor(pseudo_labels, dtype=torch.long)

    # Attach names for interpretability
    graph["insider"].names = insider_names

    # ── Edge 1: insider ─ affiliated_with ─> company ─────────────────────────
    affil = disc[["insider_id", "company_id"]].dropna().drop_duplicates()
    affil = affil.astype(int)
    src_aff = torch.tensor(affil["insider_id"].values, dtype=torch.long)
    dst_aff = torch.tensor(affil["company_id"].values,  dtype=torch.long)
    graph["insider", "affiliated_with", "company"].edge_index = torch.stack([src_aff, dst_aff])
    graph["company", "rev_affiliated_with", "insider"].edge_index = torch.stack([dst_aff, src_aff])

    # ── Edge 2: insider ─ connected_to ─> insider ────────────────────────────
    # Connect insiders who share the same company AND category
    # (same-company colleagues are structurally related in disclosure networks)
    conn_pairs: set[tuple[int,int]] = set()

    # Method A: "Immediate relative" entries at same company on same day
    imm_rel = disc[disc["category"] == "Immediate_Relative"].copy()
    if not imm_rel.empty:
        # For each Immediate Relative, find Promoter/Director at same company on same date
        for _, rel_row in imm_rel.iterrows():
            cid = rel_row.get("company_id")
            date_r = rel_row.get("acq_from_date")
            if pd.isna(cid) or pd.isna(date_r):
                continue
            primaries = disc[
                (disc["company_id"] == cid) &
                (disc["category"].isin(["Promoter", "Director", "KMP"])) &
                (disc["acq_from_date"] == date_r)
            ]
            for _, prow in primaries.iterrows():
                a, b = int(rel_row["insider_id"]), int(prow["insider_id"])
                if a != b:
                    conn_pairs.add((min(a,b), max(a,b)))

    # Method B: Insiders from same company who traded within the same 4-week window
    trade_windows = disc_with_price[["insider_id", "company_id", "week"]].dropna().astype(int)
    for (cid, week), grp in trade_windows.groupby(["company_id", "week"]):
        ids = grp["insider_id"].unique()
        if len(ids) > 1:
            for i in range(len(ids)):
                for j in range(i+1, min(i+4, len(ids))):  # cap fan-out
                    conn_pairs.add((int(ids[i]), int(ids[j])))

    if conn_pairs:
        conn_arr = np.array(list(conn_pairs), dtype=np.int64)
        src_c = torch.tensor(
            np.concatenate([conn_arr[:,0], conn_arr[:,1]]), dtype=torch.long
        )
        dst_c = torch.tensor(
            np.concatenate([conn_arr[:,1], conn_arr[:,0]]), dtype=torch.long
        )
    else:
        src_c = dst_c = torch.zeros(0, dtype=torch.long)

    graph["insider", "connected_to", "insider"].edge_index = torch.stack([src_c, dst_c])
    print(f"  Connection edges (undirected): {len(conn_pairs)}")

    # ── Edge 3: company ─ has_stock ─> stock ─────────────────────────────────
    # Only for companies that have a matching symbol in valid_symbols
    sym_comp = disc_with_price[["company_name", "stock_id"]].drop_duplicates()
    sym_comp["company_id"] = sym_comp["company_name"].map(company2id)
    sym_comp = sym_comp.dropna().astype({"company_id": int, "stock_id": int})
    sym_comp = sym_comp.drop_duplicates(subset=["company_id"])  # 1:1

    src_cs = torch.tensor(sym_comp["company_id"].values, dtype=torch.long)
    dst_cs = torch.tensor(sym_comp["stock_id"].values,   dtype=torch.long)
    graph["company", "has_stock",      "stock"].edge_index = torch.stack([src_cs, dst_cs])
    graph["stock",   "rev_has_stock", "company"].edge_index = torch.stack([dst_cs, src_cs])

    # ── Edge 4: insider ─ trades ─> stock ────────────────────────────────────
    trade_agg = (
        disc_with_price.groupby(["insider_id", "stock_id"])
        .agg(
            num_trades = ("insider_id", "count"),
            avg_value  = ("value",      "mean"),
            avg_qty    = ("quantity",   "mean"),
            buy_ratio  = ("is_buy",     "mean"),
        )
        .reset_index()
    )
    for col in ["num_trades", "avg_value", "avg_qty"]:
        col_max = trade_agg[col].max()
        if col_max > 0:
            trade_agg[col] = trade_agg[col] / col_max

    edge_attr = torch.tensor(
        trade_agg[["num_trades", "avg_value", "avg_qty", "buy_ratio"]].values,
        dtype=torch.float32,
    )
    src_tr = torch.tensor(trade_agg["insider_id"].values, dtype=torch.long)
    dst_tr = torch.tensor(trade_agg["stock_id"].values,   dtype=torch.long)

    graph["insider", "trades",     "stock"].edge_index = torch.stack([src_tr, dst_tr])
    graph["insider", "trades",     "stock"].edge_attr  = edge_attr
    graph["stock",   "rev_trades", "insider"].edge_index = torch.stack([dst_tr, src_tr])
    graph["stock",   "rev_trades", "insider"].edge_attr  = edge_attr

    return graph, insider_df


if __name__ == "__main__":
    g, df = build_real_graph()
    print("\nGraph summary:")
    print(f"  insider x : {g['insider'].x.shape}")
    print(f"  company x : {g['company'].x.shape}")
    print(f"  stock   x : {g['stock'].x.shape}")
    print(f"  labels    : {g['insider'].y.shape}  anomalous={g['insider'].y.sum().item()}")
    for et in g.edge_types:
        print(f"  {str(et):<55} {g[et].edge_index.shape}")
