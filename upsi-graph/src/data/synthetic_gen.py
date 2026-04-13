"""
synthetic_gen.py — Synthetic data generator for UPSI-Graph.

Generates a complete synthetic dataset with:
  - 300 insiders, 50 companies, 50 stocks (1:1 company→stock)
  - ~150 connected_to edges in 12-15 social/family clusters
  - ~5000 trade edges across 100 weekly snapshots
  - 6 injected anomaly patterns with ground truth labels

Output (written to data/synthetic/):
    insiders.csv
    companies.csv
    stocks.csv
    trades.csv
    connections.csv
    affiliations.csv
    stock_prices.csv
    ground_truth.csv
    anomaly_metadata.json

Run:
    python -m src.data.synthetic_gen
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Output directory ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # upsi-graph/
OUT_DIR = PROJECT_ROOT / "data" / "synthetic"

# ── Dataset size constants ────────────────────────────────────────────────────
NUM_INSIDERS = 300
NUM_COMPANIES = 50
NUM_STOCKS = 50          # 1:1 mapping: stock_i belongs to company_i
NUM_SNAPSHOTS = 100      # weekly snapshots (~2 years)
TARGET_BG_TRADES = 4700  # background trades; anomaly trades bring total to ~5000

# ── Vocabulary ────────────────────────────────────────────────────────────────
CATEGORIES = [
    "Promoter", "Director", "KMP",
    "Immediate_Relative", "Designated_Person", "Other",
]
RELATIONSHIP_TYPES = ["spouse", "parent", "sibling", "child", "in_law", "business_associate"]
ROLES = ["Promoter", "Director", "KMP", "Designated_Person"]
SECTORS = [
    "Financial_Services", "Information_Technology", "Consumer_Goods", "Automobile",
    "Pharmaceuticals", "Energy", "Metals", "Telecom", "Infrastructure",
    "Healthcare", "Real_Estate", "Chemicals",
]
MARKET_CAP_BUCKETS = ["small", "mid", "large"]

# Start date (first Monday of 2022)
START_DATE = date(2022, 1, 3)

# ── Anomaly cluster membership (insider indices 0-19) ─────────────────────────
CLUSTER_A_IDS = [0, 1, 2, 3]           # Family ring
CLUSTER_B_IDS = [4, 5, 6]              # Tippee chain
CLUSTER_C_IDS = [7, 8, 9]              # Cross-company coordination
CLUSTER_D_IDS = [10, 11, 12]           # Volume spike
CLUSTER_E_IDS = [13, 14, 15, 16, 17]  # Temporal burst
CLUSTER_F_IDS = [18, 19]              # Mirror / wash trading

ALL_ANOMALOUS: set[int] = set(
    CLUSTER_A_IDS + CLUSTER_B_IDS + CLUSTER_C_IDS
    + CLUSTER_D_IDS + CLUSTER_E_IDS + CLUSTER_F_IDS
)

# ── Target stocks per anomaly pattern ────────────────────────────────────────
STOCK_A = 7   # family ring buys this
STOCK_B = 12  # tippee chain buys this (same index as COMPANY_B)
STOCK_C1 = 5  # cross-company target 1  (same index as COMPANY_C)
STOCK_C2 = 18 # cross-company target 2
STOCK_D = 22  # volume spike target
STOCK_F = 9   # mirror trading target

# ── Target companies for anomaly affiliations ────────────────────────────────
COMPANY_B = 12  # tipper (insider 4) is affiliated here
COMPANY_C = 5   # cluster C insiders are affiliated here


# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

def week_to_date(week: int) -> str:
    """Return the Monday date for the given week index (0-indexed)."""
    return (START_DATE + timedelta(weeks=week)).isoformat()


def _indian_first_name() -> str:
    firsts = [
        "Rajesh", "Priya", "Amit", "Sunita", "Vikram", "Deepa", "Suresh", "Anita",
        "Rohit", "Kavitha", "Arjun", "Meena", "Sanjay", "Pooja", "Nikhil", "Asha",
        "Rahul", "Geeta", "Anil", "Rekha", "Manoj", "Shobha", "Vivek", "Usha",
        "Kiran", "Lalita", "Dinesh", "Sarla", "Vijay", "Nirmala", "Prakash", "Kamla",
        "Ravi", "Sudha", "Ajay", "Padma", "Naveen", "Savita", "Ramesh", "Hema",
        "Sunil", "Radha", "Pankaj", "Manju", "Sanjeev", "Rani", "Mohit", "Lata",
        "Tarun", "Madhuri",
    ]
    return random.choice(firsts)


def _indian_last_name() -> str:
    lasts = [
        "Kumar", "Sharma", "Singh", "Gupta", "Patel", "Shah", "Mehta", "Joshi",
        "Nair", "Reddy", "Iyer", "Bhat", "Pillai", "Menon", "Verma", "Mishra",
        "Tiwari", "Pandey", "Dubey", "Tripathi", "Agarwal", "Bansal", "Garg",
        "Mittal", "Goyal", "Jain", "Khandelwal", "Mahajan", "Khanna", "Arora",
        "Bose", "Chatterjee", "Mukherjee", "Das", "Roy", "Ghosh", "Sen", "Dey",
        "Malhotra", "Kapoor", "Chopra", "Kohli", "Taneja", "Batra", "Anand",
        "Saxena", "Sinha", "Yadav", "Chauhan", "Rathore",
    ]
    return random.choice(lasts)


def _company_name(idx: int) -> str:
    prefixes = [
        "Apex", "Bharat", "Credence", "Delta", "Emerge", "Falcon", "Galaxy",
        "Horizon", "Indus", "Jaguar", "Kiran", "Lotus", "Maxim", "Nexus",
        "Orient", "Pioneer", "Quantum", "Radiant", "Summit", "Titan",
        "Union", "Vertex", "Wave", "Xenith", "Yuvraj", "Zenith",
        "Asha", "Bright", "Crown", "Dawn", "Eagle", "Ferro", "Gold",
        "Hansa", "Icon", "Jyoti", "Kalpana", "Lahari", "Mahi", "Nova",
        "Orbit", "Pearl", "Quest", "Regal", "Sage", "Tara", "Udaya",
        "Vega", "Wind", "Xcel", "Yasho", "Zodiac",
    ]
    suffixes = ["Ltd", "Industries", "Corp", "Holdings", "Enterprises", "Finance"]
    return f"{prefixes[idx % len(prefixes)]} {random.choice(suffixes)}"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Companies
# ─────────────────────────────────────────────────────────────────────────────

def generate_companies() -> pd.DataFrame:
    """50 companies with sector and market-cap bucket."""
    rng = np.random.default_rng(SEED)
    records = []
    for i in range(NUM_COMPANIES):
        records.append({
            "company_id": i,
            "name": _company_name(i),
            "sector": SECTORS[i % len(SECTORS)],
            "market_cap_bucket": MARKET_CAP_BUCKETS[i % len(MARKET_CAP_BUCKETS)],
        })
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Stocks  (1:1 with companies)
# ─────────────────────────────────────────────────────────────────────────────

def generate_stocks(companies: pd.DataFrame) -> pd.DataFrame:
    """One stock per company, inheriting sector."""
    records = []
    for _, row in companies.iterrows():
        idx = int(row["company_id"])
        records.append({
            "stock_id": idx,
            "symbol": f"STOCK{idx:02d}",
            "company_id": idx,
            "sector": row["sector"],
        })
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Insiders
# ─────────────────────────────────────────────────────────────────────────────

def generate_insiders() -> pd.DataFrame:
    """300 insiders with names and categories."""
    seen_names: set[str] = set()
    records = []
    for i in range(NUM_INSIDERS):
        while True:
            name = f"{_indian_first_name()} {_indian_last_name()}"
            if name not in seen_names:
                seen_names.add(name)
                break
        category = CATEGORIES[i % len(CATEGORIES)]
        records.append({"insider_id": i, "name": name, "category": category})
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Social / family connections  (~150 edges, 12-15 clusters)
# ─────────────────────────────────────────────────────────────────────────────

def generate_connections(insiders: pd.DataFrame) -> pd.DataFrame:
    """
    Background social clusters for normal insiders (not the anomaly clusters).
    Anomaly-cluster-specific connections are added separately.
    """
    normal_ids = [i for i in range(NUM_INSIDERS) if i not in ALL_ANOMALOUS]

    edges: list[tuple[int, int, str]] = []
    used: set[int] = set()
    cluster_sizes = [5, 5, 4, 6, 5, 4, 5, 6, 4, 5, 4, 6, 5]  # 13 clusters, sum=64
    # We draw members from normal_ids so anomalous insiders aren't double-counted

    available = list(normal_ids)
    random.shuffle(available)

    ptr = 0
    for size in cluster_sizes:
        if ptr + size > len(available):
            break
        members = available[ptr : ptr + size]
        ptr += size
        # Near-complete graph within cluster (skip ~10 % of edges for realism)
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                if random.random() > 0.1:  # keep 90 %
                    rel = random.choice(RELATIONSHIP_TYPES)
                    edges.append((members[a], members[b], rel))

    records = [
        {"insider_id_1": a, "insider_id_2": b, "relationship_type": rel}
        for a, b, rel in edges
    ]
    return pd.DataFrame(records)


def generate_anomaly_connections() -> pd.DataFrame:
    """
    Connections that define the structural backbone of each anomaly cluster.
    """
    edges: list[dict[str, Any]] = []

    def add(a: int, b: int, rel: str) -> None:
        edges.append({"insider_id_1": a, "insider_id_2": b, "relationship_type": rel})

    # Cluster A: family ring  A-spouse-B, B-sibling-C, C-parent-D
    add(CLUSTER_A_IDS[0], CLUSTER_A_IDS[1], "spouse")
    add(CLUSTER_A_IDS[1], CLUSTER_A_IDS[2], "sibling")
    add(CLUSTER_A_IDS[2], CLUSTER_A_IDS[3], "parent")

    # Cluster B: tippee chain  4→5→6 (business_associate used as conduit)
    add(CLUSTER_B_IDS[0], CLUSTER_B_IDS[1], "business_associate")
    add(CLUSTER_B_IDS[1], CLUSTER_B_IDS[2], "business_associate")

    # Cluster C: cross-company trio  (colleagues at same company)
    add(CLUSTER_C_IDS[0], CLUSTER_C_IDS[1], "business_associate")
    add(CLUSTER_C_IDS[1], CLUSTER_C_IDS[2], "business_associate")
    add(CLUSTER_C_IDS[0], CLUSTER_C_IDS[2], "business_associate")

    # Cluster D: volume spike trio
    add(CLUSTER_D_IDS[0], CLUSTER_D_IDS[1], "sibling")
    add(CLUSTER_D_IDS[1], CLUSTER_D_IDS[2], "in_law")

    # Cluster E: temporal burst — loose chain
    for k in range(len(CLUSTER_E_IDS) - 1):
        add(CLUSTER_E_IDS[k], CLUSTER_E_IDS[k + 1], "business_associate")

    # Cluster F: mirror pair
    add(CLUSTER_F_IDS[0], CLUSTER_F_IDS[1], "spouse")

    return pd.DataFrame(edges)


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Affiliations  (insider → company, 1-2 per insider)
# ─────────────────────────────────────────────────────────────────────────────

def generate_affiliations(connections: pd.DataFrame) -> pd.DataFrame:
    """
    Assign each insider to 1-2 companies.
    Insiders in the same social cluster share ≥1 company.
    """
    records: list[dict[str, Any]] = []
    assigned: set[tuple[int, int]] = set()  # (insider_id, company_id)

    def add_affil(insider_id: int, company_id: int, role: str) -> None:
        key = (insider_id, company_id)
        if key not in assigned:
            assigned.add(key)
            records.append({"insider_id": insider_id, "company_id": company_id, "role": role})

    # Anomaly cluster affiliations first (deterministic)

    # Cluster A: all affiliated with company 7 (to be near STOCK_A=7)
    for iid in CLUSTER_A_IDS:
        add_affil(iid, 7, random.choice(ROLES))

    # Cluster B: insider 4 (tipper) is affiliated with COMPANY_B; 5 & 6 are NOT
    add_affil(CLUSTER_B_IDS[0], COMPANY_B, "Director")
    # Insiders 5 & 6 get affiliations with unrelated companies
    add_affil(CLUSTER_B_IDS[1], 30, "KMP")
    add_affil(CLUSTER_B_IDS[2], 31, "Designated_Person")

    # Cluster C: all affiliated with COMPANY_C
    for iid in CLUSTER_C_IDS:
        add_affil(iid, COMPANY_C, random.choice(ROLES))

    # Cluster D: all affiliated with company 22 (same as STOCK_D)
    for iid in CLUSTER_D_IDS:
        add_affil(iid, 22, random.choice(ROLES))

    # Cluster E: loosely spread across various companies
    for k, iid in enumerate(CLUSTER_E_IDS):
        add_affil(iid, 35 + k, random.choice(ROLES))

    # Cluster F: affiliated with company 9 (same as STOCK_F)
    for iid in CLUSTER_F_IDS:
        add_affil(iid, 9, random.choice(ROLES))

    # Normal insiders — assign based on cluster membership where possible
    # Build cluster map from connections
    cluster_company_map: dict[frozenset[int], int] = {}

    # For each connected pair, try to share a company
    for _, row in connections.iterrows():
        a, b = int(row["insider_id_1"]), int(row["insider_id_2"])
        if a in ALL_ANOMALOUS or b in ALL_ANOMALOUS:
            continue
        shared_company = None
        # Check if either already has an affil
        a_companies = [r["company_id"] for r in records if r["insider_id"] == a]
        b_companies = [r["company_id"] for r in records if r["insider_id"] == b]
        overlap = set(a_companies) & set(b_companies)
        if overlap:
            continue  # already share one
        if a_companies:
            shared_company = a_companies[0]
        elif b_companies:
            shared_company = b_companies[0]
        else:
            shared_company = random.randint(0, NUM_COMPANIES - 1)
        add_affil(a, shared_company, random.choice(ROLES))
        add_affil(b, shared_company, random.choice(ROLES))

    # Remaining normal insiders without any affiliation
    for iid in range(NUM_INSIDERS):
        already = [r for r in records if r["insider_id"] == iid]
        if not already:
            company = random.randint(0, NUM_COMPANIES - 1)
            add_affil(iid, company, random.choice(ROLES))
        # 30 % chance of a second affiliation
        if len(already) < 2 and random.random() < 0.30:
            company2 = random.randint(0, NUM_COMPANIES - 1)
            add_affil(iid, company2, random.choice(ROLES))

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Background trades
# ─────────────────────────────────────────────────────────────────────────────

def _sample_trade(
    trade_id: int,
    insider_id: int,
    stock_id: int,
    week: int,
    avg_quantity: float = 1000.0,
    avg_price: float = 500.0,
    volume_multiplier: float = 1.0,
    force_buy: bool | None = None,
) -> dict[str, Any]:
    quantity = max(10, int(np.random.lognormal(mean=np.log(avg_quantity * volume_multiplier), sigma=0.6)))
    price = avg_price * np.exp(np.random.normal(0, 0.05))
    value = round(quantity * price, 2)
    is_buy = force_buy if force_buy is not None else (random.random() > 0.45)
    is_market_mode = random.random() > 0.2
    return {
        "trade_id": trade_id,
        "insider_id": insider_id,
        "stock_id": stock_id,
        "week": week,
        "trade_date": week_to_date(week),
        "quantity": quantity,
        "value": value,
        "is_buy": int(is_buy),
        "is_market_mode": int(is_market_mode),
    }


def generate_background_trades(affiliations: pd.DataFrame) -> pd.DataFrame:
    """
    Distribute ~TARGET_BG_TRADES trades across normal insiders.
    Each insider trades stocks affiliated with their companies, mostly.
    """
    # Build insider → company → stock lookup
    affil_map: dict[int, list[int]] = {}
    for _, row in affiliations.iterrows():
        iid = int(row["insider_id"])
        cid = int(row["company_id"])
        affil_map.setdefault(iid, []).append(cid)

    normal_ids = [i for i in range(NUM_INSIDERS) if i not in ALL_ANOMALOUS]
    avg_price_per_stock = {s: round(np.random.uniform(100, 3000), 2) for s in range(NUM_STOCKS)}

    records: list[dict[str, Any]] = []
    tid = 0

    # How many trades per normal insider (Poisson-distributed, mean ~17)
    trades_per_insider = np.random.poisson(lam=TARGET_BG_TRADES / len(normal_ids), size=len(normal_ids))

    for idx, iid in enumerate(normal_ids):
        n = int(trades_per_insider[idx])
        if n == 0:
            continue
        companies = affil_map.get(iid, [random.randint(0, NUM_COMPANIES - 1)])
        # 70 % trades on affiliated stocks, 30 % on random stocks
        for _ in range(n):
            if random.random() < 0.70:
                stock_id = random.choice(companies)  # stock_id == company_id
            else:
                stock_id = random.randint(0, NUM_STOCKS - 1)
            week = random.randint(0, NUM_SNAPSHOTS - 1)
            avg_price = avg_price_per_stock[stock_id]
            records.append(_sample_trade(tid, iid, stock_id, week, avg_price=avg_price))
            tid += 1

    return pd.DataFrame(records), tid, avg_price_per_stock


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Anomaly trades (injected patterns)
# ─────────────────────────────────────────────────────────────────────────────

def generate_anomaly_trades(
    tid_start: int, avg_price_per_stock: dict[int, float]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Inject 6 anomaly patterns. Returns (trades_df, anomaly_metadata list).
    """
    records: list[dict[str, Any]] = []
    tid = tid_start
    meta: list[dict[str, Any]] = []

    # ── Cluster A: Family ring ────────────────────────────────────────────────
    weeks_a = [45, 46, 47]
    avg_qty_a = 800.0
    multiplier_a = random.uniform(3.0, 5.0)
    for iid in CLUSTER_A_IDS:
        for w in weeks_a:
            records.append(_sample_trade(tid, iid, STOCK_A, w,
                                         avg_quantity=avg_qty_a,
                                         avg_price=avg_price_per_stock[STOCK_A],
                                         volume_multiplier=multiplier_a,
                                         force_buy=True))
            tid += 1
    meta.append({
        "cluster_id": 1,
        "pattern": "family_ring",
        "description": "4 family-connected insiders coordinate buys on the same stock",
        "insiders": CLUSTER_A_IDS,
        "stocks": [STOCK_A],
        "weeks": weeks_a,
        "volume_multiplier": round(multiplier_a, 2),
    })

    # ── Cluster B: Tippee chain ───────────────────────────────────────────────
    week_b = 30
    multiplier_b = 4.0
    # Insider 4 (tipper) also trades to leave a footprint
    for iid in CLUSTER_B_IDS:
        records.append(_sample_trade(tid, iid, STOCK_B, week_b,
                                     avg_price=avg_price_per_stock[STOCK_B],
                                     volume_multiplier=multiplier_b,
                                     force_buy=True))
        tid += 1
    meta.append({
        "cluster_id": 2,
        "pattern": "tippee_chain",
        "description": "Insider (affiliated with company) tips chain A→B→C who all buy the company stock",
        "insiders": CLUSTER_B_IDS,
        "stocks": [STOCK_B],
        "weeks": [week_b],
        "volume_multiplier": multiplier_b,
        "tipper_company": COMPANY_B,
    })

    # ── Cluster C: Cross-company coordination ────────────────────────────────
    weeks_c = [60, 61, 62]
    for iid in CLUSTER_C_IDS:
        for w in weeks_c:
            for stock in [STOCK_C1, STOCK_C2]:
                records.append(_sample_trade(tid, iid, stock, w,
                                             avg_price=avg_price_per_stock[stock],
                                             force_buy=True))
                tid += 1
    meta.append({
        "cluster_id": 3,
        "pattern": "cross_company_coordination",
        "description": "3 insiders at same company coordinate trades on 2 different stocks",
        "insiders": CLUSTER_C_IDS,
        "stocks": [STOCK_C1, STOCK_C2],
        "weeks": weeks_c,
    })

    # ── Cluster D: Volume spike ───────────────────────────────────────────────
    week_d = 80
    multiplier_d = 10.0
    for iid in CLUSTER_D_IDS:
        records.append(_sample_trade(tid, iid, STOCK_D, week_d,
                                     avg_price=avg_price_per_stock[STOCK_D],
                                     volume_multiplier=multiplier_d,
                                     force_buy=True))
        tid += 1
    meta.append({
        "cluster_id": 4,
        "pattern": "volume_spike",
        "description": "3 connected insiders execute 10x-volume trades on the same stock",
        "insiders": CLUSTER_D_IDS,
        "stocks": [STOCK_D],
        "weeks": [week_d],
        "volume_multiplier": multiplier_d,
    })

    # ── Cluster E: Temporal burst ─────────────────────────────────────────────
    week_e = 55
    burst_stocks = [random.randint(0, NUM_STOCKS - 1) for _ in CLUSTER_E_IDS]
    for iid, stock in zip(CLUSTER_E_IDS, burst_stocks):
        records.append(_sample_trade(tid, iid, stock, week_e,
                                     avg_price=avg_price_per_stock[stock]))
        tid += 1
    meta.append({
        "cluster_id": 5,
        "pattern": "temporal_burst",
        "description": "5 loosely connected insiders who rarely trade all execute trades in the same week",
        "insiders": CLUSTER_E_IDS,
        "stocks": burst_stocks,
        "weeks": [week_e],
    })

    # ── Cluster F: Mirror / wash trading ─────────────────────────────────────
    week_f = 70
    mirror_quantity = int(np.random.lognormal(mean=np.log(1500), sigma=0.3))
    mirror_price = avg_price_per_stock[STOCK_F]
    # Insider 18 buys, insider 19 sells — equal quantities
    records.append({
        "trade_id": tid, "insider_id": CLUSTER_F_IDS[0], "stock_id": STOCK_F,
        "week": week_f, "trade_date": week_to_date(week_f),
        "quantity": mirror_quantity, "value": round(mirror_quantity * mirror_price, 2),
        "is_buy": 1, "is_market_mode": 1,
    })
    tid += 1
    records.append({
        "trade_id": tid, "insider_id": CLUSTER_F_IDS[1], "stock_id": STOCK_F,
        "week": week_f, "trade_date": week_to_date(week_f),
        "quantity": mirror_quantity, "value": round(mirror_quantity * mirror_price, 2),
        "is_buy": 0, "is_market_mode": 1,
    })
    tid += 1
    meta.append({
        "cluster_id": 6,
        "pattern": "mirror_wash_trading",
        "description": "2 connected insiders simultaneously buy and sell equal quantities of the same stock",
        "insiders": CLUSTER_F_IDS,
        "stocks": [STOCK_F],
        "weeks": [week_f],
        "buy_insider": CLUSTER_F_IDS[0],
        "sell_insider": CLUSTER_F_IDS[1],
        "quantity": mirror_quantity,
    })

    return pd.DataFrame(records), meta


# ─────────────────────────────────────────────────────────────────────────────
# Step 8 — Ground truth
# ─────────────────────────────────────────────────────────────────────────────

CLUSTER_LABEL_MAP = {
    **{i: (1, "family_ring") for i in CLUSTER_A_IDS},
    **{i: (2, "tippee_chain") for i in CLUSTER_B_IDS},
    **{i: (3, "cross_company_coordination") for i in CLUSTER_C_IDS},
    **{i: (4, "volume_spike") for i in CLUSTER_D_IDS},
    **{i: (5, "temporal_burst") for i in CLUSTER_E_IDS},
    **{i: (6, "mirror_wash_trading") for i in CLUSTER_F_IDS},
}


def generate_ground_truth() -> pd.DataFrame:
    """One row per insider with anomaly label."""
    records = []
    for iid in range(NUM_INSIDERS):
        if iid in ALL_ANOMALOUS:
            cluster_id, anomaly_type = CLUSTER_LABEL_MAP[iid]
            records.append({
                "insider_id": iid,
                "is_anomalous": 1,
                "cluster_id": cluster_id,
                "anomaly_type": anomaly_type,
            })
        else:
            records.append({
                "insider_id": iid,
                "is_anomalous": 0,
                "cluster_id": 0,
                "anomaly_type": "normal",
            })
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 9 — Synthetic stock prices  (weekly OHLCV per stock)
# ─────────────────────────────────────────────────────────────────────────────

def generate_stock_prices(avg_price_per_stock: dict[int, float]) -> pd.DataFrame:
    """
    Simulate weekly GBM price paths for all 50 stocks across 100 snapshots.
    Columns: stock_id, week, open, high, low, close, volume, weekly_return
    """
    records: list[dict[str, Any]] = []
    for stock_id, start_price in avg_price_per_stock.items():
        price = start_price
        for week in range(NUM_SNAPSHOTS):
            # Geometric Brownian Motion step (weekly)
            ret = np.random.normal(loc=0.001, scale=0.03)  # slight upward drift
            price = max(1.0, price * np.exp(ret))
            intra_range = price * abs(np.random.normal(0, 0.015))
            open_p = round(price * np.exp(np.random.normal(0, 0.005)), 2)
            high_p = round(price + intra_range, 2)
            low_p = round(price - intra_range, 2)
            close_p = round(price, 2)
            vol = max(1000, int(np.random.lognormal(mean=np.log(500_000), sigma=0.7)))
            records.append({
                "stock_id": stock_id,
                "week": week,
                "date": week_to_date(week),
                "open": open_p,
                "high": high_p,
                "low": max(1.0, round(low_p, 2)),
                "close": close_p,
                "volume": vol,
                "weekly_return": round(ret, 6),
            })
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUT_DIR}")

    # Companies & stocks
    print("Generating companies and stocks...")
    companies_df = generate_companies()
    stocks_df = generate_stocks(companies_df)
    companies_df.to_csv(OUT_DIR / "companies.csv", index=False)
    stocks_df.to_csv(OUT_DIR / "stocks.csv", index=False)

    # Insiders
    print("Generating insiders...")
    insiders_df = generate_insiders()
    insiders_df.to_csv(OUT_DIR / "insiders.csv", index=False)

    # Connections
    print("Generating social connections...")
    bg_connections_df = generate_connections(insiders_df)
    anomaly_connections_df = generate_anomaly_connections()
    connections_df = pd.concat([bg_connections_df, anomaly_connections_df], ignore_index=True)
    connections_df.to_csv(OUT_DIR / "connections.csv", index=False)

    # Affiliations
    print("Generating company affiliations...")
    affiliations_df = generate_affiliations(connections_df)
    affiliations_df.to_csv(OUT_DIR / "affiliations.csv", index=False)

    # Background trades
    print("Generating background trades...")
    bg_trades_df, tid_next, avg_price_per_stock = generate_background_trades(affiliations_df)

    # Anomaly trades
    print("Injecting anomaly patterns...")
    anomaly_trades_df, anomaly_meta = generate_anomaly_trades(tid_next, avg_price_per_stock)

    # Combine and sort trades
    trades_df = pd.concat([bg_trades_df, anomaly_trades_df], ignore_index=True)
    trades_df = trades_df.sort_values(["week", "trade_id"]).reset_index(drop=True)
    trades_df.to_csv(OUT_DIR / "trades.csv", index=False)

    # Stock prices
    print("Generating synthetic stock price series...")
    prices_df = generate_stock_prices(avg_price_per_stock)
    prices_df.to_csv(OUT_DIR / "stock_prices.csv", index=False)

    # Ground truth
    print("Writing ground truth labels...")
    gt_df = generate_ground_truth()
    gt_df.to_csv(OUT_DIR / "ground_truth.csv", index=False)

    # Anomaly metadata
    meta_out = {
        "description": "Planted anomaly clusters in the synthetic UPSI-Graph dataset",
        "num_anomalous_insiders": len(ALL_ANOMALOUS),
        "num_normal_insiders": NUM_INSIDERS - len(ALL_ANOMALOUS),
        "clusters": anomaly_meta,
    }
    with open(OUT_DIR / "anomaly_metadata.json", "w") as f:
        json.dump(meta_out, f, indent=2)

    # Summary statistics
    print("\n=== Dataset Summary ===")
    print(f"  Companies        : {len(companies_df)}")
    print(f"  Stocks           : {len(stocks_df)}")
    print(f"  Insiders         : {len(insiders_df)}  (anomalous={len(ALL_ANOMALOUS)}, normal={NUM_INSIDERS - len(ALL_ANOMALOUS)})")
    print(f"  Connections      : {len(connections_df)}  (edges, each represents undirected pair)")
    print(f"  Affiliations     : {len(affiliations_df)}")
    print(f"  Total trades     : {len(trades_df)}  (bg={len(bg_trades_df)}, anomaly={len(anomaly_trades_df)})")
    print(f"  Weekly snapshots : {NUM_SNAPSHOTS}  ({START_DATE} → {week_to_date(NUM_SNAPSHOTS - 1)})")
    print(f"  Stock price rows : {len(prices_df)}")
    print(f"\nFiles written to: {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
