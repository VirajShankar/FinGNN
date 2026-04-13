"""
synthetic_gen_large.py — Large synthetic dataset generator for UPSI-Graph.

Scales the original 300-insider dataset to 1500 insiders, keeping the same
6.67% anomaly rate (100 anomalous) with 5 instances of each of the 6 original
anomaly patterns. This gives ~20 anomalies in the validation set vs ~4 before,
making evaluation metrics far more stable.

Dataset size:
  - 1500 insiders  (100 anomalous, 1400 normal)
  - 150 companies / 150 stocks (1:1 mapping)
  - 156 weekly snapshots (~3 years)
  - ~23500 background trades + anomaly trades
  - 5 repetitions of each of 6 anomaly patterns

Anomaly pattern multipliers are set slightly lower than the original dataset
to make the problem more realistic:
  - Family ring:   2.5–3.5x  (was 3–5x)
  - Tippee chain:  3.0x      (was 4.0x)
  - Volume spike:  7.0x      (was 10.0x)
  - Others:        unchanged

Output (written to data/synthetic_large/):
    insiders.csv, companies.csv, stocks.csv, trades.csv,
    connections.csv, affiliations.csv, stock_prices.csv,
    ground_truth.csv, anomaly_metadata.json

Run:
    python -m src.data.synthetic_gen_large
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
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "data" / "synthetic_large"

# ── Dataset size constants ────────────────────────────────────────────────────
NUM_INSIDERS   = 1500
NUM_COMPANIES  = 150
NUM_STOCKS     = 150        # 1:1 mapping: stock_i belongs to company_i
NUM_SNAPSHOTS  = 156        # weekly snapshots (~3 years)
TARGET_BG_TRADES = 23500   # background trades; anomaly trades bring total to ~24000

# ── Vocabulary (same as original) ────────────────────────────────────────────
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

START_DATE = date(2022, 1, 3)

# ── Anomaly cluster layout ────────────────────────────────────────────────────
# 5 instances of each of 6 patterns = 100 anomalous insiders (0–99)
# Normal insiders: 100–1499
NUM_PATTERN_REPS = 5

# Insider ID blocks per pattern (each repetition is one contiguous block)
_A_START = 0    # family ring:   5 × 4 members = 20  → insiders  0–19
_B_START = 20   # tippee chain:  5 × 3 members = 15  → insiders 20–34
_C_START = 35   # cross-company: 5 × 3 members = 15  → insiders 35–49
_D_START = 50   # volume spike:  5 × 3 members = 15  → insiders 50–64
_E_START = 65   # temporal burst:5 × 5 members = 25  → insiders 65–89
_F_START = 90   # mirror wash:   5 × 2 members = 10  → insiders 90–99

# Stock IDs reserved for anomaly patterns (spread across 0–149)
# Each pattern repetition k uses a dedicated stock slot:
#   family ring k      → stock  0 + k*25
#   tippee chain k     → stock  1 + k*25
#   cross-company k    → stocks (2 + k*25, 3 + k*25)
#   volume spike k     → stock  4 + k*25
#   mirror wash k      → stock  5 + k*25
#   temporal burst k   → random stocks (assigned at generation time)
STEP = 25  # spacing between pattern repetitions in stock space


def _stock_for(pattern: str, rep: int, slot: int = 0) -> int:
    """Return the stock ID for a given pattern repetition."""
    base = {"A": 0, "B": 1, "C": 2, "D": 4, "F": 5}[pattern] + slot
    return base + rep * STEP


def _company_for(pattern: str, rep: int) -> int:
    """Return the company ID for a given pattern repetition (== stock ID for 1:1 mapping)."""
    return _stock_for(pattern, rep)


def _cluster_ids(pattern: str, rep: int) -> list[int]:
    """Return the insider IDs for a given pattern repetition."""
    sizes  = {"A": 4, "B": 3, "C": 3, "D": 3, "E": 5, "F": 2}
    starts = {"A": _A_START, "B": _B_START, "C": _C_START,
               "D": _D_START, "E": _E_START, "F": _F_START}
    size  = sizes[pattern]
    start = starts[pattern] + rep * size
    return list(range(start, start + size))


ALL_ANOMALOUS: set[int] = set(range(100))  # insiders 0–99


# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities  (identical to original generator)
# ─────────────────────────────────────────────────────────────────────────────

def week_to_date(week: int) -> str:
    return (START_DATE + timedelta(weeks=week)).isoformat()


def _indian_first_name() -> str:
    firsts = [
        "Rajesh", "Priya", "Amit", "Sunita", "Vikram", "Deepa", "Suresh", "Anita",
        "Rohit", "Kavitha", "Arjun", "Meena", "Sanjay", "Pooja", "Nikhil", "Asha",
        "Rahul", "Geeta", "Anil", "Rekha", "Manoj", "Shobha", "Vivek", "Usha",
        "Kiran", "Lalita", "Dinesh", "Sarla", "Vijay", "Nirmala", "Prakash", "Kamla",
        "Ravi", "Sudha", "Ajay", "Padma", "Naveen", "Savita", "Ramesh", "Hema",
        "Sunil", "Radha", "Pankaj", "Manju", "Sanjeev", "Rani", "Mohit", "Lata",
        "Tarun", "Madhuri", "Alok", "Bhavna", "Chirag", "Disha", "Gaurav", "Harini",
        "Ishaan", "Jaya", "Karan", "Laxmi", "Mihir", "Nandita", "Om", "Preeti",
        "Qadir", "Rupa", "Sachin", "Tanvi", "Umesh", "Vidya", "Wasim", "Yashvi",
        "Zara", "Aryan", "Bharat", "Chitra", "Dev", "Esha", "Firoz", "Girish",
        "Hina", "Indra", "Jalpa", "Kishan", "Lena", "Mohan", "Nisha", "Omkar",
        "Poonam", "Ratan", "Sita", "Trilok", "Uma", "Vinay", "Waqas", "Yamini",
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
        "Saxena", "Sinha", "Yadav", "Chauhan", "Rathore", "Chowdhury", "Pillai",
        "Sethi", "Ahuja", "Bajaj", "Choudhary", "Desai", "Fernandes", "Goel",
        "Hegde", "Irani", "Jha", "Karnik", "Lal", "Mitra", "Naik", "Oberoi",
        "Prasad", "Rao", "Subramaniam", "Thakur", "Upadhyay", "Varma", "Walia",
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
        "Vega", "Wind", "Xcel", "Yasho", "Zodiac", "Aero", "Blue",
        "Coral", "Dune", "Echo", "Flair", "Grove", "Haven", "Iris",
        "Jade", "Karma", "Lumino", "Metro", "Neon", "Onyx", "Prism",
        "Quill", "Rize", "Solar", "Terra", "Ultra", "Vista", "Wren",
        "Xara", "Yield", "Zeal", "Ambit", "Brook", "Crest", "Drift",
        "Ember", "Fuse", "Glide", "Helix", "Inova", "Jive", "Knot",
        "Lumen", "Myra", "Nuvox", "Opal", "Petal", "Quartz", "Revel",
        "Spire", "Torq", "Umbra", "Valor", "Whirl", "Xen", "Yonder",
        "Zara", "Acme", "Brio", "Comet", "Dexo", "Elara", "Forte",
        "Greco", "Hydra", "Iona", "Jubil", "Kove", "Lyra", "Magna",
        "Nara", "Orion", "Pyxis", "Qube", "Rova", "Strax", "Tycho",
        "Ulva", "Virgo", "Wayo", "Xeno", "Ynova", "Zepto",
    ]
    suffixes = ["Ltd", "Industries", "Corp", "Holdings", "Enterprises", "Finance"]
    return f"{prefixes[idx % len(prefixes)]} {random.choice(suffixes)}"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Companies & Stocks
# ─────────────────────────────────────────────────────────────────────────────

def generate_companies() -> pd.DataFrame:
    records = []
    for i in range(NUM_COMPANIES):
        records.append({
            "company_id": i,
            "name": _company_name(i),
            "sector": SECTORS[i % len(SECTORS)],
            "market_cap_bucket": MARKET_CAP_BUCKETS[i % len(MARKET_CAP_BUCKETS)],
        })
    return pd.DataFrame(records)


def generate_stocks(companies: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in companies.iterrows():
        idx = int(row["company_id"])
        records.append({
            "stock_id": idx,
            "symbol": f"STOCK{idx:03d}",
            "company_id": idx,
            "sector": row["sector"],
        })
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Insiders
# ─────────────────────────────────────────────────────────────────────────────

def generate_insiders() -> pd.DataFrame:
    seen_names: set[str] = set()
    records = []
    for i in range(NUM_INSIDERS):
        while True:
            name = f"{_indian_first_name()} {_indian_last_name()}"
            if name not in seen_names:
                seen_names.add(name)
                break
        records.append({"insider_id": i, "name": name, "category": CATEGORIES[i % len(CATEGORIES)]})
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Connections
# ─────────────────────────────────────────────────────────────────────────────

def generate_anomaly_connections() -> pd.DataFrame:
    """One connection block per pattern repetition."""
    edges: list[dict[str, Any]] = []

    def add(a: int, b: int, rel: str) -> None:
        edges.append({"insider_id_1": a, "insider_id_2": b, "relationship_type": rel})

    for rep in range(NUM_PATTERN_REPS):
        a_ids = _cluster_ids("A", rep)
        add(a_ids[0], a_ids[1], "spouse")
        add(a_ids[1], a_ids[2], "sibling")
        add(a_ids[2], a_ids[3], "parent")

        b_ids = _cluster_ids("B", rep)
        add(b_ids[0], b_ids[1], "business_associate")
        add(b_ids[1], b_ids[2], "business_associate")

        c_ids = _cluster_ids("C", rep)
        add(c_ids[0], c_ids[1], "business_associate")
        add(c_ids[1], c_ids[2], "business_associate")
        add(c_ids[0], c_ids[2], "business_associate")

        d_ids = _cluster_ids("D", rep)
        add(d_ids[0], d_ids[1], "sibling")
        add(d_ids[1], d_ids[2], "in_law")

        e_ids = _cluster_ids("E", rep)
        for k in range(len(e_ids) - 1):
            add(e_ids[k], e_ids[k + 1], "business_associate")

        f_ids = _cluster_ids("F", rep)
        add(f_ids[0], f_ids[1], "spouse")

    return pd.DataFrame(edges)


def generate_background_connections() -> pd.DataFrame:
    """~65 background social clusters for normal insiders."""
    normal_ids = [i for i in range(NUM_INSIDERS) if i not in ALL_ANOMALOUS]
    edges: list[tuple[int, int, str]] = []

    available = list(normal_ids)
    random.shuffle(available)

    # ~65 clusters of 4–7 members each
    cluster_sizes = [5, 6, 4, 6, 5, 4, 6, 5, 4, 5, 6, 4, 5, 6, 5, 4, 6,
                     5, 4, 5, 6, 4, 5, 5, 6, 4, 5, 6, 4, 5, 6, 5, 4, 6,
                     5, 4, 5, 6, 5, 4, 6, 5, 4, 5, 6, 4, 5, 6, 5, 4, 5,
                     6, 4, 5, 5, 6, 4, 5, 6, 5, 4, 6, 5, 4, 5]

    ptr = 0
    for size in cluster_sizes:
        if ptr + size > len(available):
            break
        members = available[ptr: ptr + size]
        ptr += size
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                if random.random() > 0.1:
                    edges.append((members[a], members[b], random.choice(RELATIONSHIP_TYPES)))

    return pd.DataFrame([
        {"insider_id_1": a, "insider_id_2": b, "relationship_type": r}
        for a, b, r in edges
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Affiliations
# ─────────────────────────────────────────────────────────────────────────────

def generate_affiliations(connections_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    assigned: set[tuple[int, int]] = set()

    def add_affil(iid: int, cid: int, role: str) -> None:
        key = (iid, cid)
        if key not in assigned:
            assigned.add(key)
            records.append({"insider_id": iid, "company_id": cid, "role": role})

    # Anomaly affiliations (deterministic per pattern/rep)
    for rep in range(NUM_PATTERN_REPS):
        # A: family ring — affiliated with the ring's company
        for iid in _cluster_ids("A", rep):
            add_affil(iid, _company_for("A", rep), random.choice(ROLES))

        # B: tipper (first member) affiliated with tippee company; others at unrelated companies
        b_ids = _cluster_ids("B", rep)
        add_affil(b_ids[0], _company_for("B", rep), "Director")
        add_affil(b_ids[1], min(NUM_COMPANIES - 1, 60 + rep * 5), "KMP")
        add_affil(b_ids[2], min(NUM_COMPANIES - 1, 61 + rep * 5), "Designated_Person")

        # C: all affiliated with cross-company's company
        for iid in _cluster_ids("C", rep):
            add_affil(iid, _company_for("C", rep), random.choice(ROLES))

        # D: all affiliated with volume-spike company
        for iid in _cluster_ids("D", rep):
            add_affil(iid, _company_for("D", rep), random.choice(ROLES))

        # E: loosely spread
        for k, iid in enumerate(_cluster_ids("E", rep)):
            add_affil(iid, min(NUM_COMPANIES - 1, 80 + rep * 5 + k), random.choice(ROLES))

        # F: both affiliated with mirror-wash company
        for iid in _cluster_ids("F", rep):
            add_affil(iid, _company_for("F", rep), random.choice(ROLES))

    # Normal insiders — cluster-aware then fallback
    for _, row in connections_df.iterrows():
        a, b = int(row["insider_id_1"]), int(row["insider_id_2"])
        if a in ALL_ANOMALOUS or b in ALL_ANOMALOUS:
            continue
        a_cos = [r["company_id"] for r in records if r["insider_id"] == a]
        b_cos = [r["company_id"] for r in records if r["insider_id"] == b]
        if set(a_cos) & set(b_cos):
            continue
        shared = a_cos[0] if a_cos else (b_cos[0] if b_cos else random.randint(0, NUM_COMPANIES - 1))
        add_affil(a, shared, random.choice(ROLES))
        add_affil(b, shared, random.choice(ROLES))

    for iid in range(NUM_INSIDERS):
        already = [r for r in records if r["insider_id"] == iid]
        if not already:
            add_affil(iid, random.randint(0, NUM_COMPANIES - 1), random.choice(ROLES))
        if len(already) < 2 and random.random() < 0.30:
            add_affil(iid, random.randint(0, NUM_COMPANIES - 1), random.choice(ROLES))

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Background trades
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
    quantity = max(10, int(np.random.lognormal(
        mean=np.log(avg_quantity * volume_multiplier), sigma=0.6)))
    price = avg_price * np.exp(np.random.normal(0, 0.05))
    value = round(quantity * price, 2)
    is_buy = force_buy if force_buy is not None else (random.random() > 0.45)
    return {
        "trade_id": trade_id,
        "insider_id": insider_id,
        "stock_id": stock_id,
        "week": week,
        "trade_date": week_to_date(week),
        "quantity": quantity,
        "value": value,
        "is_buy": int(is_buy),
        "is_market_mode": int(random.random() > 0.2),
    }


def generate_background_trades(
    affiliations: pd.DataFrame,
) -> tuple[pd.DataFrame, int, dict[int, float]]:
    rng_state = np.random.default_rng(SEED + 99)
    affil_map: dict[int, list[int]] = {}
    for _, row in affiliations.iterrows():
        affil_map.setdefault(int(row["insider_id"]), []).append(int(row["company_id"]))

    avg_price_per_stock = {s: round(np.random.uniform(100, 3000), 2) for s in range(NUM_STOCKS)}
    normal_ids = [i for i in range(NUM_INSIDERS) if i not in ALL_ANOMALOUS]

    records: list[dict[str, Any]] = []
    tid = 0
    trades_per_insider = np.random.poisson(
        lam=TARGET_BG_TRADES / len(normal_ids), size=len(normal_ids))

    for idx, iid in enumerate(normal_ids):
        n = int(trades_per_insider[idx])
        if n == 0:
            continue
        companies = affil_map.get(iid, [random.randint(0, NUM_COMPANIES - 1)])
        for _ in range(n):
            stock_id = (random.choice(companies) if random.random() < 0.70
                        else random.randint(0, NUM_STOCKS - 1))
            week = random.randint(0, NUM_SNAPSHOTS - 1)
            # ~8% of normal traders occasionally make a high-volume trade (decoy)
            decoy_mult = float(rng_state.uniform(1.3, 1.9)) if rng_state.random() < 0.15 else 1.0
            records.append(_sample_trade(
                tid, iid, stock_id, week,
                avg_price=avg_price_per_stock[stock_id],
                volume_multiplier=decoy_mult))
            tid += 1

    return pd.DataFrame(records), tid, avg_price_per_stock


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Anomaly trades
# ─────────────────────────────────────────────────────────────────────────────

def generate_anomaly_trades(
    tid_start: int,
    avg_price_per_stock: dict[int, float],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    tid = tid_start
    meta: list[dict[str, Any]] = []

    rng_state = np.random.default_rng(SEED + 1)

    for rep in range(NUM_PATTERN_REPS):
        # ── Pattern A: Family ring ────────────────────────────────────────
        a_ids   = _cluster_ids("A", rep)
        stock_a = _stock_for("A", rep)
        weeks_a = [30 + rep * 20, 31 + rep * 20, 32 + rep * 20]
        mult_a  = float(rng_state.uniform(1.3, 1.6))
        for iid in a_ids:
            for w in weeks_a:
                records.append(_sample_trade(
                    tid, iid, stock_a, w,
                    avg_price=avg_price_per_stock[stock_a],
                    volume_multiplier=mult_a, force_buy=True))
                tid += 1
        meta.append({
            "cluster_id": rep * 6 + 1,
            "pattern": "family_ring",
            "rep": rep,
            "insiders": a_ids,
            "stocks": [stock_a],
            "weeks": weeks_a,
            "volume_multiplier": round(mult_a, 2),
        })

        # ── Pattern B: Tippee chain ───────────────────────────────────────
        b_ids   = _cluster_ids("B", rep)
        stock_b = _stock_for("B", rep)
        week_b  = 40 + rep * 20
        for iid in b_ids:
            records.append(_sample_trade(
                tid, iid, stock_b, week_b,
                avg_price=avg_price_per_stock[stock_b],
                volume_multiplier=1.5, force_buy=True))
            tid += 1
        meta.append({
            "cluster_id": rep * 6 + 2,
            "pattern": "tippee_chain",
            "rep": rep,
            "insiders": b_ids,
            "stocks": [stock_b],
            "weeks": [week_b],
            "volume_multiplier": 1.8,
            "tipper_company": _company_for("B", rep),
        })

        # ── Pattern C: Cross-company coordination ─────────────────────────
        c_ids    = _cluster_ids("C", rep)
        stock_c1 = _stock_for("C", rep, slot=0)
        stock_c2 = _stock_for("C", rep, slot=1)
        weeks_c  = [50 + rep * 20, 51 + rep * 20, 52 + rep * 20]
        for iid in c_ids:
            for w in weeks_c:
                for stock in [stock_c1, stock_c2]:
                    records.append(_sample_trade(
                        tid, iid, stock, w,
                        avg_price=avg_price_per_stock[stock],
                        force_buy=True))
                    tid += 1
        meta.append({
            "cluster_id": rep * 6 + 3,
            "pattern": "cross_company_coordination",
            "rep": rep,
            "insiders": c_ids,
            "stocks": [stock_c1, stock_c2],
            "weeks": weeks_c,
        })

        # ── Pattern D: Volume spike ───────────────────────────────────────
        d_ids   = _cluster_ids("D", rep)
        stock_d = _stock_for("D", rep)
        week_d  = 60 + rep * 18
        for iid in d_ids:
            records.append(_sample_trade(
                tid, iid, stock_d, week_d,
                avg_price=avg_price_per_stock[stock_d],
                volume_multiplier=1.8, force_buy=True))
            tid += 1
        meta.append({
            "cluster_id": rep * 6 + 4,
            "pattern": "volume_spike",
            "rep": rep,
            "insiders": d_ids,
            "stocks": [stock_d],
            "weeks": [week_d],
            "volume_multiplier": 2.5,
        })

        # ── Pattern E: Temporal burst ─────────────────────────────────────
        e_ids     = _cluster_ids("E", rep)
        week_e    = 70 + rep * 16
        # spread across mid-range stocks to avoid pattern stock conflicts
        burst_stocks = [
            min(NUM_STOCKS - 1, 110 + rep * 5 + k) for k in range(len(e_ids))
        ]
        for iid, stock in zip(e_ids, burst_stocks):
            records.append(_sample_trade(
                tid, iid, stock, week_e,
                avg_price=avg_price_per_stock[stock]))
            tid += 1
        meta.append({
            "cluster_id": rep * 6 + 5,
            "pattern": "temporal_burst",
            "rep": rep,
            "insiders": e_ids,
            "stocks": burst_stocks,
            "weeks": [week_e],
        })

        # ── Pattern F: Mirror / wash trading ─────────────────────────────
        f_ids   = _cluster_ids("F", rep)
        stock_f = _stock_for("F", rep)
        week_f  = 80 + rep * 14
        mirror_qty = int(np.random.lognormal(mean=np.log(1500), sigma=0.3))
        mirror_price = avg_price_per_stock[stock_f]
        records.append({
            "trade_id": tid, "insider_id": f_ids[0], "stock_id": stock_f,
            "week": week_f, "trade_date": week_to_date(week_f),
            "quantity": mirror_qty, "value": round(mirror_qty * mirror_price, 2),
            "is_buy": 1, "is_market_mode": 1,
        })
        tid += 1
        records.append({
            "trade_id": tid, "insider_id": f_ids[1], "stock_id": stock_f,
            "week": week_f, "trade_date": week_to_date(week_f),
            "quantity": mirror_qty, "value": round(mirror_qty * mirror_price, 2),
            "is_buy": 0, "is_market_mode": 1,
        })
        tid += 1
        meta.append({
            "cluster_id": rep * 6 + 6,
            "pattern": "mirror_wash_trading",
            "rep": rep,
            "insiders": f_ids,
            "stocks": [stock_f],
            "weeks": [week_f],
            "buy_insider": f_ids[0],
            "sell_insider": f_ids[1],
            "quantity": mirror_qty,
        })

    return pd.DataFrame(records), meta


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Ground truth
# ─────────────────────────────────────────────────────────────────────────────

def _build_label_map() -> dict[int, tuple[int, str]]:
    label_map: dict[int, tuple[int, str]] = {}
    pattern_names = {
        "A": "family_ring", "B": "tippee_chain", "C": "cross_company_coordination",
        "D": "volume_spike", "E": "temporal_burst", "F": "mirror_wash_trading",
    }
    for rep in range(NUM_PATTERN_REPS):
        for k, pat in enumerate("ABCDEF"):
            cluster_id = rep * 6 + k + 1
            for iid in _cluster_ids(pat, rep):
                label_map[iid] = (cluster_id, pattern_names[pat])
    return label_map


def generate_ground_truth() -> pd.DataFrame:
    label_map = _build_label_map()
    records = []
    for iid in range(NUM_INSIDERS):
        if iid in ALL_ANOMALOUS:
            cid, atype = label_map[iid]
            records.append({"insider_id": iid, "is_anomalous": 1,
                             "cluster_id": cid, "anomaly_type": atype})
        else:
            records.append({"insider_id": iid, "is_anomalous": 0,
                             "cluster_id": 0, "anomaly_type": "normal"})
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Step 8 — Stock prices (GBM, same as original)
# ─────────────────────────────────────────────────────────────────────────────

def generate_stock_prices(avg_price_per_stock: dict[int, float]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for stock_id, start_price in avg_price_per_stock.items():
        price = start_price
        for week in range(NUM_SNAPSHOTS):
            ret = np.random.normal(loc=0.001, scale=0.03)
            price = max(1.0, price * np.exp(ret))
            intra_range = price * abs(np.random.normal(0, 0.015))
            records.append({
                "stock_id": stock_id,
                "week": week,
                "date": week_to_date(week),
                "open":   round(price * np.exp(np.random.normal(0, 0.005)), 2),
                "high":   round(price + intra_range, 2),
                "low":    round(max(1.0, price - intra_range), 2),
                "close":  round(price, 2),
                "volume": max(1000, int(np.random.lognormal(mean=np.log(500_000), sigma=0.7))),
                "weekly_return": round(ret, 6),
            })
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUT_DIR}")

    print("Generating companies and stocks...")
    companies_df = generate_companies()
    stocks_df    = generate_stocks(companies_df)
    companies_df.to_csv(OUT_DIR / "companies.csv", index=False)
    stocks_df.to_csv(OUT_DIR / "stocks.csv", index=False)

    print("Generating insiders...")
    insiders_df = generate_insiders()
    insiders_df.to_csv(OUT_DIR / "insiders.csv", index=False)

    print("Generating connections...")
    anom_conn_df = generate_anomaly_connections()
    bg_conn_df   = generate_background_connections()
    connections_df = pd.concat([anom_conn_df, bg_conn_df], ignore_index=True)
    connections_df.to_csv(OUT_DIR / "connections.csv", index=False)

    print("Generating affiliations...")
    affiliations_df = generate_affiliations(connections_df)
    affiliations_df.to_csv(OUT_DIR / "affiliations.csv", index=False)

    print("Generating background trades...")
    bg_trades_df, tid_next, avg_price_per_stock = generate_background_trades(affiliations_df)

    print("Injecting anomaly patterns...")
    anomaly_trades_df, anomaly_meta = generate_anomaly_trades(tid_next, avg_price_per_stock)

    trades_df = pd.concat([bg_trades_df, anomaly_trades_df], ignore_index=True)
    trades_df = trades_df.sort_values(["week", "trade_id"]).reset_index(drop=True)
    trades_df.to_csv(OUT_DIR / "trades.csv", index=False)

    print("Generating stock prices...")
    prices_df = generate_stock_prices(avg_price_per_stock)
    prices_df.to_csv(OUT_DIR / "stock_prices.csv", index=False)

    print("Writing ground truth...")
    gt_df = generate_ground_truth()
    gt_df.to_csv(OUT_DIR / "ground_truth.csv", index=False)

    meta_out = {
        "description": "Large synthetic UPSI-Graph dataset — 5 reps of each of 6 anomaly patterns",
        "num_anomalous_insiders": len(ALL_ANOMALOUS),
        "num_normal_insiders": NUM_INSIDERS - len(ALL_ANOMALOUS),
        "num_pattern_reps": NUM_PATTERN_REPS,
        "clusters": anomaly_meta,
    }
    with open(OUT_DIR / "anomaly_metadata.json", "w") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== Large Dataset Summary ===")
    print(f"  Insiders         : {len(insiders_df)}  "
          f"(anomalous={len(ALL_ANOMALOUS)}, normal={NUM_INSIDERS - len(ALL_ANOMALOUS)})")
    print(f"  Companies        : {len(companies_df)}")
    print(f"  Stocks           : {len(stocks_df)}")
    print(f"  Connections      : {len(connections_df)}")
    print(f"  Affiliations     : {len(affiliations_df)}")
    print(f"  Total trades     : {len(trades_df)}  "
          f"(bg={len(bg_trades_df)}, anomaly={len(anomaly_trades_df)})")
    print(f"  Weekly snapshots : {NUM_SNAPSHOTS}")
    print(f"  Stock price rows : {len(prices_df)}")
    print(f"  Anomaly clusters : {len(anomaly_meta)}")
    print(f"\nFiles written to: {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
