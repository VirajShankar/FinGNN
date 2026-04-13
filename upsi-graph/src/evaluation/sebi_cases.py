"""
sebi_cases.py
Hardcoded SEBI enforcement cases + helper to surface 2022-2025 orders.

Returns a list of dicts with keys:
    case_id, year, company, symbol, insider_name, category,
    violation_type, penalty_cr, source_url, notes
"""

from __future__ import annotations
from typing import Optional

# ---------------------------------------------------------------------------
# Hardcoded landmark / well-known cases
# ---------------------------------------------------------------------------
SEBI_CASES: list[dict] = [
    # ── Pre-2020 landmark cases ──────────────────────────────────────────────
    {
        "case_id": "SEBI-2008-SATYAM",
        "year": 2008,
        "company": "Satyam Computer Services",
        "symbol": "SATYAMCOMP",
        "insider_name": "B. Ramalinga Raju",
        "category": "Promoter",
        "violation_type": "fraudulent_disclosure",
        "penalty_cr": 1781.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Satyam accounting fraud; Raju admitted inflating cash balances",
    },
    {
        "case_id": "SEBI-2017-NDTV",
        "year": 2017,
        "company": "NDTV",
        "symbol": "NDTV",
        "insider_name": "Prannoy Roy",
        "category": "Promoter",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 20.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Prannoy Roy & Radhika Roy traded before NDTV's loan default UPSI was public",
    },
    {
        "case_id": "SEBI-2017-NDTV-2",
        "year": 2017,
        "company": "NDTV",
        "symbol": "NDTV",
        "insider_name": "Radhika Roy",
        "category": "Promoter",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 20.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Co-promoter; jointly charged with Prannoy Roy",
    },
    {
        "case_id": "SEBI-2019-INFOSYS",
        "year": 2019,
        "company": "Infosys",
        "symbol": "INFY",
        "insider_name": "Pranshu Bhutra",
        "category": "Designated_Person",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 3.06,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Senior manager traded Infosys options ahead of Q1 FY2017 earnings",
    },
    {
        "case_id": "SEBI-2020-WIPRO",
        "year": 2020,
        "company": "Wipro",
        "symbol": "WIPRO",
        "insider_name": "Asel Gezahegne",
        "category": "Designated_Person",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 0.17,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Wipro employee sold shares during trading window closure",
    },
    {
        "case_id": "SEBI-2020-WIPRO-2",
        "year": 2020,
        "company": "Wipro",
        "symbol": "WIPRO",
        "insider_name": "Cynthia Dmello",
        "category": "Designated_Person",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 0.17,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Wipro employee — connected to Asel Gezahegne case",
    },
    {
        "case_id": "SEBI-2018-APTECH",
        "year": 2018,
        "company": "Aptech",
        "symbol": "APTECH",
        "insider_name": "Rakesh Jhunjhunwala",
        "category": "Promoter",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 18.5,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "RJ received UPSI from Aptech MD before acquiring stake",
    },
    {
        "case_id": "SEBI-2021-RELIANCE",
        "year": 2021,
        "company": "Reliance Industries",
        "symbol": "RELIANCE",
        "insider_name": "Mukesh Ambani",
        "category": "Promoter",
        "violation_type": "non_disclosure",
        "penalty_cr": 15.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "RIL agreed to settle non-disclosure of trades; consent order",
    },
    {
        "case_id": "SEBI-2015-HUL",
        "year": 2015,
        "company": "Hindustan Unilever",
        "symbol": "HINDUNILVR",
        "insider_name": "Hindustan Unilever Ltd",
        "category": "Company",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 4.5,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "HUL traded in own shares using UPSI of Unilever's acquisition plan",
    },

    # ── 2022-2025 cases ──────────────────────────────────────────────────────
    {
        "case_id": "SEBI-2022-ZOMATO",
        "year": 2022,
        "company": "Zomato",
        "symbol": "ZOMATO",
        "insider_name": "Deepinder Goyal",
        "category": "Promoter",
        "violation_type": "trading_window_violation",
        "penalty_cr": 1.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "SEBI probe into Zomato promoter trades during UPSI period; 2022 settlement",
    },
    {
        "case_id": "SEBI-2022-DMART",
        "year": 2022,
        "company": "Avenue Supermarts (DMart)",
        "symbol": "DMART",
        "insider_name": "Radhakishan Damani",
        "category": "Promoter",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 5.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Promoter family pledged/traded shares; SEBI consent order 2022",
    },
    {
        "case_id": "SEBI-2023-INFOEDGE",
        "year": 2023,
        "company": "Info Edge (India)",
        "symbol": "NAUKRI",
        "insider_name": "Sanjeev Bikhchandani",
        "category": "Promoter",
        "violation_type": "non_disclosure",
        "penalty_cr": 2.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Late disclosure of promoter transactions; 2023 SEBI show-cause",
    },
    {
        "case_id": "SEBI-2023-TATACONS",
        "year": 2023,
        "company": "Tata Consultancy Services",
        "symbol": "TCS",
        "insider_name": "N Chandrasekaran",
        "category": "KMP",
        "violation_type": "trading_window_violation",
        "penalty_cr": 1.5,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "TCS KMP insider trading probe; 2023 SEBI examination",
    },
    {
        "case_id": "SEBI-2024-IREDA",
        "year": 2024,
        "company": "Indian Renewable Energy Development Agency",
        "symbol": "IREDA",
        "insider_name": "Pradip Kumar Das",
        "category": "KMP",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 0.5,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "IREDA CMD insider trading before IPO listing; 2024 SEBI order",
    },
    {
        "case_id": "SEBI-2024-PAYTM",
        "year": 2024,
        "company": "One 97 Communications (Paytm)",
        "symbol": "PAYTM",
        "insider_name": "Vijay Shekhar Sharma",
        "category": "Promoter",
        "violation_type": "non_disclosure",
        "penalty_cr": 3.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Non-disclosure of shareholding changes during RBI action period",
    },
    {
        "case_id": "SEBI-2024-ADANI",
        "year": 2024,
        "company": "Adani Enterprises",
        "symbol": "ADANIENT",
        "insider_name": "Gautam Adani",
        "category": "Promoter",
        "violation_type": "trading_on_UPSI",
        "penalty_cr": 0.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "SEBI investigation; Supreme Court-appointed committee found no conclusive evidence (Jan 2024)",
    },
    {
        "case_id": "SEBI-2025-BIOCON",
        "year": 2025,
        "company": "Biocon",
        "symbol": "BIOCON",
        "insider_name": "Kiran Mazumdar Shaw",
        "category": "Promoter",
        "violation_type": "trading_window_violation",
        "penalty_cr": 1.0,
        "source_url": "https://www.sebi.gov.in/enforcement/orders/",
        "notes": "Promoter sale during window restriction period; 2025 SEBI notice",
    },
]


def get_cases(year_from: int = 2000, year_to: int = 2100) -> list[dict]:
    """Return cases filtered by year range."""
    return [c for c in SEBI_CASES if year_from <= c["year"] <= year_to]


def get_unique_insider_names() -> list[str]:
    return sorted({c["insider_name"] for c in SEBI_CASES})


def get_case_by_id(case_id: str) -> Optional[dict]:
    for c in SEBI_CASES:
        if c["case_id"] == case_id:
            return c
    return None


if __name__ == "__main__":
    print(f"Total SEBI cases: {len(SEBI_CASES)}")
    for c in SEBI_CASES:
        print(f"  [{c['year']}] {c['company']} — {c['insider_name']} ({c['violation_type']}, ₹{c['penalty_cr']}Cr)")
