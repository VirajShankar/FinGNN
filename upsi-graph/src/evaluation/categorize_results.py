"""
categorize_results.py
Categorize top-200 GNN-flagged insiders and generate case studies + paper figures.

Categories
----------
    institutional       — fund managers, banks, NBFCs, insurance firms
    promoter_group      — promoters and their immediate relatives
    family_cluster      — multiple family members with correlated trades
    cross_company       — one person connected to multiple companies
    individual_anomaly  — single individual with no apparent cluster
    unknown             — insufficient data to classify

Outputs
-------
    results/real/categorized_flagged.csv
    results/real/category_report.txt
    results/real/case_studies/case_study_{1,2,3}.json
    paper/figures/flagged_categories.pdf
    paper/figures/score_by_category.pdf
    paper/figures/case_study_{1,2,3}.pdf
"""

from __future__ import annotations
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCORES_CSV       = PROJECT_ROOT / "results" / "real" / "gnn_scores_real.csv"
DISCLOSURES_CSV  = PROJECT_ROOT / "data" / "real" / "disclosures.csv"
PRICES_CSV       = PROJECT_ROOT / "data" / "real" / "stock_prices_real.csv"
RESULTS_DIR      = PROJECT_ROOT / "results" / "real"
CASE_STUDIES_DIR = RESULTS_DIR / "case_studies"
PAPER_FIGS       = PROJECT_ROOT / "paper" / "figures"

TOP_N = 200   # categorize top-N flagged insiders


# ─────────────────────────────────────────────────────────────────────────────
# Keyword helpers for rule-based categorisation
# ─────────────────────────────────────────────────────────────────────────────

_INSTITUTIONAL_KW = re.compile(
    r"(fund|trust|bank|insurance|investment|asset management|mutual|nbfc|"
    r"financial|capital|securities|ventures|pvt|ltd|limited|llp|inc|corp|"
    r"welfare|society|association|fii|fpi)",
    re.IGNORECASE,
)

_FAMILY_TITLES = re.compile(
    r"\b(wife|husband|son|daughter|father|mother|sister|brother|spouse|"
    r"relative|huf|karta)\b",
    re.IGNORECASE,
)

_PROMOTER_CATEGORIES = {"Promoter", "Immediate_Relative", "Immediate Relative"}

_DESIGNATED_CATEGORIES = {
    "Designated_Person", "Employees/Designated Employees",
    "KMP", "Key Managerial Personnel",
}


def _classify_name_category(name: str, category: str,
                             all_names_by_company: dict[str, list[str]]) -> str:
    """Rule-based classifier for a single insider."""
    n = str(name).strip()
    c = str(category).strip()

    if _INSTITUTIONAL_KW.search(n):
        return "institutional"

    if c in _PROMOTER_CATEGORIES:
        if _FAMILY_TITLES.search(n):
            return "family_cluster"
        return "promoter_group"

    # Check cross-company: if this person appears in >1 company's disclosure list
    companies_for_person = [
        co for co, names in all_names_by_company.items() if n in names
    ]
    if len(companies_for_person) > 1:
        return "cross_company"

    return "individual_anomaly"


# ─────────────────────────────────────────────────────────────────────────────
# Family cluster detection (same surname + same company + Promoter/Relative)
# ─────────────────────────────────────────────────────────────────────────────

def _detect_family_clusters(
    flagged_df: pd.DataFrame, disc_df: pd.DataFrame
) -> dict[str, str]:
    """Returns {insider_name: "family_cluster"} for family-linked pairs."""
    # Build surname -> [names] per company mapping from disclosures
    disc_df = disc_df.copy()
    disc_df["surname"] = disc_df["insider_name"].apply(
        lambda x: str(x).split()[-1].lower() if pd.notna(x) else ""
    )

    family_names: set[str] = set()
    grouped = disc_df.groupby(["company_name", "surname"])
    for (company, surname), grp in grouped:
        if surname == "":
            continue
        unique_people = grp["insider_name"].unique()
        if len(unique_people) >= 2:
            # check at least one is Promoter/Relative
            cats = set(grp["category"].unique())
            if cats & {"Promoters", "Immediate relative", "Promoter", "Immediate_Relative"}:
                family_names.update(unique_people)

    return {n: "family_cluster" for n in family_names}


# ─────────────────────────────────────────────────────────────────────────────
# Main categorisation
# ─────────────────────────────────────────────────────────────────────────────

def categorize(top_n: int = TOP_N) -> pd.DataFrame:
    scores_df = pd.read_csv(SCORES_CSV)
    disc_df   = pd.read_csv(DISCLOSURES_CSV)

    top_df = scores_df[scores_df["rank"] <= top_n].copy()

    # Build company -> list-of-insider-names mapping (from full disc)
    all_names_by_company: dict[str, list[str]] = defaultdict(list)
    for _, row in disc_df.iterrows():
        co = str(row.get("company_name", "")).strip()
        nm = str(row.get("insider_name", "")).strip()
        if co and nm:
            all_names_by_company[co].append(nm)

    # Family cluster override
    family_map = _detect_family_clusters(top_df, disc_df)

    categories = []
    for _, row in top_df.iterrows():
        nm = str(row["insider_name"]).strip()
        cat = str(row["category"]).strip()

        if nm in family_map:
            categories.append("family_cluster")
        else:
            categories.append(
                _classify_name_category(nm, cat, all_names_by_company)
            )

    top_df["alert_category"] = categories
    return top_df


# ─────────────────────────────────────────────────────────────────────────────
# Case studies
# ─────────────────────────────────────────────────────────────────────────────

def _build_case_study(
    insiders: list[str],
    disc_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    title: str,
    category: str,
) -> dict:
    """
    Return a dict describing an ego-subgraph + price narrative for a case study.
    """
    score_map = scores_df.set_index("insider_name")["anomaly_score"].to_dict()

    case_disc = disc_df[disc_df["insider_name"].isin(insiders)].copy()
    case_disc["trade_date"] = pd.to_datetime(
        case_disc["acq_from_date"].fillna(case_disc["disclosure_date"]),
        errors="coerce",
    )

    trades = []
    for _, row in case_disc.iterrows():
        trades.append({
            "insider":   row["insider_name"],
            "company":   row.get("company_name", ""),
            "symbol":    row.get("symbol", ""),
            "type":      row.get("transaction_type", ""),
            "quantity":  row.get("quantity"),
            "value":     row.get("value"),
            "date":      str(row["trade_date"].date()) if pd.notna(row["trade_date"]) else None,
        })

    # Get affected symbols and relevant price window
    symbols = list(case_disc["symbol"].dropna().unique())
    price_windows = {}
    if len(symbols) > 0 and len(trades) > 0:
        trade_dates = sorted([t["date"] for t in trades if t["date"]])
        if trade_dates:
            first_date = pd.Timestamp(trade_dates[0]) - pd.Timedelta(days=14)
            last_date  = pd.Timestamp(trade_dates[-1]) + pd.Timedelta(days=30)
            for sym in symbols[:3]:     # cap at 3 symbols
                price_sub = prices_df[
                    (prices_df["symbol"] == sym) &
                    (prices_df["date"] >= first_date) &
                    (prices_df["date"] <= last_date)
                ][["date", "close"]].copy()
                price_sub = price_sub.rename(columns={"date": "Date", "close": "Close"})
                price_sub["Date"] = price_sub["Date"].dt.strftime("%Y-%m-%d")
                price_windows[sym] = price_sub.to_dict("records")

    # Ego-subgraph nodes / edges
    nodes = []
    edges = []
    companies = list(case_disc["company_name"].dropna().unique())
    for nm in insiders:
        nodes.append({"id": nm, "type": "insider",
                      "score": round(score_map.get(nm, 0.0), 4)})
    for co in companies:
        nodes.append({"id": co, "type": "company"})
    for nm in insiders:
        for co in case_disc[case_disc["insider_name"] == nm]["company_name"].dropna().unique():
            edges.append({"src": nm, "dst": co, "rel": "affiliated_with"})
    # same-week co-trading edges among insiders
    case_disc_w = case_disc.dropna(subset=["trade_date"]).copy()
    case_disc_w["week"] = case_disc_w["trade_date"].dt.isocalendar().week.astype(int)
    for (sym, week), grp in case_disc_w.groupby(["symbol", "week"]):
        peers = list(grp["insider_name"].unique())
        for i in range(len(peers)):
            for j in range(i + 1, len(peers)):
                edges.append({"src": peers[i], "dst": peers[j], "rel": "co_trade"})

    narrative_lines = [
        f"Category: {category}",
        f"Insiders: {', '.join(insiders)}",
        f"Companies: {', '.join(companies[:5])}",
        f"Total trade records: {len(trades)}",
        f"Symbols involved: {', '.join(symbols[:5])}",
        f"Anomaly scores: " +
        ", ".join(f"{n}={score_map.get(n, 0):.3f}" for n in insiders[:5]),
    ]

    return {
        "title":     title,
        "category":  category,
        "insiders":  insiders,
        "companies": companies,
        "trades":    trades[:50],    # cap for JSON size
        "prices":    price_windows,
        "subgraph":  {"nodes": nodes, "edges": edges},
        "narrative": "\n".join(narrative_lines),
    }


def build_case_studies(cat_df: pd.DataFrame) -> list[dict]:
    """Pick top 3 interesting cases (prefer family_cluster > cross_company > promoter)."""
    disc_df   = pd.read_csv(DISCLOSURES_CSV)
    scores_df = pd.read_csv(SCORES_CSV)
    prices_df = pd.read_csv(PRICES_CSV, parse_dates=["date"])

    case_studies = []

    for target_cat, title_prefix in [
        ("family_cluster",    "Family Network Trading Cluster"),
        ("cross_company",     "Cross-Company Insider Network"),
        ("promoter_group",    "Promoter Group Anomaly"),
    ]:
        subset = cat_df[cat_df["alert_category"] == target_cat].head(5)
        if subset.empty:
            continue

        # pick the highest-scoring cluster
        insiders = subset.sort_values("anomaly_score", ascending=False)["insider_name"].tolist()

        # For family/cross-company, try to find co-connected people in disclosures
        if target_cat in ("family_cluster", "cross_company") and len(insiders) >= 1:
            # find all people sharing same company as the top insider
            top_ins   = insiders[0]
            companies = disc_df[disc_df["insider_name"] == top_ins]["company_name"].dropna().unique()
            if len(companies) > 0:
                co = companies[0]
                co_insiders = disc_df[
                    disc_df["company_name"] == co
                ]["insider_name"].dropna().unique().tolist()
                # keep only those in our top-N
                top_names = set(cat_df["insider_name"])
                cluster = [n for n in co_insiders if n in top_names][:6]
                if cluster:
                    insiders = cluster

        cs = _build_case_study(
            insiders[:6], disc_df, scores_df, prices_df,
            title=f"{title_prefix} — {insiders[0]}",
            category=target_cat,
        )
        case_studies.append(cs)
        if len(case_studies) == 3:
            break

    return case_studies


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def _make_figures(cat_df: pd.DataFrame, case_studies: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # ── Figure 1: category distribution pie ──────────────────────────────────
    counts = cat_df["alert_category"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=plt.cm.Set2.colors[:len(counts)],
    )
    ax.set_title(f"Category Distribution — Top-{TOP_N} GNN-Flagged Insiders")
    fig.tight_layout()
    path = PAPER_FIGS / "flagged_categories.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure → {path}")

    # ── Figure 2: score distribution by category (violin) ────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    cats    = sorted(cat_df["alert_category"].unique())
    data    = [cat_df.loc[cat_df["alert_category"] == c, "anomaly_score"].values for c in cats]
    vp      = ax.violinplot(data, showmedians=True)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("Anomaly Score")
    ax.set_title("GNN Anomaly Score by Category")
    fig.tight_layout()
    path = PAPER_FIGS / "score_by_category.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure → {path}")

    # ── Figures 3-5: case study price charts ─────────────────────────────────
    for i, cs in enumerate(case_studies, 1):
        if not cs["prices"]:
            continue
        fig, ax = plt.subplots(figsize=(9, 4))
        for sym, price_records in list(cs["prices"].items())[:3]:
            pr = pd.DataFrame(price_records)
            if pr.empty:
                continue
            pr["Date"] = pd.to_datetime(pr["Date"])
            pr = pr.sort_values("Date")
            ax.plot(pr["Date"], pr["Close"], label=sym, linewidth=1.5)

        # mark trade dates
        for trade in cs["trades"][:20]:
            if trade.get("date"):
                ax.axvline(pd.Timestamp(trade["date"]),
                           color="red", alpha=0.2, linewidth=0.8)

        ax.set_title(f"Case Study {i}: {cs['title'][:60]}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Close Price (₹)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = PAPER_FIGS / f"case_study_{i}.pdf"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

def _write_report(cat_df: pd.DataFrame, case_studies: list[dict], path: Path) -> None:
    counts = cat_df["alert_category"].value_counts()
    lines  = [
        "=" * 72,
        f"CATEGORIZED RESULTS REPORT — Top-{TOP_N} GNN-Flagged Insiders",
        "=" * 72,
        "",
        "── CATEGORY BREAKDOWN ───────────────────────────────────────────────",
        "",
    ]

    for cat, cnt in counts.items():
        pct = cnt / len(cat_df) * 100
        mean_score = cat_df[cat_df["alert_category"] == cat]["anomaly_score"].mean()
        lines.append(f"  {cat:<22}  {cnt:3d} ({pct:5.1f}%)   mean_score={mean_score:.4f}")

    lines += [
        "",
        "── TOP-20 HIGHEST-RISK INSIDERS ─────────────────────────────────────",
        "",
    ]
    for _, row in cat_df.sort_values("anomaly_score", ascending=False).head(20).iterrows():
        lines.append(
            f"  rank={int(row['rank']):4d}  score={row['anomaly_score']:.4f}  "
            f"cat={row['alert_category']:<22}  {row['insider_name']}"
        )

    lines += ["", "── CASE STUDIES ─────────────────────────────────────────────────────", ""]
    for i, cs in enumerate(case_studies, 1):
        lines += [
            f"  Case Study {i}: {cs['title']}",
            f"    Category  : {cs['category']}",
            f"    Insiders  : {', '.join(cs['insiders'][:5])}",
            f"    Companies : {', '.join(cs['companies'][:3])}",
            f"    Trades    : {len(cs['trades'])}",
            f"    Narrative : {cs['narrative']}",
            "",
        ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report → {path}")


# ─────────────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CASE_STUDIES_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)

    print(f"Categorizing top-{TOP_N} flagged insiders...")
    cat_df = categorize(TOP_N)

    cat_df.to_csv(RESULTS_DIR / "categorized_flagged.csv", index=False)
    print(f"CSV    → {RESULTS_DIR / 'categorized_flagged.csv'}")

    print("Building case studies...")
    case_studies = build_case_studies(cat_df)

    for i, cs in enumerate(case_studies, 1):
        cs_path = CASE_STUDIES_DIR / f"case_study_{i}.json"
        cs_path.write_text(json.dumps(cs, indent=2, default=str), encoding="utf-8")
        print(f"Case study {i} → {cs_path}")

    _write_report(cat_df, case_studies, RESULTS_DIR / "category_report.txt")

    try:
        _make_figures(cat_df, case_studies)
    except Exception as e:
        print(f"Warning: figure generation failed: {e}")

    print("\n── Category Summary ────────────────────────────────────────────────")
    print(cat_df["alert_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
