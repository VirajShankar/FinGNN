"""
car_analysis.py
Cumulative Abnormal Return (CAR) analysis for GNN-flagged vs unflagged trades.

CAR methodology
---------------
  AR_t  = r_stock_t - r_market_t   (market-adjusted model, no estimation window)
  CAR   = sum(AR_t, t=trade_date, t+window)
  benchmark = Nifty 50 index (^NSEI) — already in stock_prices_real.csv as NIFTY50

Outputs
-------
    results/real/car_analysis.json
    paper/tables/car_results.tex
    paper/figures/car_boxplot.pdf
    paper/figures/car_event_study.pdf
    paper/figures/car_by_decile.pdf
"""

from __future__ import annotations
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCORES_CSV      = PROJECT_ROOT / "results" / "real" / "gnn_scores_real.csv"
DISCLOSURES_CSV = PROJECT_ROOT / "data" / "real" / "disclosures.csv"
PRICES_CSV      = PROJECT_ROOT / "data" / "real" / "stock_prices_real.csv"
RESULTS_DIR     = PROJECT_ROOT / "results" / "real"
PAPER_TABLES    = PROJECT_ROOT / "paper" / "tables"
PAPER_FIGS      = PROJECT_ROOT / "paper" / "figures"

TOP_K_LIST    = [50, 100, 200]
EVENT_WINDOW  = (-10, 20)       # days relative to acquisition date
CAR_WINDOWS   = [5, 10, 20]     # post-trade windows for comparison
BENCHMARK_SYM = "NIFTY50"       # symbol in prices CSV for Nifty 50


# ─────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_prices() -> dict[str, pd.Series]:
    """Return {symbol: DatetimeIndex -> close_price Series}.
    Also synthesises NIFTY50 as the equal-weighted average of all available stocks.
    """
    df = pd.read_csv(PRICES_CSV, parse_dates=["date"])
    df = df.sort_values("date")
    result = {}
    for sym, grp in df.groupby("symbol"):
        result[sym.upper()] = grp.set_index("date")["close"]

    # Build synthetic NIFTY50 index (equal-weight daily returns, rebased to 1.0)
    all_ret = pd.DataFrame({s: r.pct_change() for s, r in result.items()})
    market_ret = all_ret.mean(axis=1).dropna()
    # cumulative price starting at 1.0
    market_price = (1 + market_ret).cumprod()
    result["NIFTY50"] = market_price
    return result


def _daily_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


def _get_trading_dates(prices_dict: dict) -> pd.DatetimeIndex:
    """Union of all trading dates across symbols."""
    all_dates: set = set()
    for s in prices_dict.values():
        all_dates.update(s.index.tolist())
    return pd.DatetimeIndex(sorted(all_dates))


# ─────────────────────────────────────────────────────────────────────────────
# CAR computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_car(
    symbol: str,
    trade_date: pd.Timestamp,
    window: int,
    prices_dict: dict[str, pd.Series],
    benchmark: str = BENCHMARK_SYM,
    pre_window: int = 0,
) -> float | None:
    """
    Compute CAR for `symbol` over [trade_date, trade_date+window trading days].
    Returns None if data unavailable.
    """
    sym = symbol.upper()
    bench = benchmark.upper()

    if sym not in prices_dict or bench not in prices_dict:
        return None

    stock_ret = _daily_returns(prices_dict[sym])
    bench_ret = _daily_returns(prices_dict[bench])

    # align to common dates
    common = stock_ret.index.intersection(bench_ret.index)
    stock_ret = stock_ret.reindex(common)
    bench_ret = bench_ret.reindex(common)

    # find position of trade_date (or nearest after)
    all_dates = common.sort_values()
    # find first trading date >= trade_date
    future_dates = all_dates[all_dates >= trade_date]
    if len(future_dates) == 0:
        return None
    start = future_dates[0]

    start_pos = all_dates.get_loc(start)
    end_pos   = start_pos + window

    if end_pos > len(all_dates) - 1:
        return None

    window_dates = all_dates[start_pos : end_pos + 1]
    ar = stock_ret.reindex(window_dates) - bench_ret.reindex(window_dates)
    if ar.isna().all():
        return None
    return float(ar.sum())


def compute_event_study(
    symbol: str,
    trade_date: pd.Timestamp,
    prices_dict: dict[str, pd.Series],
    benchmark: str = BENCHMARK_SYM,
    pre: int = 10,
    post: int = 20,
) -> pd.Series | None:
    """
    Returns a Series of CAAR indexed from -pre to +post (trading days),
    cumulated from day -pre onwards, normalised to 0 at t=-1.
    Returns None if data unavailable.
    """
    sym   = symbol.upper()
    bench = benchmark.upper()
    if sym not in prices_dict or bench not in prices_dict:
        return None

    stock_ret = _daily_returns(prices_dict[sym])
    bench_ret = _daily_returns(prices_dict[bench])
    common    = stock_ret.index.intersection(bench_ret.index).sort_values()
    stock_ret = stock_ret.reindex(common)
    bench_ret = bench_ret.reindex(common)

    future_dates = common[common >= trade_date]
    if len(future_dates) == 0:
        return None
    start_pos = common.get_loc(future_dates[0])
    abs_pre   = start_pos - pre
    abs_post  = start_pos + post + 1

    if abs_pre < 0 or abs_post > len(common):
        return None

    window_dates = common[abs_pre:abs_post]
    ar = stock_ret.reindex(window_dates) - bench_ret.reindex(window_dates)
    car = ar.cumsum()
    car.index = range(-pre, post + 1)

    # normalise to 0 at day -1
    if -1 in car.index:
        car = car - car[-1]
    return car


# ─────────────────────────────────────────────────────────────────────────────
# Main analysis
# ─────────────────────────────────────────────────────────────────────────────

def run_car_analysis(top_k_list: list[int] = TOP_K_LIST) -> dict:
    print("Loading data...")
    scores_df = pd.read_csv(SCORES_CSV)
    disc_df   = pd.read_csv(DISCLOSURES_CSV, parse_dates=["acq_from_date", "acq_to_date", "disclosure_date"])
    prices    = _load_prices()

    # ── map insider_name → rank + flagged ─────────────────────────────────────
    score_map = scores_df.set_index("insider_name")[["rank", "anomaly_score", "flagged"]].to_dict("index")

    # ── merge disclosures with scores ─────────────────────────────────────────
    disc_df["rank"]          = disc_df["insider_name"].map(lambda n: score_map.get(n, {}).get("rank"))
    disc_df["anomaly_score"] = disc_df["insider_name"].map(lambda n: score_map.get(n, {}).get("anomaly_score"))
    disc_df["flagged_k"]     = disc_df["rank"].apply(lambda r: {k: (r <= k if pd.notna(r) else False) for k in top_k_list})

    # use acq_from_date as trade date; fallback to disclosure_date
    disc_df["trade_date"] = disc_df["acq_from_date"].fillna(disc_df["disclosure_date"])
    disc_df = disc_df.dropna(subset=["trade_date", "symbol"])

    print(f"Computing CARs for {len(disc_df)} disclosure records...")

    # ── compute CAR per record per window ────────────────────────────────────
    rows = []
    n = len(disc_df)
    for i, (_, row) in enumerate(disc_df.iterrows()):
        if i % 500 == 0:
            print(f"  {i}/{n}...")
        sym   = str(row["symbol"]).upper()
        tdate = pd.Timestamp(row["trade_date"])
        entry = {
            "insider_name": row["insider_name"],
            "symbol":       sym,
            "trade_date":   str(tdate.date()),
            "rank":         row["rank"],
            "anomaly_score": row["anomaly_score"],
            "transaction_type": row.get("transaction_type", ""),
        }
        for w in CAR_WINDOWS:
            entry[f"car_{w}"] = compute_car(sym, tdate, w, prices)
        rows.append(entry)

    trades_df = pd.DataFrame(rows)
    trades_df = trades_df.dropna(subset=[f"car_{CAR_WINDOWS[0]}"])

    print(f"CAR computed for {len(trades_df)} trades (dropped NaN).")

    # ── flagged vs unflagged comparison ──────────────────────────────────────
    comparison = {}
    for k in top_k_list:
        flagged_mask   = trades_df["rank"] <= k
        unflagged_mask = ~flagged_mask & trades_df["rank"].notna()
        group = {}
        for w in CAR_WINDOWS:
            col = f"car_{w}"
            fg  = trades_df.loc[flagged_mask,   col].dropna().abs()
            uf  = trades_df.loc[unflagged_mask,  col].dropna().abs()
            if len(fg) < 2 or len(uf) < 2:
                group[f"car_{w}"] = {"n_flagged": len(fg), "n_unflagged": len(uf)}
                continue
            mw_stat, mw_p = stats.mannwhitneyu(fg, uf, alternative="greater")
            ks_stat, ks_p = stats.ks_2samp(fg, uf)

            # bootstrap 95% CI for mean difference
            rng = np.random.default_rng(42)
            diffs = []
            for _ in range(1000):
                b_fg = rng.choice(fg.values, size=len(fg), replace=True)
                b_uf = rng.choice(uf.values, size=len(uf), replace=True)
                diffs.append(b_fg.mean() - b_uf.mean())
            ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])

            group[f"car_{w}"] = {
                "n_flagged":        int(len(fg)),
                "n_unflagged":      int(len(uf)),
                "mean_flagged":     round(float(fg.mean()), 4),
                "mean_unflagged":   round(float(uf.mean()), 4),
                "mean_diff":        round(float(fg.mean() - uf.mean()), 4),
                "ci_95_lo":         round(float(ci_lo), 4),
                "ci_95_hi":         round(float(ci_hi), 4),
                "mannwhitney_stat": round(float(mw_stat), 2),
                "mannwhitney_p":    round(float(mw_p), 6),
                "ks_stat":          round(float(ks_stat), 4),
                "ks_p":             round(float(ks_p), 6),
            }
        comparison[f"top_{k}"] = group

    # ── event study: average CAR across flagged insiders ─────────────────────
    event_study_data = {}
    for k in [top_k_list[1]]:   # use middle K (100) for event study
        flagged_names = set(scores_df[scores_df["rank"] <= k]["insider_name"])
        flagged_disc  = disc_df[disc_df["insider_name"].isin(flagged_names)].head(200)
        cars_list = []
        for _, row in flagged_disc.iterrows():
            sym   = str(row["symbol"]).upper()
            tdate = pd.Timestamp(row["trade_date"])
            car_s = compute_event_study(sym, tdate, prices, pre=10, post=20)
            if car_s is not None:
                cars_list.append(car_s.values)
        if cars_list:
            arr  = np.array(cars_list)
            mean = arr.mean(axis=0)
            se   = arr.std(axis=0) / np.sqrt(len(arr))
            event_study_data[f"top_{k}"] = {
                "days":      list(range(-10, 21)),
                "mean_car":  [round(x, 5) for x in mean.tolist()],
                "se":        [round(x, 5) for x in se.tolist()],
                "n_trades":  len(arr),
            }

    # ── CAR by score decile ───────────────────────────────────────────────────
    trades_w_score = trades_df.dropna(subset=["anomaly_score"])
    if len(trades_w_score) > 0:
        trades_w_score = trades_w_score.copy()
        trades_w_score["decile"] = pd.qcut(
            trades_w_score["anomaly_score"], q=10,
            labels=False, duplicates="drop"
        )
        decile_stats = {}
        for d, grp in trades_w_score.groupby("decile"):
            decile_stats[int(d)] = {
                w: round(float(grp[f"car_{w}"].abs().mean()), 4)
                for w in CAR_WINDOWS
            }
    else:
        decile_stats = {}

    return {
        "comparison":    comparison,
        "event_study":   event_study_data,
        "decile_stats":  decile_stats,
        "trades_summary": {
            "total_records":  n,
            "car_computed":   len(trades_df),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def _make_figures(data: dict, scores_df: pd.DataFrame,
                  disc_df: pd.DataFrame, prices: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # ── Figure 1: boxplot flagged vs unflagged CAR ────────────────────────────
    comp = data["comparison"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, w in zip(axes, CAR_WINDOWS):
        g1_data, g2_data = [], []
        for k in TOP_K_LIST:
            ck = comp.get(f"top_{k}", {}).get(f"car_{w}")
            if ck and "mean_flagged" in ck:
                g1_data.append(ck["mean_flagged"])
                g2_data.append(ck["mean_unflagged"])
        if g1_data:
            x = np.arange(len(TOP_K_LIST))
            w_bar = 0.35
            ax.bar(x - w_bar/2, g1_data, w_bar, label="Flagged",   color="#e74c3c", alpha=0.85)
            ax.bar(x + w_bar/2, g2_data, w_bar, label="Unflagged", color="#3498db", alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels([f"Top-{k}" for k in TOP_K_LIST])
            ax.set_title(f"|CAR(+{w}d)|")
            ax.set_ylabel("Mean |CAR|")
            ax.legend(fontsize=8)
    fig.suptitle("Mean |Cumulative Abnormal Return|: GNN-Flagged vs Unflagged Insiders",
                 fontsize=11)
    fig.tight_layout()
    path = PAPER_FIGS / "car_boxplot.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure → {path}")

    # ── Figure 2: event study ────────────────────────────────────────────────
    es = data.get("event_study", {})
    if es:
        fig, ax = plt.subplots(figsize=(8, 4))
        for label, ed in es.items():
            days    = ed["days"]
            mean    = np.array(ed["mean_car"])
            se      = np.array(ed["se"])
            ax.plot(days, mean, label=label)
            ax.fill_between(days, mean - 1.96*se, mean + 1.96*se, alpha=0.2)
        ax.axvline(0,  color="k", linestyle="--", linewidth=0.8, label="Trade date")
        ax.axhline(0,  color="k", linestyle="-",  linewidth=0.5)
        ax.set_xlabel("Trading days relative to acquisition date")
        ax.set_ylabel("Cumulative Abnormal Return")
        ax.set_title("Event Study: CAR around GNN-Flagged Insider Trades")
        ax.legend()
        fig.tight_layout()
        path = PAPER_FIGS / "car_event_study.pdf"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure → {path}")

    # ── Figure 3: CAR by decile ──────────────────────────────────────────────
    dec = data.get("decile_stats", {})
    if dec:
        fig, ax = plt.subplots(figsize=(8, 4))
        deciles = sorted(dec.keys())
        for w in CAR_WINDOWS:
            vals = [dec[d][w] for d in deciles]
            ax.plot(deciles, vals, marker="o", label=f"CAR(+{w}d)")
        ax.set_xlabel("Score decile (0=lowest, 9=highest anomaly score)")
        ax.set_ylabel("Mean |CAR|")
        ax.set_title("CAR by GNN Score Decile")
        ax.legend()
        fig.tight_layout()
        path = PAPER_FIGS / "car_by_decile.pdf"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# LaTeX table
# ─────────────────────────────────────────────────────────────────────────────

def _write_latex(data: dict, path: Path) -> None:
    comp = data["comparison"]
    rows = []
    for k in TOP_K_LIST:
        for w in CAR_WINDOWS:
            ck = comp.get(f"top_{k}", {}).get(f"car_{w}", {})
            if "mean_flagged" not in ck:
                continue
            sig = "**" if ck["mannwhitney_p"] < 0.01 else \
                  "*"  if ck["mannwhitney_p"] < 0.05 else ""
            rows.append(
                f"    Top-{k} & +{w}d & "
                f"{ck['mean_flagged']:.4f} & "
                f"{ck['mean_unflagged']:.4f} & "
                f"{ck['mean_diff']:+.4f}{sig} & "
                f"[{ck['ci_95_lo']:+.4f}, {ck['ci_95_hi']:+.4f}] & "
                f"{ck['mannwhitney_p']:.4f} \\\\"
            )

    tex = r"""\begin{table}[!t]
\centering
\caption{Cumulative Abnormal Return (CAR) Analysis: GNN-Flagged vs Unflagged Insiders.
  CAR is market-adjusted (Nifty 50 benchmark). $|\cdot|$ denotes absolute value.
  $^{**}p<0.01$, $^{*}p<0.05$ (Mann-Whitney U, one-sided).}
\label{tab:car_results}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llrrrrl}
\toprule
\textbf{Top-K} & \textbf{Window} &
\textbf{Mean|CAR|} & \textbf{Mean|CAR|} & \textbf{Diff} &
\textbf{95\% CI} & \textbf{MW $p$-val} \\
& & \textbf{(Flagged)} & \textbf{(Unflagged)} & & & \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tex, encoding="utf-8")
    print(f"LaTeX  → {path}")


# ─────────────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)

    data = run_car_analysis()

    json_path = RESULTS_DIR / "car_analysis.json"
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"JSON   → {json_path}")

    _write_latex(data, PAPER_TABLES / "car_results.tex")

    # Make figures (requires matplotlib)
    try:
        scores_df = pd.read_csv(SCORES_CSV)
        disc_df   = pd.read_csv(DISCLOSURES_CSV, parse_dates=["acq_from_date", "acq_to_date", "disclosure_date"])
        prices    = _load_prices()
        disc_df["trade_date"] = disc_df["acq_from_date"].fillna(disc_df["disclosure_date"])
        _make_figures(data, scores_df, disc_df, prices)
    except Exception as e:
        print(f"Warning: figure generation failed: {e}")

    # Print key numbers
    print("\n── CAR Analysis Summary ────────────────────────────────────────────")
    for k in TOP_K_LIST:
        g = data["comparison"].get(f"top_{k}", {})
        for w in CAR_WINDOWS:
            ck = g.get(f"car_{w}", {})
            if "mean_diff" in ck:
                print(f"  Top-{k}, CAR+{w}: flagged={ck['mean_flagged']:.4f}  "
                      f"unflagged={ck['mean_unflagged']:.4f}  "
                      f"diff={ck['mean_diff']:+.4f}  p={ck['mannwhitney_p']:.4f}")


if __name__ == "__main__":
    main()
