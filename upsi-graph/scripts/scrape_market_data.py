"""
scrape_market_data.py — Download 2 years of NSE market data via yfinance.

Downloads daily OHLCV data for Nifty 500 stocks from NSE (suffix .NS).
Falls back to BSE (.BO) for any ticker that fails on NSE.

Output (written to data/real/):
    stock_prices_real.csv   — daily OHLCV for all downloaded tickers
    tickers_meta.csv        — ticker, company_name, sector, industry
    download_log.json       — per-ticker status (success / failed / fallback)

Usage:
    python -m scripts.scrape_market_data
    python -m scripts.scrape_market_data --tickers RELIANCE INFY TCS
    python -m scripts.scrape_market_data --index nifty50
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "real"

# ── Date range: 2 years back from today ──────────────────────────────────────
END_DATE   = datetime.today().date()
START_DATE = END_DATE - timedelta(days=2 * 365 + 10)   # +10 for weekends buffer

# ── Nifty 50 symbols (base, without exchange suffix) ─────────────────────────
NIFTY_50 = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "ITC", "SBIN", "BHARTIARTL", "KOTAKBANK",
    "LT", "AXISBANK", "ASIANPAINT", "MARUTI", "BAJFINANCE",
    "HCLTECH", "WIPRO", "ULTRACEMCO", "TITAN", "ONGC",
    "NTPC", "POWERGRID", "TATAMOTORS", "TATASTEEL", "SUNPHARMA",
    "NESTLEIND", "M&M", "JSWSTEEL", "BAJAJFINSV", "ADANIENT",
    "ADANIPORTS", "GRASIM", "TECHM", "INDUSINDBK", "CIPLA",
    "COALINDIA", "EICHERMOT", "DIVISLAB", "DRREDDY", "BPCL",
    "HINDALCO", "APOLLOHOSP", "BRITANNIA", "HEROMOTOCO", "SBILIFE",
    "HDFCLIFE", "BAJAJ-AUTO", "UPL", "TATACONSUM", "LTIM",
]

# ── Nifty 500 additional symbols (top mid/small caps by market cap) ───────────
NIFTY_500_EXTRA = [
    # IT & Tech
    "MPHASIS", "PERSISTENT", "COFORGE", "LTTS", "KPITTECH",
    "TATAELXSI", "TANLA", "ZENSAR", "NIITTECH", "HEXAWARE",
    # Banking & Finance
    "FEDERALBNK", "BANDHANBNK", "IDFCFIRSTB", "PNB", "CANBK",
    "UNIONBANK", "BANKBARODA", "IDBI", "CHOLAFIN", "MUTHOOTFIN",
    "MANAPPURAM", "LICHSGFIN", "RECLTD", "PFC", "IRFC",
    # Pharma
    "AUROPHARMA", "LUPIN", "BIOCON", "ALKEM", "TORNTPHARM",
    "IPCALAB", "ABBOTINDIA", "PFIZER", "GLAXO", "NATCOPHARMA",
    # Auto & Components
    "MOTHERSON", "BOSCHLTD", "TVSMOTOR", "ASHOKLEY", "ESCORTS",
    "BALKRISIND", "APOLLOTYRE", "EXIDEIND", "AMARARAJA",
    # FMCG & Retail
    "DABUR", "MARICO", "COLPAL", "PIDILITIND", "EMAMILTD",
    "VBLLTD", "RADICO", "MCDOWELL-N", "TRENT", "DMART",
    # Energy & Utilities
    "ADANIGREEN", "ADANITRANS", "TATAPOWER", "TORNTPOWER",
    "CESC", "NHPC", "SJVN", "IREDA",
    # Metals & Mining
    "HINDZINC", "NMDC", "SAIL", "NATIONALUM", "MOIL",
    "RATNAMANI", "WELSPUNIND", "JINDALSTEL",
    # Infrastructure & Real Estate
    "DLF", "GODREJPROP", "OBEROIRLTY", "PRESTIGE", "BRIGADE",
    "IRCON", "RVNL", "IRCTC",
    # Chemicals & Specialty
    "SRF", "AAVAS", "DEEPAKNITRT", "PIIND", "ATUL",
    "NAVINFLUOR", "FINEORG", "GALAXYSURF",
    # Others
    "PAGEIND", "MFSL", "GODREJCP", "HAVELLS", "VGUARD",
    "POLYCAB", "KEI", "APLAPOLLO", "ASTRAL", "SUPREMEIND",
    "CONCOR", "BLUEDART", "GLAND", "LAURUSLABS", "GRANULES",
]

# ── Index mapping ─────────────────────────────────────────────────────────────
INDEX_SYMBOLS = {
    "nifty50":  NIFTY_50,
    "nifty500": NIFTY_50 + NIFTY_500_EXTRA,
}


def _nse(sym: str) -> str:
    return f"{sym}.NS"


def _bse(sym: str) -> str:
    return f"{sym}.BO"


def download_ticker(
    symbol: str,
    start: str,
    end: str,
    max_retries: int = 3,
) -> tuple[pd.DataFrame | None, str]:
    """
    Try NSE first, fall back to BSE.
    Returns (dataframe_or_None, status_string).
    """
    for exchange, ticker_fn in [("NSE", _nse), ("BSE", _bse)]:
        ticker_str = ticker_fn(symbol)
        for attempt in range(1, max_retries + 1):
            try:
                tkr = yf.Ticker(ticker_str)
                df = tkr.history(start=start, end=end, auto_adjust=True)
                if df.empty:
                    break   # no data on this exchange, try next
                df = df.reset_index()
                df.columns = [c.lower().replace(" ", "_") for c in df.columns]
                df.rename(columns={"stock_splits": "splits", "capital_gains": "capgains"}, errors="ignore", inplace=True)
                # Keep only core OHLCV columns
                keep = ["date", "open", "high", "low", "close", "volume"]
                df = df[[c for c in keep if c in df.columns]].copy()
                df["symbol"]   = symbol
                df["exchange"] = exchange
                df["ticker"]   = ticker_str
                return df, f"ok:{exchange}"
            except Exception as exc:
                if attempt < max_retries:
                    time.sleep(1.5 * attempt)
                else:
                    break   # give up on this exchange
    return None, "failed"


def fetch_ticker_meta(symbol: str) -> dict:
    """Fetch sector / industry / long name from yfinance info."""
    for ticker_fn in [_nse, _bse]:
        try:
            info = yf.Ticker(ticker_fn(symbol)).info
            if info and info.get("longName"):
                return {
                    "symbol":        symbol,
                    "long_name":     info.get("longName", ""),
                    "sector":        info.get("sector", ""),
                    "industry":      info.get("industry", ""),
                    "market_cap":    info.get("marketCap", None),
                    "exchange":      info.get("exchange", ""),
                }
        except Exception:
            pass
    return {"symbol": symbol, "long_name": "", "sector": "", "industry": "", "market_cap": None, "exchange": ""}


def main(symbols: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    start_str = START_DATE.isoformat()
    end_str   = END_DATE.isoformat()

    print(f"Downloading {len(symbols)} tickers  |  {start_str} → {end_str}")
    print(f"Output: {OUT_DIR}\n")

    all_frames: list[pd.DataFrame] = []
    meta_rows:  list[dict]         = []
    log:        dict[str, str]     = {}

    for i, sym in enumerate(symbols, 1):
        print(f"  [{i:>3}/{len(symbols)}] {sym:<20}", end="", flush=True)
        df, status = download_ticker(sym, start_str, end_str)
        log[sym] = status
        if df is not None:
            all_frames.append(df)
            print(f"  {status}  ({len(df)} rows)")
        else:
            print(f"  {status}")

        # Brief pause to avoid rate-limiting (every 10 tickers)
        if i % 10 == 0:
            time.sleep(2)

    # ── Write price data ──────────────────────────────────────────────────────
    if all_frames:
        prices_df = pd.concat(all_frames, ignore_index=True)
        # Normalise date to date-only (remove timezone)
        prices_df["date"] = pd.to_datetime(prices_df["date"]).dt.date
        prices_df.sort_values(["symbol", "date"], inplace=True)
        prices_df.reset_index(drop=True, inplace=True)
        out_path = OUT_DIR / "stock_prices_real.csv"
        prices_df.to_csv(out_path, index=False)
        print(f"\nPrice data  → {out_path}  ({len(prices_df):,} rows, {prices_df['symbol'].nunique()} tickers)")

    # ── Fetch and write metadata ───────────────────────────────────────────────
    print("\nFetching ticker metadata (sector / industry)...")
    successful_symbols = [s for s, v in log.items() if v.startswith("ok")]
    for i, sym in enumerate(successful_symbols, 1):
        print(f"  [{i:>3}/{len(successful_symbols)}] {sym}", end="\r", flush=True)
        meta_rows.append(fetch_ticker_meta(sym))
        if i % 20 == 0:
            time.sleep(2)

    if meta_rows:
        meta_df = pd.DataFrame(meta_rows)
        meta_path = OUT_DIR / "tickers_meta.csv"
        meta_df.to_csv(meta_path, index=False)
        print(f"\nMeta data   → {meta_path}  ({len(meta_df)} tickers)")

    # ── Write download log ────────────────────────────────────────────────────
    log_path = OUT_DIR / "download_log.json"
    success  = sum(1 for v in log.values() if v.startswith("ok"))
    failed   = sum(1 for v in log.values() if v == "failed")
    with open(log_path, "w") as f:
        json.dump({"summary": {"success": success, "failed": failed, "total": len(symbols)},
                   "per_ticker": log}, f, indent=2)
    print(f"Download log→ {log_path}")
    print(f"\nDone. Success={success}  Failed={failed}  Total={len(symbols)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape NSE/BSE market data via yfinance")
    parser.add_argument(
        "--index",
        choices=["nifty50", "nifty500"],
        default="nifty50",
        help="Pre-defined index to download (default: nifty50)",
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        metavar="SYMBOL",
        help="Override: specific NSE base symbols to download (e.g. RELIANCE INFY TCS)",
    )
    args = parser.parse_args()

    if args.tickers:
        syms = [s.upper() for s in args.tickers]
    else:
        syms = INDEX_SYMBOLS[args.index]

    main(syms)
