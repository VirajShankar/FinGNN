"""
scrape_nse_insider.py — Scrape NSE insider trading disclosures via the
NSE REST API  (SEBI Prohibition of Insider Trading Regulations, 2015).

Why NSE instead of BSE?
  BSE's Insider_Trading.aspx page serves only the legacy 1992-regulation
  data and returns empty results for recent dates via its ASPX postback.
  NSE exposes a clean JSON REST endpoint:
      https://www.nseindia.com/api/corporates-pit?index=equities&from_date=...&to_date=...
  which returns rich structured data for all 2015-regulation disclosures
  (Form C / Form D / Annex-1) in real time.

Session strategy:
  NSE uses Akamai Bot Manager; direct requests without cookies return 403.
  We open the NSE page ONCE in a stealth Playwright browser to get the
  session cookies, then drive all subsequent API calls via
  `page.evaluate(fetch(..., {credentials:'include'}))` inside the same
  browser context — no need to re-open the browser for every chunk.

Chunking:
  The API accepts any date range; we use 30-day chunks so each response
  stays under ~2 MB, then concatenate.  A 2-year pull makes ~24 requests.

Usage:
    # Full 2-year pull (default)
    python -m scripts.scrape_nse_insider

    # Custom range  (dd/mm/yyyy)
    python -m scripts.scrape_nse_insider --from 01/01/2024 --to 31/03/2024

    # Quick test (first 2 months)
    python -m scripts.scrape_nse_insider --max-chunks 2

Output:
    data/real/disclosures.csv

Column schema (mirrors synthetic trades.csv):
    symbol, company_name, insider_name, category, security_type,
    transaction_type, quantity, value, pre_holding_qty, pre_holding_pct,
    post_holding_qty, post_holding_pct, acq_from_date, acq_to_date,
    disclosure_date, regulation, pid, xbrl_url
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright
from playwright_stealth import Stealth

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR      = PROJECT_ROOT / "data" / "real"
OUT_FILE     = OUT_DIR / "disclosures.csv"

# ── Constants ──────────────────────────────────────────────────────────────────
NSE_PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-insider-trading"
NSE_API  = "https://www.nseindia.com/api/corporates-pit"
CHUNK_DAYS   = 30         # days per API call
CHUNK_DELAY  = 2.5        # seconds between API calls (be respectful)
PAGE_WAIT    = 8          # seconds to let NSE page fully load + bake cookies

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.0.0 Safari/537.36"
)

# ── API field  →  clean output column ─────────────────────────────────────────
FIELD_MAP = {
    "symbol":            "symbol",
    "company":           "company_name",
    "acqName":           "insider_name",
    "personCategory":    "category",
    "secType":           "security_type",
    "tdpTransactionType": "transaction_type",
    "secAcq":            "quantity",          # no. of securities acquired/disposed
    "secVal":            "value",             # value of transaction (INR)
    "befAcqSharesNo":    "pre_holding_qty",
    "befAcqSharesPer":   "pre_holding_pct",
    "afterAcqSharesNo":  "post_holding_qty",
    "afterAcqSharesPer": "post_holding_pct",
    "acqfromDt":         "acq_from_date",
    "acqtoDt":           "acq_to_date",
    "date":              "disclosure_date",   # date reported to exchange
    "anex":              "regulation",        # e.g. "7(2)" = Form C 2015
    "pid":               "pid",
    "xbrl":              "xbrl_url",
}


# ── Date helpers ───────────────────────────────────────────────────────────────

def _nse_fmt(d: date) -> str:
    """NSE API date format: dd-mm-yyyy."""
    return d.strftime("%d-%m-%Y")


def _parse_date(raw: str) -> str:
    if not raw or str(raw).strip() in ("", "-", "null", "None"):
        return ""
    raw = str(raw).strip()
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%d/%m/%Y", "%d-%b-%Y %H:%M",
                "%d-%m-%Y %H:%M", "%Y-%m-%d"):
        try:
            # Strip time portion if present
            return datetime.strptime(raw.split()[0], fmt.split()[0]).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw


def _parse_number(raw) -> float | str:
    if raw is None or str(raw).strip() in ("", "-", "null", "None"):
        return None
    cleaned = re.sub(r"[,\s₹]", "", str(raw).strip())
    try:
        return float(cleaned)
    except ValueError:
        return str(raw).strip()


def _date_chunks(start: date, end: date, days: int = CHUNK_DAYS):
    cursor = start
    while cursor <= end:
        yield cursor, min(cursor + timedelta(days=days - 1), end)
        cursor += timedelta(days=days)


# ── Session & API calls ────────────────────────────────────────────────────────

def _fetch_chunk(page, from_date: date, to_date: date) -> list[dict]:
    """
    Make a single API call inside the Playwright browser context (so NSE
    session cookies are included automatically) and return the data list.
    """
    url = (
        f"{NSE_API}?index=equities"
        f"&from_date={_nse_fmt(from_date)}"
        f"&to_date={_nse_fmt(to_date)}"
    )

    result = page.evaluate(f"""
        async () => {{
            try {{
                const r = await fetch("{url}", {{
                    credentials: "include",
                    headers: {{
                        "Accept": "application/json, text/plain, */*",
                        "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-insider-trading",
                        "X-Requested-With": "XMLHttpRequest",
                    }}
                }});
                const text = await r.text();
                return {{status: r.status, body: text}};
            }} catch(e) {{
                return {{status: -1, body: e.toString()}};
            }}
        }}
    """)

    if result["status"] != 200:
        print(f"      API error {result['status']}: {result['body'][:200]}")
        return []

    try:
        payload = json.loads(result["body"])
    except json.JSONDecodeError:
        print(f"      JSON parse error: {result['body'][:200]}")
        return []

    raw_records = payload.get("data", [])
    if not isinstance(raw_records, list):
        return []

    # Map to clean schema
    rows = []
    for rec in raw_records:
        row = {out_col: rec.get(api_field) for api_field, out_col in FIELD_MAP.items()}
        rows.append(row)
    return rows


# ── Session helpers ────────────────────────────────────────────────────────────

def _load_nse_session(page, label: str = "Establishing") -> bool:
    """
    Navigate to the NSE insider trading page to bake Akamai session cookies.
    Retries once with a longer timeout if the first attempt times out.
    Returns True on success, False if both attempts fail.
    """
    for attempt, timeout in enumerate([90_000, 120_000], 1):
        try:
            print(f"  {label} NSE session (attempt {attempt})...")
            page.goto(NSE_PAGE, wait_until="domcontentloaded", timeout=timeout)
            time.sleep(PAGE_WAIT)
            print(f"  Session ready.")
            return True
        except Exception as exc:
            print(f"  Session load failed: {exc!s:.120}")
            time.sleep(3)
    return False


# ── Main scrape ────────────────────────────────────────────────────────────────

def scrape(
    from_date: date,
    to_date: date,
    out_path: Path,
    max_chunks: int | None = None,
) -> int:
    """
    Scrape all chunks and write results incrementally to out_path.
    Skips date ranges already present in the file (resume support).
    Returns total rows written.
    """
    chunks = list(_date_chunks(from_date, to_date))
    if max_chunks:
        chunks = chunks[:max_chunks]

    # ── Resume: find which chunks are already covered ─────────────────────────
    already_done: set[str] = set()
    if out_path.exists():
        try:
            existing = pd.read_csv(out_path, usecols=["acq_from_date"])
            already_done = set(existing["acq_from_date"].dropna().unique())
            print(f"Resuming: {len(already_done)} start-dates already in CSV.")
        except Exception:
            pass

    pending = [
        (s, e) for s, e in chunks
        if _parse_date(_nse_fmt(s)) not in already_done
    ]
    skipped = len(chunks) - len(pending)
    print(f"Chunks total: {len(chunks)}  |  to fetch: {len(pending)}  |  skipped: {skipped}")

    if not pending:
        print("Nothing to fetch — already complete.")
        existing = pd.read_csv(out_path)
        return len(existing)

    total_written = int(pd.read_csv(out_path).__len__()) if out_path.exists() else 0

    stealth = Stealth()
    with stealth.use_sync(sync_playwright()) as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        ctx = browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1920, "height": 1080},
            locale="en-IN",
        )
        page = ctx.new_page()

        if not _load_nse_session(page, "Establishing"):
            print("ERROR: Could not establish NSE session. Aborting.")
            browser.close()
            return total_written

        print()

        for i, (chunk_start, chunk_end) in enumerate(pending, 1):
            label = f"{_nse_fmt(chunk_start)} → {_nse_fmt(chunk_end)}"
            print(f"  [{i:>2}/{len(pending)}] {label}", end="  ", flush=True)

            rows = _fetch_chunk(page, chunk_start, chunk_end)
            print(f"+{len(rows):>5} rows", end="", flush=True)

            if rows:
                chunk_df = _clean(pd.DataFrame(rows))
                # Append to CSV (write header only on first write)
                write_header = not out_path.exists()
                chunk_df.to_csv(out_path, mode="a", header=write_header, index=False)
                total_written += len(chunk_df)

            print(f"  (file total: {total_written:>7})")

            if i < len(pending):
                time.sleep(CHUNK_DELAY)

            # Refresh session every 8 chunks — use domcontentloaded (faster/more robust)
            if i % 8 == 0 and i < len(pending):
                _load_nse_session(page, "Refreshing")

        browser.close()

    return total_written


# ── Cleaning ───────────────────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    date_cols   = ["acq_from_date", "acq_to_date", "disclosure_date"]
    number_cols = ["quantity", "value", "pre_holding_qty", "pre_holding_pct",
                   "post_holding_qty", "post_holding_pct"]

    for col in date_cols:
        if col in df.columns:
            df[col] = df[col].apply(_parse_date)

    for col in number_cols:
        if col in df.columns:
            df[col] = df[col].apply(_parse_number)

    if "transaction_type" in df.columns:
        df["transaction_type"] = (
            df["transaction_type"].str.strip().str.upper()
            .map(lambda x: "BUY" if x in ("BUY", "B", "PURCHASE", "ALLOTMENT")
                           else ("SELL" if x in ("SELL", "S", "SALE") else x))
        )

    if "category" in df.columns:
        df["category"] = df["category"].str.strip()

    df.drop_duplicates(subset=["pid"] if "pid" in df.columns else None, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    today      = date.today()
    two_yr_ago = today - timedelta(days=2 * 365 + 10)

    parser = argparse.ArgumentParser(
        description="Scrape NSE insider trading disclosures (SEBI PIT Regs 2015)"
    )
    parser.add_argument("--from", dest="from_date",
                        default=today.replace(year=today.year - 2).strftime("%d/%m/%Y"),
                        help="Start date dd/mm/yyyy (default: 2 years ago)")
    parser.add_argument("--to", dest="to_date",
                        default=today.strftime("%d/%m/%Y"),
                        help="End date dd/mm/yyyy (default: today)")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="Stop after N 30-day chunks (testing)")
    parser.add_argument("--out", default=str(OUT_FILE),
                        help=f"Output CSV (default: {OUT_FILE})")
    args = parser.parse_args()

    def _parse(s):
        return datetime.strptime(s.strip(), "%d/%m/%Y").date()

    from_d = _parse(args.from_date)
    to_d   = _parse(args.to_date)
    out    = Path(args.out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nNSE Insider Trading Scraper  (SEBI PIT Regulations 2015)")
    print(f"Date range  : {from_d} → {to_d}")
    print(f"Output      : {out}\n")

    total = scrape(from_d, to_d, out_path=out, max_chunks=args.max_chunks)

    if total == 0:
        print("\nNo data collected.")
        return

    print(f"\nDone. {total:,} rows in {out}")

    # Print column summary from the saved file
    if out.exists():
        df = pd.read_csv(out, nrows=0)   # just headers
        df_sample = pd.read_csv(out)
        print("\nColumn summary:")
        for col in df_sample.columns:
            sample = df_sample[col].dropna().iloc[0] if df_sample[col].notna().any() else "—"
            print(f"  {col:<22} {df_sample[col].notna().sum():>7}/{len(df_sample)}  e.g. {str(sample)[:50]}")


if __name__ == "__main__":
    main()
