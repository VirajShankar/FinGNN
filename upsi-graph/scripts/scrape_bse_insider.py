"""
scrape_bse_insider.py — Scrape BSE Insider Trading disclosures (SEBI PIT Regs 2015).

Target: https://www.bseindia.com/corporates/Insider_Trading.aspx
Engine: Playwright (Chromium, headless) + playwright-stealth v2

Key constraints discovered from the live page:
  • BSE enforces a 90-day maximum window per query (client + server side).
    → Script breaks the requested range into ≤90-day chunks automatically.
  • Both the visible text fields (dd/mm/yyyy) AND the hidden date fields
    (YYYYMMDD) must be set before submitting, or the server returns no data.
  • playwright-stealth v2 API: use `Stealth().use_sync(sync_playwright())`
    as the outer context manager — not stealth_sync() or stealth(page).

Usage:
    # Full 2-year pull (default)
    python -m scripts.scrape_bse_insider

    # Custom range (dd/mm/yyyy)
    python -m scripts.scrape_bse_insider --from 01/01/2024 --to 31/12/2024

    # Quick test (first 2 pages of one chunk)
    python -m scripts.scrape_bse_insider --max-pages 2 --from 01/01/2025 --to 28/02/2025

    # Filter to a specific regulation (default: ALL)
    python -m scripts.scrape_bse_insider --regulation "FORM C 2015"

Output:
    data/real/disclosures.csv

Column schema:
    security_code, company_name, insider_name, transaction_date,
    transaction_type, mode, quantity, holding_qty, regulation,
    exchange_report_date
"""

from __future__ import annotations

import argparse
import re
import time
from datetime import datetime, date, timedelta
from pathlib import Path

import pandas as pd
from playwright.sync_api import Page, TimeoutError as PWTimeout, sync_playwright
from playwright_stealth import Stealth

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR      = PROJECT_ROOT / "data" / "real"
OUT_FILE     = OUT_DIR / "disclosures.csv"

# ── Constants ──────────────────────────────────────────────────────────────────
URL          = "https://www.bseindia.com/corporates/Insider_Trading.aspx"
CHUNK_DAYS   = 88          # stay safely under the 90-day server limit
PAGE_DELAY   = 1.5         # seconds between page-turn clicks
LOAD_TIMEOUT = 30_000      # ms to wait after each action

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.0.0 Safari/537.36"
)

# ── Column mapping (table header text → clean field name) ─────────────────────
# Actual BSE table headers (observed from live page):
# Security Code | Security Name | Name of Acquirer/Seller | Transaction Date
# | Buy/Sale | Mode of Buy/Sale | No. of Shares Transacted (Qty, %)
# | Holding After Transaction (Qty, %) | Regulation | Reported to Exchange Date
HEADER_MAP = {
    "security code":                  "security_code",
    "security name":                  "company_name",
    "name of acquirer/seller":        "insider_name",
    "transaction date":               "transaction_date",
    "buy/sale":                       "transaction_type",
    "mode of buy/sale":               "mode",
    "no. of shares transacted":       "quantity",
    "quantity":                       "quantity",
    "holding after transaction":      "holding_qty",
    "%":                              "holding_pct",
    "regulation":                     "regulation",
    "reported to\nexchange date *":   "exchange_report_date",
    "reported to exchange date *":    "exchange_report_date",
    "reported toexchange date *":     "exchange_report_date",
}


# ── Date helpers ───────────────────────────────────────────────────────────────

def _to_display(d: date) -> str:
    """dd/mm/yyyy  — used in BSE text fields."""
    return d.strftime("%d/%m/%Y")


def _to_hidden(d: date) -> str:
    """YYYYMMDD — used in BSE hidden fields."""
    return d.strftime("%Y%m%d")


def _parse_date(raw: str) -> str:
    """Normalise any date string to YYYY-MM-DD."""
    raw = raw.strip()
    if not raw:
        return ""
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw


def _parse_number(raw: str) -> float | str:
    """Strip commas/whitespace and convert to float."""
    cleaned = re.sub(r"[,\s₹]", "", raw.strip())
    if not cleaned:
        return ""
    try:
        return float(cleaned)
    except ValueError:
        return raw.strip()


def _date_chunks(start: date, end: date, chunk_days: int = CHUNK_DAYS):
    """Yield (chunk_start, chunk_end) pairs of ≤chunk_days each."""
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end)
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


# ── Page interaction helpers ───────────────────────────────────────────────────

def _set_date_range(page: Page, from_date: date, to_date: date) -> None:
    """
    Set both the visible text fields AND the hidden YYYYMMDD fields.
    Then fire change/blur events so any JS listeners pick up the values.
    """
    fd_display = _to_display(from_date)
    td_display = _to_display(to_date)
    fd_hidden  = _to_hidden(from_date)
    td_hidden  = _to_hidden(to_date)

    page.evaluate(f"""
        () => {{
            const ids = [
                ['ContentPlaceHolder1_fmdate',    '{fd_hidden}'],
                ['ContentPlaceHolder1_eddate',    '{td_hidden}'],
                ['ContentPlaceHolder1_txtDate',   '{fd_display}'],
                ['ContentPlaceHolder1_txtTodate', '{td_display}'],
            ];
            ids.forEach(([id, val]) => {{
                const el = document.getElementById(id);
                if (el) {{
                    el.value = val;
                    el.dispatchEvent(new Event('change', {{bubbles: true}}));
                    el.dispatchEvent(new Event('blur',   {{bubbles: true}}));
                }}
            }});
        }}
    """)
    time.sleep(0.4)


def _wait_for_table(page: Page) -> None:
    """Wait until the GridView table (or a no-data message) is present."""
    page.wait_for_load_state("networkidle", timeout=LOAD_TIMEOUT)
    time.sleep(1.0)


def _table_row_count(page: Page) -> int:
    """Return the number of <tr> rows in the GridView (0 if not present)."""
    return page.evaluate("""
        () => {
            const t = document.querySelector("table[id*='GridView'], table[id*='gridview']");
            return t ? t.querySelectorAll('tr').length : 0;
        }
    """)


def _has_data(page: Page) -> bool:
    """True if the table has at least one data row (not just header)."""
    text = page.inner_text("body").lower()
    if "no insider trading during selected period" in text:
        return False
    return _table_row_count(page) >= 2


def _has_next_page(page: Page) -> bool:
    """True if a clickable Next/> pager link exists."""
    el = page.query_selector(
        "a[href*='Page$Next'], a:text-is('>'), "
        "a[href*=\"'Page$\"][href*=\"Next\"]"
    )
    return el is not None and el.is_visible()


def _click_next_page(page: Page) -> None:
    """Click the GridView Next pager link and wait for the table to refresh."""
    old_count = _table_row_count(page)
    el = page.query_selector(
        "a[href*='Page$Next'], a:text-is('>')"
    )
    if el:
        el.click()
        # Wait until the row count changes (table refreshed)
        for _ in range(20):
            time.sleep(0.5)
            new_count = _table_row_count(page)
            if new_count != old_count:
                break
        page.wait_for_load_state("networkidle", timeout=LOAD_TIMEOUT)
        time.sleep(PAGE_DELAY)


# ── Table scraping ─────────────────────────────────────────────────────────────

def _scrape_table(page: Page) -> list[dict]:
    """Extract all data rows from the currently visible GridView page."""
    rows_data = page.evaluate("""
        () => {
            const t = document.querySelector("table[id*='GridView'], table[id*='gridview']");
            if (!t) return {headers: [], rows: []};
            const allRows = Array.from(t.querySelectorAll('tr'));
            const headers = Array.from(allRows[0].querySelectorAll('th'))
                                 .map(th => th.innerText.trim().toLowerCase());
            const rows = allRows.slice(1).map(
                tr => Array.from(tr.querySelectorAll('td')).map(td => td.innerText.trim())
            ).filter(r => r.length > 1);
            return {headers, rows};
        }
    """)

    headers = [HEADER_MAP.get(h, h) for h in rows_data.get("headers", [])]
    records = []
    for row in rows_data.get("rows", []):
        rec = {}
        for i, val in enumerate(row):
            col = headers[i] if i < len(headers) else f"col_{i}"
            rec[col] = val
        if rec:
            records.append(rec)
    return records


# ── Single-chunk scrape ────────────────────────────────────────────────────────

def _scrape_chunk(
    page: Page,
    from_date: date,
    to_date: date,
    regulation: str,
    max_pages: int | None,
) -> list[dict]:
    """
    Set the date range on the currently open BSE page, submit, and iterate
    through all pages, returning all collected rows.
    """
    label = f"{_to_display(from_date)} → {_to_display(to_date)}"

    # Set regulation dropdown
    page.select_option("#ContentPlaceHolder1_ddlregulation", value=regulation)
    time.sleep(0.3)

    # Set dates
    _set_date_range(page, from_date, to_date)

    # Submit form
    page.click("#ContentPlaceHolder1_btnSubmit")
    _wait_for_table(page)

    if not _has_data(page):
        print(f"    {label}  →  no data")
        return []

    all_rows: list[dict] = []
    page_num = 1

    while True:
        rows = _scrape_table(page)
        all_rows.extend(rows)
        print(f"    {label}  page {page_num:>3}  +{len(rows):>4} rows  (total {len(all_rows)})")

        if max_pages and page_num >= max_pages:
            break
        if not _has_next_page(page):
            break

        _click_next_page(page)
        page_num += 1

    return all_rows


# ── Main orchestration ─────────────────────────────────────────────────────────

def scrape(
    from_date: date,
    to_date: date,
    regulation: str = "ALL",
    max_pages: int | None = None,
) -> pd.DataFrame:
    """
    Scrape all insider trading disclosures between from_date and to_date.
    Automatically chunks the range into ≤90-day windows.
    """
    chunks = list(_date_chunks(from_date, to_date))
    print(f"Date range split into {len(chunks)} chunk(s) of ≤{CHUNK_DAYS} days each.")

    all_rows: list[dict] = []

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

        print(f"Opening {URL} ...")
        page.goto(URL, wait_until="networkidle", timeout=60_000)
        time.sleep(2)

        for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
            print(f"\n  Chunk {i}/{len(chunks)}")
            rows = _scrape_chunk(page, chunk_start, chunk_end, regulation, max_pages)
            all_rows.extend(rows)

            # Navigate back to fresh form between chunks
            if i < len(chunks):
                page.goto(URL, wait_until="networkidle", timeout=60_000)
                time.sleep(2)

        browser.close()

    if not all_rows:
        return pd.DataFrame()

    return _clean(pd.DataFrame(all_rows))


# ── Data cleaning ──────────────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    date_cols   = [c for c in df.columns if "date" in c]
    number_cols = ["quantity", "holding_qty", "holding_pct"]

    for col in date_cols:
        if col in df.columns:
            df[col] = df[col].apply(_parse_date)

    for col in number_cols:
        if col in df.columns:
            df[col] = df[col].apply(_parse_number)

    if "transaction_type" in df.columns:
        df["transaction_type"] = (
            df["transaction_type"]
            .str.strip().str.upper()
            .map(lambda x: "BUY" if x in ("B", "BUY", "PURCHASE") else
                           ("SELL" if x in ("S", "SELL", "SALE") else x))
        )

    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    today      = date.today()
    two_yr_ago = today - timedelta(days=2 * 365 + 10)

    parser = argparse.ArgumentParser(
        description="Scrape BSE insider-trading disclosures (SEBI PIT Regs 2015)"
    )
    parser.add_argument(
        "--from", dest="from_date",
        default=_to_display(two_yr_ago),
        help="Start date dd/mm/yyyy (default: 2 years ago)",
    )
    parser.add_argument(
        "--to", dest="to_date",
        default=_to_display(today),
        help="End date dd/mm/yyyy (default: today)",
    )
    parser.add_argument(
        "--regulation", default="ALL",
        choices=["ALL", "FORM C 2015         ", "FORM D 2015         ",
                 "FORM C 2015", "FORM D 2015",
                 "13(4)", "13(4A)", "13(6)", "INVIT Annex-I", "REIT Annex-I"],
        help="Regulation filter (default: ALL)",
    )
    parser.add_argument(
        "--max-pages", type=int, default=None,
        help="Stop after N pages per chunk (testing only)",
    )
    parser.add_argument(
        "--out", default=str(OUT_FILE),
        help=f"Output CSV path (default: {OUT_FILE})",
    )
    args = parser.parse_args()

    # Parse dd/mm/yyyy → date
    def parse_arg_date(s: str) -> date:
        return datetime.strptime(s.strip(), "%d/%m/%Y").date()

    from_d = parse_arg_date(args.from_date)
    to_d   = parse_arg_date(args.to_date)

    # Normalise regulation (strip trailing spaces for display)
    regulation = args.regulation.strip()
    # BSE dropdown values have trailing spaces for FORM C/D — add them back
    if regulation == "FORM C 2015":
        regulation = "FORM C 2015         "
    elif regulation == "FORM D 2015":
        regulation = "FORM D 2015         "

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)

    print("\nBSE Insider Trading Scraper (SEBI PIT Regs)")
    print(f"Date range  : {_to_display(from_d)} → {_to_display(to_d)}")
    print(f"Regulation  : {regulation.strip()}")
    print(f"Output      : {out_path}\n")

    df = scrape(
        from_date=from_d,
        to_date=to_d,
        regulation=regulation,
        max_pages=args.max_pages,
    )

    if df.empty:
        print("\nNo data collected — CSV not written.")
        return

    # If appending to existing file
    if out_path.exists():
        existing = pd.read_csv(out_path)
        df = pd.concat([existing, df], ignore_index=True).drop_duplicates()
        print(f"\nAppended to existing CSV (new total: {len(df)} rows)")

    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df):,} rows → {out_path}")
    print("\nColumn summary:")
    for col in df.columns:
        print(f"  {col:<30} {df[col].notna().sum():>6} / {len(df)} non-null")


if __name__ == "__main__":
    main()
