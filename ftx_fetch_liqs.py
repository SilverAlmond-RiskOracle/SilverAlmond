"""Fetch Aave V3 Polygon liquidations for the FTX Nov 2022 window.

Writes data/clean_multichain_ftx_nov2022_positions_dedup.csv with the minimum
columns needed by phase15_decision_analysis.build_universe:
  chain, borrower, liq_time
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ["ALLIUM_API_KEY"]
BASE = "https://api.allium.so/api/v1/explorer"
H = {"X-API-Key": KEY, "Content-Type": "application/json"}

DATA = Path("data")
START = "2022-11-03"
END = "2022-11-10"  # exclusive


def run_allium(sql: str, title: str, poll_timeout_s: int = 600) -> list[dict]:
    r = requests.post(f"{BASE}/queries", headers=H, json={"title": title, "config": {"sql": sql, "limit": 50000}})
    r.raise_for_status()
    qid = r.json()["query_id"]
    r = requests.post(f"{BASE}/queries/{qid}/run-async", headers=H, json={"parameters": {}})
    r.raise_for_status()
    run_id = r.json()["run_id"]
    start = time.time()
    while time.time() - start < poll_timeout_s:
        time.sleep(3)
        resp = requests.get(f"{BASE}/query-runs/{run_id}", headers=H)
        if resp.status_code != 200:
            time.sleep(5)
            continue
        s = resp.json()
        st = (s.get("status") or "").lower()
        if st == "success":
            break
        if st in ("failed", "error", "cancelled"):
            raise RuntimeError(f"Allium failed: {s.get('error')}")
    else:
        raise TimeoutError(f"{run_id} didn't finish in {poll_timeout_s}s")

    all_rows: list[dict] = []
    offset = 0
    page = 10000
    while True:
        r = requests.get(f"{BASE}/query-runs/{run_id}/results", headers=H, params={"limit": page, "offset": offset})
        if r.status_code != 200:
            raise RuntimeError(f"http {r.status_code}: {r.text[:200]}")
        rows = r.json().get("data", [])
        if not rows:
            break
        all_rows.extend(rows)
        if len(rows) < page:
            break
        offset += page
    return all_rows


def main() -> None:
    # Count first — sanity check that there are enough liquidations
    count_sql = f"""
SELECT COUNT(*) AS n,
       COUNT(DISTINCT borrower_address) AS n_borrowers
FROM polygon.lending.liquidations
WHERE block_timestamp >= '{START}'
  AND block_timestamp <  '{END}'
  AND project = 'aave'
  AND protocol = 'aave_v3'
"""
    print("Counting FTX Nov 2022 polygon aave_v3 liquidations...")
    rows = run_allium(count_sql, "ftx_count")
    print(f"  {rows}")

    # Pull the events
    events_sql = f"""
SELECT
    block_number,
    block_timestamp,
    transaction_hash,
    borrower_address,
    token_address        AS collateral_address,
    token_symbol         AS collateral_symbol,
    usd_amount           AS collateral_usd,
    repay_token_address  AS debt_address,
    repay_token_symbol   AS debt_symbol,
    repay_usd_amount     AS debt_usd
FROM polygon.lending.liquidations
WHERE block_timestamp >= '{START}'
  AND block_timestamp <  '{END}'
  AND project = 'aave'
  AND protocol = 'aave_v3'
ORDER BY block_number
"""
    print("Fetching events...")
    rows = run_allium(events_sql, "ftx_events")
    df = pd.DataFrame(rows)
    if df.empty:
        print("  No liquidations found in window — FTX Nov 2022 may be too early for V3 Polygon.")
        return
    print(f"  raw events: {len(df):,}")

    # Dedupe to first-liquidation per borrower (matches Phase 1.3 methodology)
    df["liq_time"] = pd.to_datetime(df["block_timestamp"], utc=True)
    df = df.sort_values("block_number").drop_duplicates("borrower_address", keep="first")
    df["chain"] = "polygon"
    df["borrower"] = df["borrower_address"].str.lower()
    out = df[
        [
            "chain",
            "borrower",
            "liq_time",
            "block_number",
            "collateral_symbol",
            "debt_symbol",
            "collateral_usd",
            "debt_usd",
        ]
    ].copy()
    out_path = DATA / "clean_multichain_ftx_nov2022_positions_dedup.csv"
    out.to_csv(out_path, index=False)
    print(f"  first-liquidation per borrower: {len(out):,}")
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
