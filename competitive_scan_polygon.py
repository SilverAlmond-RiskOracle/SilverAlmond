"""Competitive scan — Polygon Aave V3 liquidators, last 90 days.

Answers:
  - Who are the top 3 / top 10 liquidators by seized collateral?
  - What share of liquidations does each capture?
  - Concentration: top-3 share, top-10 share.
  - Median per-liq size — proxy for what the economic floor looks like.
  - First/last seen — are the top players long-running operators or new entrants?

Does NOT answer (would need tx-origin analysis):
  - Public mempool vs private orderflow share per liquidator
  - Who uses Fastlane PFL / which bots are searchers vs public
  Those require fetching each tx and inspecting it; out of scope for day-1 scan.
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
OUT = DATA / "competitive_scan_polygon.csv"


def run_allium(sql: str, title: str, poll_timeout_s: int = 300) -> list[dict]:
    r = requests.post(f"{BASE}/queries", headers=H, json={"title": title, "config": {"sql": sql, "limit": 5000}})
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

    rows: list[dict] = []
    offset = 0
    page = 5000
    while True:
        r = requests.get(f"{BASE}/query-runs/{run_id}/results", headers=H, params={"limit": page, "offset": offset})
        if r.status_code != 200:
            raise RuntimeError(f"http {r.status_code}: {r.text[:200]}")
        batch = r.json().get("data", [])
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < page:
            break
        offset += page
    return rows


def main() -> None:
    # Last 90 days of Polygon Aave V3 liquidations, grouped by liquidator
    sql = """
SELECT
    liquidator_address,
    COUNT(*) AS n_liqs,
    SUM(CAST(usd_amount AS DOUBLE)) AS seized_collateral_usd,
    SUM(CAST(repay_usd_amount AS DOUBLE)) AS repaid_debt_usd,
    COUNT(DISTINCT borrower_address) AS n_distinct_borrowers,
    MIN(block_timestamp) AS first_seen,
    MAX(block_timestamp) AS last_seen
FROM polygon.lending.liquidations
WHERE block_timestamp >= CURRENT_DATE - INTERVAL '90' DAY
  AND project = 'aave'
  AND protocol = 'aave_v3'
GROUP BY liquidator_address
ORDER BY seized_collateral_usd DESC
"""
    print("Pulling 90-day Polygon Aave V3 liquidator stats...")
    rows = run_allium(sql, "polygon_aave_v3_liquidators_90d")
    df = pd.DataFrame(rows)
    if df.empty:
        print("  NO liquidations found — sanity check failed.")
        return

    df["seized_collateral_usd"] = pd.to_numeric(df["seized_collateral_usd"], errors="coerce").fillna(0)
    df["repaid_debt_usd"] = pd.to_numeric(df["repaid_debt_usd"], errors="coerce").fillna(0)
    df["n_liqs"] = pd.to_numeric(df["n_liqs"], errors="coerce").fillna(0).astype(int)
    df["n_distinct_borrowers"] = pd.to_numeric(df["n_distinct_borrowers"], errors="coerce").fillna(0).astype(int)
    df = df.sort_values("seized_collateral_usd", ascending=False).reset_index(drop=True)

    total_collateral = df["seized_collateral_usd"].sum()
    total_debt = df["repaid_debt_usd"].sum()
    total_liqs = df["n_liqs"].sum()
    n_liquidators = len(df)

    print(f"\n== 90-day Polygon Aave V3 liquidation landscape ==")
    print(f"Total liquidations:         {total_liqs:,}")
    print(f"Total collateral seized:    ${total_collateral:,.0f}")
    print(f"Total debt repaid:          ${total_debt:,.0f}")
    print(f"Distinct liquidators:       {n_liquidators:,}")
    print(f"Avg bonus (seized-repaid)/repaid: {(total_collateral - total_debt) / max(total_debt, 1):.2%}")
    print()

    # Top N concentration
    for k in [1, 3, 5, 10]:
        top_k = df.head(k)
        share_collateral = top_k["seized_collateral_usd"].sum() / max(total_collateral, 1)
        share_count = top_k["n_liqs"].sum() / max(total_liqs, 1)
        print(f"Top-{k:>2}  collateral share: {share_collateral:>6.1%}   count share: {share_count:>6.1%}")
    print()

    print("== Top 10 by seized collateral ==")
    print(f"{'rank':>4} {'liquidator':<44} {'n_liqs':>8} {'collateral_usd':>16} {'median_$':>12} {'first_seen':<12}")
    for i, r in df.head(10).iterrows():
        median_size = r["seized_collateral_usd"] / max(r["n_liqs"], 1)
        first = str(r["first_seen"])[:10]
        print(f"{i + 1:>4} {r['liquidator_address']:<44} {r['n_liqs']:>8,} "
              f"{r['seized_collateral_usd']:>16,.0f} {median_size:>12,.0f} {first:<12}")

    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
