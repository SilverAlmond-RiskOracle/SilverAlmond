"""Phase 0 scan #2 — decisive constraints before committing to Phase 0.

Two scans:

SCAN 1: Public vs. private tx submission for top-10 Polygon Aave V3 liquidators.
  Heuristics (on-chain-observable):
    - from_address == liquidator_address → direct EOA submission (usually public)
      from_address != liquidator_address → submitted via a relayer / bundler
    - transaction_index within block: 0 or very early = MEV searcher top-of-block
      pattern; random position = likely public mempool
    - gas_price vs block median = aggressive bidder or not

  Limitation: this is directional, not definitive. "Private orderflow" on Polygon
  includes direct-to-builder (Fastlane PFL) paths that still look on-chain like
  normal tx. A fuller answer would need Libmev/EigenPhi or mempool archive data.
  We flag the ambiguity explicitly.

SCAN 2: Multi-asset density of the liquidated population — is our niche dense
  enough? For each distinct borrower liquidated in the 90-day window, count the
  distinct collateral assets they were liquidated across. This is a FLOOR on
  multi-asset density (a borrower with 3 collateral types but only one seized
  shows as 1-asset here). True multi-asset share is ≥ this number.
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


def run_allium(sql: str, title: str, poll_timeout_s: int = 300) -> list[dict]:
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

    rows: list[dict] = []
    offset = 0
    page = 10000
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


def scan_submission_pattern() -> pd.DataFrame:
    """Scan 1: for top-10 liquidators, look at their liquidation tx patterns."""
    top_liquidators = pd.read_csv(DATA / "competitive_scan_polygon.csv").head(10)
    top_addrs = [a.lower() for a in top_liquidators["liquidator_address"].tolist()]
    addr_list = ", ".join([f"'{a}'" for a in top_addrs])

    sql = f"""
WITH liqs AS (
  SELECT
    lower(liquidator_address) AS liquidator_lc,
    transaction_hash,
    block_number,
    block_timestamp
  FROM polygon.lending.liquidations
  WHERE block_timestamp >= CURRENT_DATE - INTERVAL '30' DAY
    AND project = 'aave'
    AND protocol = 'aave_v3'
    AND lower(liquidator_address) IN ({addr_list})
)
SELECT
  l.liquidator_lc,
  l.transaction_hash,
  l.block_number,
  t.from_address,
  t.transaction_index,
  t.gas_price,
  (t.transaction_index = 0) AS top_of_block,
  (lower(t.from_address) != l.liquidator_lc) AS relayed
FROM liqs l
LEFT JOIN polygon.raw.transactions t
  ON l.transaction_hash = t.hash
  AND l.block_number = t.block_number
"""
    print("Scan 1: submission patterns for top-10 (last 30 days)...")
    rows = run_allium(sql, "polygon_top10_submission_30d")
    df = pd.DataFrame(rows)
    if df.empty:
        print("  no tx data returned")
        return df

    df["transaction_index"] = pd.to_numeric(df["transaction_index"], errors="coerce")
    df["top_of_block"] = df["top_of_block"].astype(bool)
    df["relayed"] = df["relayed"].astype(bool)

    summary = (
        df.groupby("liquidator_lc")
        .agg(
            n_tx=("transaction_hash", "count"),
            pct_relayed=("relayed", "mean"),
            pct_top_of_block=("top_of_block", "mean"),
            median_tx_index=("transaction_index", "median"),
        )
        .reset_index()
        .sort_values("n_tx", ascending=False)
    )
    # Merge rank from previous scan
    rank_map = {a.lower(): i + 1 for i, a in enumerate(top_liquidators["liquidator_address"].tolist())}
    summary["rank"] = summary["liquidator_lc"].map(rank_map)
    summary = summary.sort_values("rank")

    print(f"\n== SCAN 1: Top-10 submission patterns (30-day) ==")
    print(f"{'rk':>3} {'liquidator':<44} {'n_tx':>6} {'pct_relayed':>12} {'pct_top_of_blk':>15} {'median_idx':>11}")
    for _, r in summary.iterrows():
        print(
            f"{int(r['rank']):>3} {r['liquidator_lc']:<44} {int(r['n_tx']):>6,} "
            f"{r['pct_relayed']:>12.1%} {r['pct_top_of_block']:>15.1%} {r['median_tx_index']:>11.0f}"
        )

    # Aggregate verdict
    total_tx = summary["n_tx"].sum()
    weighted_relayed = (summary["n_tx"] * summary["pct_relayed"]).sum() / max(total_tx, 1)
    weighted_top = (summary["n_tx"] * summary["pct_top_of_block"]).sum() / max(total_tx, 1)
    print(f"\nAggregate (n={total_tx:,} txs across top 10):")
    print(f"  volume-weighted relay rate:       {weighted_relayed:.1%}")
    print(f"  volume-weighted top-of-block rate: {weighted_top:.1%}")
    if weighted_relayed >= 0.7:
        verdict = "DOMINATED by private relays — execution path requires relay integration"
    elif weighted_relayed >= 0.3:
        verdict = "MIXED — public mempool viable for subset; relay integration still valuable"
    else:
        verdict = "PUBLIC MEMPOOL MEANINGFUL — execution via public mempool is competitive"
    print(f"  verdict: {verdict}")
    summary.to_csv(DATA / "competitive_scan_submission.csv", index=False)
    return summary


def scan_multi_asset_density() -> None:
    """Scan 2: how many distinct collateral assets per liquidated borrower in 90d?
    This is a FLOOR — a multi-asset borrower whose liq only touched one collateral
    counts as 1-asset here. True multi-asset share is ≥ this number.
    """
    sql = """
WITH borrower_assets AS (
  SELECT
    lower(borrower_address) AS borrower_lc,
    COUNT(DISTINCT lower(token_address)) AS n_distinct_col_assets_liquidated,
    COUNT(*) AS n_liq_events,
    SUM(CAST(usd_amount AS DOUBLE)) AS total_seized_usd
  FROM polygon.lending.liquidations
  WHERE block_timestamp >= CURRENT_DATE - INTERVAL '90' DAY
    AND project = 'aave'
    AND protocol = 'aave_v3'
  GROUP BY lower(borrower_address)
)
SELECT
  CASE
    WHEN n_distinct_col_assets_liquidated >= 3 THEN '3+'
    WHEN n_distinct_col_assets_liquidated = 2 THEN '2'
    ELSE '1'
  END AS bucket,
  COUNT(*) AS n_borrowers,
  SUM(n_liq_events) AS n_events,
  SUM(total_seized_usd) AS seized_usd
FROM borrower_assets
GROUP BY 1
ORDER BY 1
"""
    print("\nScan 2: multi-asset density of liquidated borrowers (90d, FLOOR estimate)...")
    rows = run_allium(sql, "polygon_multi_asset_density_90d")
    df = pd.DataFrame(rows)
    if df.empty:
        print("  no data")
        return
    df["n_borrowers"] = pd.to_numeric(df["n_borrowers"], errors="coerce").fillna(0).astype(int)
    df["n_events"] = pd.to_numeric(df["n_events"], errors="coerce").fillna(0).astype(int)
    df["seized_usd"] = pd.to_numeric(df["seized_usd"], errors="coerce").fillna(0)

    total_borrowers = df["n_borrowers"].sum()
    total_events = df["n_events"].sum()
    total_usd = df["seized_usd"].sum()

    print(f"\n== SCAN 2: Multi-asset density (90d FLOOR — undercounts true multi-asset) ==")
    print(f"{'bucket':<8} {'n_borrowers':>12} {'% borrowers':>12} {'n_events':>10} {'seized_usd':>14} {'% value':>10}")
    for _, r in df.iterrows():
        print(
            f"{r['bucket']:<8} {r['n_borrowers']:>12,} "
            f"{r['n_borrowers'] / max(total_borrowers, 1):>12.1%} "
            f"{r['n_events']:>10,} "
            f"${r['seized_usd']:>13,.0f} "
            f"{r['seized_usd'] / max(total_usd, 1):>10.1%}"
        )
    print(f"\n(Totals: {total_borrowers:,} borrowers, {total_events:,} events, ${total_usd:,.0f} seized)")

    multi_share_borrowers = (df[df["bucket"] != "1"]["n_borrowers"].sum()) / max(total_borrowers, 1)
    multi_share_value = (df[df["bucket"] != "1"]["seized_usd"].sum()) / max(total_usd, 1)
    print(f"\nMulti-asset (≥2 distinct seized) borrowers: {multi_share_borrowers:.1%}")
    print(f"Multi-asset value share:                    {multi_share_value:.1%}")
    print("\nNote: true multi-asset borrower share (≥2 collateral POSITIONS, not seized-types)")
    print("is higher than this floor — Phase 1.5 Aug 2024 data showed ~80% of liquidated")
    print("borrowers had ≥2 collateral positions at snapshot. The floor below is the")
    print("evidence we have directly from liq events alone.")

    if multi_share_value >= 0.30:
        verdict = "HEALTHY — niche has enough surface area"
    elif multi_share_value >= 0.10:
        verdict = "MARGINAL — viable but tight; check true multi-asset share via Phase 1.5 proxy"
    else:
        verdict = "DEAD ZONE — multi-asset too rare to build on"
    print(f"  verdict (value-based): {verdict}")

    df.to_csv(DATA / "competitive_scan_multi_asset.csv", index=False)


def main() -> None:
    scan_submission_pattern()
    scan_multi_asset_density()


if __name__ == "__main__":
    main()
