"""
dune_multi_asset.py — Pull multi-asset portfolio data from Dune.

Fetches per-user, per-asset collateral positions from Aave V2/V3 for wallets
that held 2+ distinct collateral assets at the start of each crash window.
Joins with liquidation outcomes to create the ground truth dataset for
validating whether multi-asset simulation adds value over per-asset scoring.

Output CSVs (data/):
  multi_asset_{protocol}_{event}_portfolios.csv
    Columns: user_addr, asset_address, asset_symbol, collateral_usd,
             debt_usd, n_collateral_assets, was_liquidated

This is the CRITICAL dataset for the Pro tier validation:
  - Score each portfolio with per-asset closed-form (max/sum of vol_adj_dtl)
  - Score with full simulation (cascade, correlation)
  - Compare against actual liquidation outcomes
  - If simulation catches cases that simple misses → Pro tier justified
  - If not → pivot to infrastructure monetization
"""

import os
import pathlib
import time

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ["DUNE_API_KEY"]
BASE = "https://api.dune.com/api/v1"
HEADERS = {"X-Dune-API-Key": API_KEY, "Content-Type": "application/json"}
OUT = pathlib.Path("data")
OUT.mkdir(exist_ok=True)

# ── Crash windows ────────────────────────────────────────────────────────────
# Same windows as dune_positions.py but we query per-asset breakdown.

WINDOWS_V2 = {
    "may_2021": {
        "label": "May 2021 — BTC -50% ETH -60%",
        "crash_start": "2021-05-01",
        "crash_end": "2021-06-01",
        "active_from": "2020-11-01",
    },
    "june_2022": {
        "label": "June 2022 — ETH -55% BTC -74%",
        "crash_start": "2022-06-01",
        "crash_end": "2022-07-01",
        "active_from": "2021-12-01",
    },
    "nov_2022": {
        "label": "Nov 2022 — FTX collapse BTC -26%",
        "crash_start": "2022-11-07",
        "crash_end": "2022-11-30",
        "active_from": "2022-05-07",
    },
}

WINDOWS_V3 = {
    "aug_2024": {
        "label": "Aug 2024 — Black Monday ETH -33% in 24h",
        "crash_start": "2024-08-05",
        "crash_end": "2024-08-20",
        "active_from": "2024-02-05",
    },
}

# ── Known asset metadata ─────────────────────────────────────────────────────
# Liquidation thresholds (Aave V2/V3 Ethereum mainnet governance values)
# and approximate 30d annualised vol at time of major crash events.
# Used by the scoring script to compute HF and vol-adj DTL per asset.

ASSET_META = {
    # Aave V2 assets (Ethereum mainnet)
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": {"symbol": "WETH", "lt": 0.825, "vol": 0.65},
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": {"symbol": "WBTC", "lt": 0.780, "vol": 0.48},
    "0x514910771af9ca656af840dff83e8264ecf986ca": {"symbol": "LINK", "lt": 0.800, "vol": 0.70},
    "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984": {"symbol": "UNI", "lt": 0.770, "vol": 0.75},
    "0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9": {"symbol": "AAVE", "lt": 0.660, "vol": 0.70},
    "0x9f8f72aa9304c8b593d555f12ef6589cc3a579a2": {"symbol": "MKR", "lt": 0.700, "vol": 0.60},
    "0xc011a73ee8576fb46f5e1c5751ca3b9fe0af2a6f": {"symbol": "SNX", "lt": 0.650, "vol": 0.80},
    "0xd533a949740bb3306d119cc777fa900ba034cd52": {"symbol": "CRV", "lt": 0.620, "vol": 0.90},
    "0xba100000625a3754423978a60c9317c58a424e3d": {"symbol": "BAL", "lt": 0.680, "vol": 0.78},
    "0x0bc529c00c6401aef6d220be8c6ea1667f6ad93e": {"symbol": "YFI", "lt": 0.650, "vol": 0.85},
    # Stablecoins (collateral, not typically liquidation-driving)
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": {"symbol": "USDC", "lt": 0.850, "vol": 0.02},
    "0xdac17f958d2ee523a2206206994597c13d831ec7": {"symbol": "USDT", "lt": 0.850, "vol": 0.02},
    "0x6b175474e89094c44da98b954eedeac495271d0f": {"symbol": "DAI", "lt": 0.850, "vol": 0.02},
    # Aave V3 additions
    "0xae78736cd615f374d3085123a210448e74fc6393": {"symbol": "rETH", "lt": 0.820, "vol": 0.62},
    "0xbe9895146f7af43049ca1c1ae358b0541ea49704": {"symbol": "cbETH", "lt": 0.820, "vol": 0.63},
    "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0": {"symbol": "wstETH", "lt": 0.830, "vol": 0.60},
}


# ── SQL: Per-asset collateral breakdown for multi-asset wallets (Aave V2) ────
MULTI_ASSET_SQL_V2 = """
WITH
-- Net collateral per user per asset
deposits AS (
    SELECT
        d."user"                                   AS user_addr,
        d."reserve"                                AS asset,
        SUM(CAST(d."amount" AS DOUBLE)
            / POWER(10, COALESCE(t.decimals, 18))) AS deposit_tokens
    FROM aave_v2_ethereum.LendingPool_evt_Deposit d
    LEFT JOIN tokens.erc20 t
           ON t.contract_address = d."reserve" AND t.blockchain = 'ethereum'
    WHERE d.evt_block_time < TIMESTAMP '{crash_start}'
    GROUP BY 1, 2
),
withdraws AS (
    SELECT
        w."user"                                   AS user_addr,
        w."reserve"                                AS asset,
        SUM(CAST(w."amount" AS DOUBLE)
            / POWER(10, COALESCE(t.decimals, 18))) AS withdraw_tokens
    FROM aave_v2_ethereum.LendingPool_evt_Withdraw w
    LEFT JOIN tokens.erc20 t
           ON t.contract_address = w."reserve" AND t.blockchain = 'ethereum'
    WHERE w.evt_block_time < TIMESTAMP '{crash_start}'
    GROUP BY 1, 2
),
net_col AS (
    SELECT
        COALESCE(d.user_addr, w.user_addr) AS user_addr,
        COALESCE(d.asset, w.asset)         AS asset,
        COALESCE(d.deposit_tokens, 0)
            - COALESCE(w.withdraw_tokens, 0) AS net_tokens
    FROM deposits d
    FULL OUTER JOIN withdraws w
        ON d.user_addr = w.user_addr AND d.asset = w.asset
),

-- Net debt per user (total, not per-asset — Aave debt is fungible)
borrows AS (
    SELECT
        b."onBehalfOf"                             AS user_addr,
        SUM(CAST(b."amount" AS DOUBLE)
            / POWER(10, COALESCE(t.decimals, 18))
            * COALESCE(p.price, 0))                AS borrow_usd
    FROM aave_v2_ethereum.LendingPool_evt_Borrow b
    LEFT JOIN tokens.erc20 t
           ON t.contract_address = b."reserve" AND t.blockchain = 'ethereum'
    LEFT JOIN prices.usd p
           ON p.contract_address = b."reserve"
          AND p.blockchain = 'ethereum'
          AND p.minute >= TIMESTAMP '{crash_start}'
          AND p.minute <  TIMESTAMP '{crash_start}' + INTERVAL '1' HOUR
    WHERE b.evt_block_time < TIMESTAMP '{crash_start}'
    GROUP BY 1
),
repays AS (
    SELECT
        r."user"                                   AS user_addr,
        SUM(CAST(r."amount" AS DOUBLE)
            / POWER(10, COALESCE(t.decimals, 18))
            * COALESCE(p.price, 0))                AS repay_usd
    FROM aave_v2_ethereum.LendingPool_evt_Repay r
    LEFT JOIN tokens.erc20 t
           ON t.contract_address = r."reserve" AND t.blockchain = 'ethereum'
    LEFT JOIN prices.usd p
           ON p.contract_address = r."reserve"
          AND p.blockchain = 'ethereum'
          AND p.minute >= TIMESTAMP '{crash_start}'
          AND p.minute <  TIMESTAMP '{crash_start}' + INTERVAL '1' HOUR
    WHERE r.evt_block_time < TIMESTAMP '{crash_start}'
    GROUP BY 1
),
net_debt AS (
    SELECT
        COALESCE(b.user_addr, r.user_addr) AS user_addr,
        COALESCE(b.borrow_usd, 0)
            - COALESCE(r.repay_usd, 0)    AS total_debt_usd
    FROM borrows b
    FULL OUTER JOIN repays r ON b.user_addr = r.user_addr
),

-- Token prices at crash start
prices_snap AS (
    SELECT
        contract_address,
        AVG(price) AS price_usd
    FROM prices.usd
    WHERE blockchain = 'ethereum'
      AND minute >= TIMESTAMP '{crash_start}'
      AND minute <  TIMESTAMP '{crash_start}' + INTERVAL '1' HOUR
    GROUP BY 1
),

-- Per-user per-asset collateral in USD
col_usd AS (
    SELECT
        nc.user_addr,
        nc.asset                                    AS asset_address,
        nc.net_tokens * COALESCE(ps.price_usd, 0)  AS collateral_usd
    FROM net_col nc
    LEFT JOIN prices_snap ps ON ps.contract_address = nc.asset
    WHERE nc.net_tokens > 0
      AND nc.net_tokens * COALESCE(ps.price_usd, 0) >= 100  -- filter dust
),

-- Count distinct collateral assets per user
user_asset_count AS (
    SELECT
        user_addr,
        COUNT(DISTINCT asset_address) AS n_collateral_assets,
        SUM(collateral_usd)           AS total_col_usd
    FROM col_usd
    GROUP BY 1
    HAVING COUNT(DISTINCT asset_address) >= 2  -- MULTI-ASSET ONLY
       AND SUM(collateral_usd) >= 500          -- minimum portfolio size
),

-- Active users filter
active_users AS (
    SELECT DISTINCT "onBehalfOf" AS user_addr
    FROM aave_v2_ethereum.LendingPool_evt_Borrow
    WHERE evt_block_time >= TIMESTAMP '{active_from}'
      AND evt_block_time <  TIMESTAMP '{crash_start}'
    UNION
    SELECT DISTINCT "user" AS user_addr
    FROM aave_v2_ethereum.LendingPool_evt_Deposit
    WHERE evt_block_time >= TIMESTAMP '{active_from}'
      AND evt_block_time <  TIMESTAMP '{crash_start}'
),

-- Liquidation outcomes
liquidated AS (
    SELECT DISTINCT "user" AS user_addr
    FROM aave_v2_ethereum.LendingPool_evt_LiquidationCall
    WHERE evt_block_time >= TIMESTAMP '{crash_start}'
      AND evt_block_time <  TIMESTAMP '{crash_end}'
)

-- Final: per-user per-asset rows for multi-asset wallets
SELECT
    c.user_addr,
    c.asset_address,
    ROUND(c.collateral_usd, 2) AS collateral_usd,
    ROUND(d.total_debt_usd, 2) AS total_debt_usd,
    ROUND(uc.total_col_usd, 2) AS total_col_usd,
    uc.n_collateral_assets,
    ROUND(c.collateral_usd / uc.total_col_usd, 4) AS weight,
    CASE WHEN liq.user_addr IS NOT NULL THEN 1 ELSE 0 END AS was_liquidated
FROM col_usd c
JOIN user_asset_count uc ON c.user_addr = uc.user_addr
JOIN net_debt d          ON c.user_addr = d.user_addr
JOIN active_users a      ON c.user_addr = a.user_addr
LEFT JOIN liquidated liq ON c.user_addr = liq.user_addr
WHERE d.total_debt_usd >= 100
  AND d.total_debt_usd / uc.total_col_usd BETWEEN 0.01 AND 1.50
ORDER BY c.user_addr, c.collateral_usd DESC
"""

# ── SQL: Same query for Aave V3 ─────────────────────────────────────────────
MULTI_ASSET_SQL_V3 = (
    MULTI_ASSET_SQL_V2.replace("aave_v2_ethereum.LendingPool_evt_Deposit", "aave_v3_ethereum.Pool_evt_Supply")
    .replace("aave_v2_ethereum.LendingPool_evt_Borrow", "aave_v3_ethereum.Pool_evt_Borrow")
    .replace("aave_v2_ethereum.LendingPool_evt_Repay", "aave_v3_ethereum.Pool_evt_Repay")
    .replace("aave_v2_ethereum.LendingPool_evt_Withdraw", "aave_v3_ethereum.Pool_evt_Withdraw")
    .replace(
        "aave_v2_ethereum.LendingPool_evt_LiquidationCall",
        "aave_v3_ethereum.Pool_evt_LiquidationCall",
    )
)


# ── Dune API helpers (same as dune_positions.py) ─────────────────────────────
def run_query(sql: str, label: str, timeout_polls: int = 180) -> list:
    print(f"  [{label}] Creating query...")
    r = requests.post(
        f"{BASE}/query",
        headers=HEADERS,
        json={"name": label, "query_sql": sql, "is_private": False},
    )
    r.raise_for_status()
    qid = r.json()["query_id"]

    print(f"  [{label}] Executing (query_id={qid})...")
    r = requests.post(
        f"{BASE}/query/{qid}/execute",
        headers=HEADERS,
        json={"performance": "medium"},
    )
    r.raise_for_status()
    eid = r.json()["execution_id"]

    for i in range(timeout_polls):
        time.sleep(10)
        r = requests.get(f"{BASE}/execution/{eid}/status", headers=HEADERS)
        st = r.json()["state"]
        elapsed = (i + 1) * 10
        print(f"  [{label}] {st}  ({elapsed}s elapsed)", end="\r")
        if st == "QUERY_STATE_COMPLETED":
            print()
            break
        if "FAILED" in st or "CANCELLED" in st:
            raise RuntimeError(f"{label}: {r.json()}")
    else:
        raise TimeoutError(f"{label}: timed out after {timeout_polls * 10}s")

    rows, offset = [], 0
    while True:
        r = requests.get(
            f"{BASE}/execution/{eid}/results",
            headers=HEADERS,
            params={"limit": 10_000, "offset": offset},
        )
        r.raise_for_status()
        batch = r.json()["result"]["rows"]
        rows.extend(batch)
        if len(batch) < 10_000:
            break
        offset += 10_000

    print(f"  [{label}] Done — {len(rows):,} rows")
    return rows


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    # Aave V2 events
    for window_key, cfg in WINDOWS_V2.items():
        out_file = OUT / f"multi_asset_v2_{window_key}.csv"
        if out_file.exists():
            print(f"\n[SKIP] {window_key} — {out_file} already exists")
            continue

        print(f"\n{'=' * 65}")
        print(f"  {cfg['label']}  [Aave V2]")
        print(f"  Crash window: {cfg['crash_start']} → {cfg['crash_end']}")
        print(f"{'=' * 65}\n")

        sql = MULTI_ASSET_SQL_V2.format(
            crash_start=cfg["crash_start"],
            crash_end=cfg["crash_end"],
            active_from=cfg["active_from"],
        )
        rows = run_query(sql, f"multi_v2_{window_key}")
        df = pd.DataFrame(rows)

        if df.empty:
            print(f"  [WARN] No rows returned for {window_key}")
            continue

        df.to_csv(out_file, index=False)
        _summarize(df, cfg["label"])

    # Aave V3 events
    for window_key, cfg in WINDOWS_V3.items():
        out_file = OUT / f"multi_asset_v3_{window_key}.csv"
        if out_file.exists():
            print(f"\n[SKIP] {window_key} — {out_file} already exists")
            continue

        print(f"\n{'=' * 65}")
        print(f"  {cfg['label']}  [Aave V3]")
        print(f"  Crash window: {cfg['crash_start']} → {cfg['crash_end']}")
        print(f"{'=' * 65}\n")

        sql = MULTI_ASSET_SQL_V3.format(
            crash_start=cfg["crash_start"],
            crash_end=cfg["crash_end"],
            active_from=cfg["active_from"],
        )
        rows = run_query(sql, f"multi_v3_{window_key}")
        df = pd.DataFrame(rows)

        if df.empty:
            print(f"  [WARN] No rows returned for {window_key}")
            continue

        df.to_csv(out_file, index=False)
        _summarize(df, cfg["label"])


def _summarize(df: pd.DataFrame, label: str) -> None:
    """Print summary stats for a multi-asset dataset."""
    n_users = df["user_addr"].nunique()
    n_rows = len(df)
    n_liq = df.drop_duplicates("user_addr")["was_liquidated"].sum()
    liq_rate = n_liq / n_users if n_users > 0 else 0

    # Asset distribution
    if "asset_address" in df.columns:
        asset_counts = df["asset_address"].value_counts()
        top_assets = []
        for addr, count in asset_counts.head(8).items():
            meta = ASSET_META.get(str(addr).lower(), {})
            sym = meta.get("symbol", str(addr)[:10])
            top_assets.append(f"{sym}({count})")

    print(f"\n  Saved. Summary for {label}:")
    print(f"    {n_users:,} unique multi-asset wallets ({n_rows:,} asset rows)")
    print(f"    {int(n_liq)} liquidated ({liq_rate:.1%})")
    avg_assets = df.groupby("user_addr")["asset_address"].nunique().mean()
    print(f"    Avg collateral assets per wallet: {avg_assets:.1f}")
    if top_assets:
        print(f"    Top collateral: {', '.join(top_assets)}")


if __name__ == "__main__":
    main()
