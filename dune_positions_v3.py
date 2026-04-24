"""
Pull position-level LTV data from Dune for Aave V3 events.

Same approach as dune_positions.py but targeting the aave_v3_ethereum schema.
Key table name differences from V2:
  - LendingPool_evt_Deposit  → Pool_evt_Supply
  - LendingPool_evt_Borrow   → Pool_evt_Borrow   (same columns)
  - LendingPool_evt_Repay    → Pool_evt_Repay     (user = borrower whose debt was repaid)
  - LendingPool_evt_Withdraw → Pool_evt_Withdraw
  - LendingPool_evt_LiquidationCall → Pool_evt_LiquidationCall

Output CSVs (data/):
  aave_v3_{event}_positions.csv   — per-user LTV + outcome
  aave_v3_{event}_ltv_buckets.csv — empirical liq rates by LTV bucket
"""

import time
import pathlib
import requests
import pandas as pd

import os
from dotenv import load_dotenv
load_dotenv()
API_KEY = os.environ["DUNE_API_KEY"]
BASE    = "https://api.dune.com/api/v1"
HEADERS = {"X-Dune-API-Key": API_KEY, "Content-Type": "application/json"}
OUT     = pathlib.Path("data")
OUT.mkdir(exist_ok=True)

LTV_BOUNDS = [
    (0.00, 0.25, "0-25%"),
    (0.25, 0.35, "25-35%"),
    (0.35, 0.45, "35-45%"),
    (0.45, 0.55, "45-55%"),
    (0.55, 0.65, "55-65%"),
    (0.65, 0.75, "65-75%"),
    (0.75, 0.85, "75-85%"),
    (0.85, 2.00, "85%+"),
]

WINDOWS = {
    "aug_2024": {
        "label":       "Aug 2024 — Black Monday ETH -33% in 24h",
        "crash_start":  "2024-08-05",
        "crash_end":    "2024-08-20",
        "active_from":  "2024-02-05",
    },
    "mar_2023": {
        "label":       "Mar 2023 — USDC depeg stablecoin stress",
        "crash_start":  "2023-03-10",
        "crash_end":    "2023-03-20",
        "active_from":  "2022-09-10",
    },
}

# Aave V3 uses Pool_evt_Supply instead of LendingPool_evt_Deposit.
# Column names are otherwise the same as V2.
POSITIONS_SQL = """
WITH
-- ── 1. Net debt per user per asset ─────────────────────────────────────────
borrows AS (
    SELECT
        b."onBehalfOf"                                               AS user_addr,
        b."reserve"                                                  AS asset,
        SUM(CAST(b."amount" AS DOUBLE)
            / POWER(10, COALESCE(t.decimals, 18)))                   AS borrow_tokens
    FROM aave_v3_ethereum.Pool_evt_Borrow b
    LEFT JOIN tokens.erc20 t
           ON t.contract_address = b."reserve" AND t.blockchain = 'ethereum'
    WHERE b.evt_block_time < TIMESTAMP '{crash_start}'
    GROUP BY 1, 2
),
repays AS (
    SELECT
        r."user"                                                     AS user_addr,
        r."reserve"                                                  AS asset,
        SUM(CAST(r."amount" AS DOUBLE)
            / POWER(10, COALESCE(t.decimals, 18)))                   AS repay_tokens
    FROM aave_v3_ethereum.Pool_evt_Repay r
    LEFT JOIN tokens.erc20 t
           ON t.contract_address = r."reserve" AND t.blockchain = 'ethereum'
    WHERE r.evt_block_time < TIMESTAMP '{crash_start}'
    GROUP BY 1, 2
),
net_debt_tokens AS (
    SELECT
        COALESCE(b.user_addr, r.user_addr)    AS user_addr,
        COALESCE(b.asset, r.asset)            AS asset,
        COALESCE(b.borrow_tokens, 0)
            - COALESCE(r.repay_tokens, 0)     AS net_tokens
    FROM borrows b
    FULL OUTER JOIN repays r
        ON b.user_addr = r.user_addr AND b.asset = r.asset
),

-- ── 2. Net collateral per user per asset ────────────────────────────────────
-- V3: Supply event instead of Deposit
deposits AS (
    SELECT
        d."user"                                                     AS user_addr,
        d."reserve"                                                  AS asset,
        SUM(CAST(d."amount" AS DOUBLE)
            / POWER(10, COALESCE(t.decimals, 18)))                   AS deposit_tokens
    FROM aave_v3_ethereum.Pool_evt_Supply d
    LEFT JOIN tokens.erc20 t
           ON t.contract_address = d."reserve" AND t.blockchain = 'ethereum'
    WHERE d.evt_block_time < TIMESTAMP '{crash_start}'
    GROUP BY 1, 2
),
withdraws AS (
    SELECT
        w."user"                                                     AS user_addr,
        w."reserve"                                                  AS asset,
        SUM(CAST(w."amount" AS DOUBLE)
            / POWER(10, COALESCE(t.decimals, 18)))                   AS withdraw_tokens
    FROM aave_v3_ethereum.Pool_evt_Withdraw w
    LEFT JOIN tokens.erc20 t
           ON t.contract_address = w."reserve" AND t.blockchain = 'ethereum'
    WHERE w.evt_block_time < TIMESTAMP '{crash_start}'
    GROUP BY 1, 2
),
net_col_tokens AS (
    SELECT
        COALESCE(d.user_addr, w.user_addr)    AS user_addr,
        COALESCE(d.asset, w.asset)            AS asset,
        COALESCE(d.deposit_tokens, 0)
            - COALESCE(w.withdraw_tokens, 0)  AS net_tokens
    FROM deposits d
    FULL OUTER JOIN withdraws w
        ON d.user_addr = w.user_addr AND d.asset = w.asset
),

-- ── 3. Token prices at crash start (first 60 min window) ────────────────────
prices AS (
    SELECT
        contract_address,
        AVG(price) AS price_usd
    FROM prices.usd
    WHERE blockchain = 'ethereum'
      AND minute >= TIMESTAMP '{crash_start}'
      AND minute <  TIMESTAMP '{crash_start} 01:00:00'
    GROUP BY 1
),

-- ── 4. USD values per user ───────────────────────────────────────────────────
debt_usd AS (
    SELECT
        nd.user_addr,
        SUM(nd.net_tokens * COALESCE(p.price_usd, 0)) AS total_debt_usd
    FROM net_debt_tokens nd
    LEFT JOIN prices p ON p.contract_address = nd.asset
    WHERE nd.net_tokens > 0
    GROUP BY 1
),
col_usd AS (
    SELECT
        nc.user_addr,
        SUM(nc.net_tokens * COALESCE(p.price_usd, 0)) AS total_col_usd
    FROM net_col_tokens nc
    LEFT JOIN prices p ON p.contract_address = nc.asset
    WHERE nc.net_tokens > 0
    GROUP BY 1
),

-- ── 5. Filter to active users (had an event after {active_from}) ─────────────
active_users AS (
    SELECT DISTINCT "onBehalfOf" AS user_addr
    FROM aave_v3_ethereum.Pool_evt_Borrow
    WHERE evt_block_time >= TIMESTAMP '{active_from}'
      AND evt_block_time <  TIMESTAMP '{crash_start}'
    UNION
    SELECT DISTINCT "user" AS user_addr
    FROM aave_v3_ethereum.Pool_evt_Supply
    WHERE evt_block_time >= TIMESTAMP '{active_from}'
      AND evt_block_time <  TIMESTAMP '{crash_start}'
),

-- ── 6. Combine and compute LTV ───────────────────────────────────────────────
user_ltv AS (
    SELECT
        d.user_addr,
        d.total_debt_usd,
        c.total_col_usd,
        d.total_debt_usd / c.total_col_usd   AS ltv
    FROM debt_usd d
    JOIN col_usd c      ON d.user_addr = c.user_addr
    JOIN active_users a ON d.user_addr = a.user_addr
    WHERE d.total_debt_usd  >= 100
      AND c.total_col_usd   >= 100
      AND d.total_debt_usd / c.total_col_usd BETWEEN 0.01 AND 1.50
),

-- ── 7. Liquidation outcomes during crash window ───────────────────────────────
liquidated AS (
    SELECT DISTINCT "user" AS user_addr
    FROM aave_v3_ethereum.Pool_evt_LiquidationCall
    WHERE evt_block_time >= TIMESTAMP '{crash_start}'
      AND evt_block_time <  TIMESTAMP '{crash_end}'
)

-- ── 8. Final per-user result ──────────────────────────────────────────────────
SELECT
    u.user_addr,
    ROUND(u.ltv,           4)  AS ltv,
    ROUND(u.total_debt_usd, 2) AS debt_usd,
    ROUND(u.total_col_usd,  2) AS collateral_usd,
    CASE WHEN l.user_addr IS NOT NULL THEN 1 ELSE 0 END AS was_liquidated
FROM user_ltv u
LEFT JOIN liquidated l ON u.user_addr = l.user_addr
ORDER BY u.ltv DESC
"""


def run_query(sql: str, label: str, timeout_polls: int = 180) -> list:
    print(f"  [{label}] Creating query...")
    r = requests.post(f"{BASE}/query", headers=HEADERS,
                      json={"name": label, "query_sql": sql, "is_private": False})
    r.raise_for_status()
    qid = r.json()["query_id"]

    print(f"  [{label}] Executing (query_id={qid})...")
    r = requests.post(f"{BASE}/query/{qid}/execute", headers=HEADERS,
                      json={"performance": "medium"})
    r.raise_for_status()
    eid = r.json()["execution_id"]

    for i in range(timeout_polls):
        time.sleep(10)
        r  = requests.get(f"{BASE}/execution/{eid}/status", headers=HEADERS)
        st = r.json()["state"]
        print(f"  [{label}] {st}  ({(i+1)*10}s elapsed)", end="\r")
        if st == "QUERY_STATE_COMPLETED":
            print()
            break
        if "FAILED" in st or "CANCELLED" in st:
            raise RuntimeError(f"{label}: {r.json()}")
    else:
        raise TimeoutError(f"{label}: timed out after {timeout_polls*10}s")

    rows, offset = [], 0
    while True:
        r = requests.get(f"{BASE}/execution/{eid}/results", headers=HEADERS,
                         params={"limit": 10_000, "offset": offset})
        r.raise_for_status()
        batch = r.json()["result"]["rows"]
        rows.extend(batch)
        if len(batch) < 10_000:
            break
        offset += 10_000

    print(f"  [{label}] Done — {len(rows):,} rows")
    return rows


def main():
    for window_key, cfg in WINDOWS.items():
        out_file_check = OUT / f"aave_v3_{window_key}_positions.csv"
        if out_file_check.exists():
            print(f"\n[SKIP] {window_key} — {out_file_check} already exists")
            continue

        print(f"\n{'='*65}")
        print(f"  {cfg['label']}")
        print(f"  Crash window: {cfg['crash_start']} → {cfg['crash_end']}")
        print(f"  Active since: {cfg['active_from']}")
        print(f"{'='*65}\n")

        sql   = POSITIONS_SQL.format(
            crash_start = cfg["crash_start"],
            crash_end   = cfg["crash_end"],
            active_from = cfg["active_from"],
        )
        label    = f"aave_v3_{window_key}_positions"
        out_file = OUT / f"aave_v3_{window_key}_positions.csv"

        rows = run_query(sql, label)
        df   = pd.DataFrame(rows)

        if df.empty:
            print(f"  [WARN] No rows returned for {window_key}")
            continue

        df.to_csv(out_file, index=False)
        print(f"  Saved → {out_file}  ({len(df):,} positions)")

        df["ltv"]           = pd.to_numeric(df["ltv"],           errors="coerce")
        df["was_liquidated"] = pd.to_numeric(df["was_liquidated"], errors="coerce")
        df = df.dropna(subset=["ltv", "was_liquidated"])

        rows_summary = []
        for lo, hi, label_b in LTV_BOUNDS:
            mask   = (df["ltv"] >= lo) & (df["ltv"] < hi)
            subset = df[mask]
            if len(subset) == 0:
                continue
            rows_summary.append({
                "ltv_bucket":   label_b,
                "ltv_lo":       lo,
                "ltv_hi":       hi,
                "n_positions":  len(subset),
                "n_liquidated": int(subset["was_liquidated"].sum()),
                "liq_rate":     round(subset["was_liquidated"].mean(), 4),
                "avg_ltv":      round(subset["ltv"].mean(), 4),
                "median_ltv":   round(subset["ltv"].median(), 4),
                "avg_debt_usd": round(pd.to_numeric(subset["debt_usd"],
                                      errors="coerce").mean(), 2),
            })

        df_summary = pd.DataFrame(rows_summary)
        bucket_file = OUT / f"aave_v3_{window_key}_ltv_buckets.csv"
        df_summary.to_csv(bucket_file, index=False)
        print(f"  Saved → {bucket_file}")

        total_pos = df_summary["n_positions"].sum()
        total_liq = df_summary["n_liquidated"].sum()
        print(f"\n  LTV Bucket Summary — {cfg['label']}")
        print(f"  {'Bucket':>8}  {'N pos':>7}  {'N liq':>6}  {'Liq rate':>9}  {'Avg LTV':>8}")
        print("  " + "-" * 48)
        for _, row in df_summary.iterrows():
            print(f"  {row['ltv_bucket']:>8}  {row['n_positions']:>7,}  "
                  f"{row['n_liquidated']:>6,}  {row['liq_rate']:>9.1%}  "
                  f"{row['avg_ltv']:>8.1%}")
        print(f"  {'TOTAL':>8}  {total_pos:>7,}  {total_liq:>6,}  "
              f"{total_liq/total_pos:>9.1%}")


if __name__ == "__main__":
    main()
