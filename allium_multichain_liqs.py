"""Fetch Aave V3 liquidation events across 5 EVM chains for Aug 1-10, 2024 via Allium.

Output:
  data/allium_multichain_liqs_raw.parquet  — all event rows across chains
  data/allium_multichain_liqs_summary.csv  — per-chain volume/asset-diversity summary
"""
import os, time, requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ["ALLIUM_API_KEY"]
BASE = "https://api.allium.so/api/v1/explorer"
H = {"X-API-Key": KEY, "Content-Type": "application/json"}

OUT = Path("data"); OUT.mkdir(exist_ok=True)

CHAINS = ["arbitrum", "optimism", "polygon", "avalanche", "base"]
START = "2024-08-01"
END   = "2024-08-11"  # exclusive
PAGE_SIZE = 1900  # stay under Allium's 2000-row per-query cap

SQL_TMPL = """
SELECT
    '{chain}'            AS chain,
    block_number,
    block_timestamp,
    transaction_hash,
    log_index,
    market_address,
    borrower_address,
    liquidator_address,
    token_address        AS collateral_address,
    token_symbol         AS collateral_symbol,
    token_decimals       AS collateral_decimals,
    amount               AS collateral_amount,
    usd_amount           AS collateral_usd,
    repay_token_address  AS debt_address,
    repay_token_symbol   AS debt_symbol,
    repay_amount         AS debt_amount,
    repay_usd_amount     AS debt_usd,
    unique_id
FROM {chain}.lending.liquidations
WHERE block_timestamp >= '{start}'
  AND block_timestamp <  '{end}'
  AND project = 'aave'
  AND protocol = 'aave_v3'
  AND (block_number, log_index) > ({cursor_block}, {cursor_log})
ORDER BY block_number, log_index
LIMIT {page_size}
"""

def run_query(sql: str, title: str, row_limit: int = 250000) -> list[dict]:
    r = requests.post(f"{BASE}/queries", headers=H,
                      json={"title": title, "config": {"sql": sql, "limit": row_limit}})
    r.raise_for_status()
    qid = r.json()["query_id"]
    print(f"  query_id={qid}")

    r = requests.post(f"{BASE}/queries/{qid}/run-async", headers=H,
                      json={"parameters": {}, "run_config": {"limit": row_limit}})
    r.raise_for_status()
    run_id = r.json()["run_id"]

    t0 = time.time()
    for _ in range(120):
        time.sleep(3)
        r = requests.get(f"{BASE}/query-runs/{run_id}", headers=H)
        r.raise_for_status()
        st = (r.json().get("status") or "").lower()
        if st == "success":
            break
        if st in ("failed", "error", "cancelled"):
            raise RuntimeError(f"{title} failed: {r.json()}")
    else:
        raise RuntimeError(f"{title} timeout")
    elapsed = time.time() - t0

    rows: list[dict] = []
    offset = 0
    page = 50000
    while True:
        r = requests.get(f"{BASE}/query-runs/{run_id}/results",
                         headers=H, params={"limit": page, "offset": offset})
        r.raise_for_status()
        batch = r.json().get("data") or []
        rows.extend(batch)
        if len(batch) < page:
            break
        offset += len(batch)
    print(f"  {len(rows):,} rows in {elapsed:.1f}s")
    return rows


def main():
    all_rows: list[dict] = []
    for chain in CHAINS:
        print(f"[{chain}]")
        chain_rows: list[dict] = []
        cursor_block = 0
        cursor_log = -1
        page_num = 0
        while True:
            page_num += 1
            sql = SQL_TMPL.format(chain=chain, start=START, end=END,
                                  cursor_block=cursor_block, cursor_log=cursor_log,
                                  page_size=PAGE_SIZE)
            rows = run_query(sql, f"aave_v3_liqs_{chain}_p{page_num}")
            if not rows:
                break
            chain_rows.extend(rows)
            last = rows[-1]
            cursor_block = int(last["block_number"])
            cursor_log = int(last["log_index"])
            if len(rows) < PAGE_SIZE:
                break
        print(f"  {chain} total: {len(chain_rows):,}")
        all_rows.extend(chain_rows)

    df = pd.DataFrame(all_rows)
    print(f"\nTotal: {len(df):,} rows across {len(CHAINS)} chains")

    # parquet needs uniform types — some numeric fields arrive as str or None
    raw_path = OUT / "allium_multichain_liqs_raw.parquet"
    df.to_parquet(raw_path, index=False)
    print(f"wrote {raw_path}")

    # summary per chain
    summary_rows = []
    for chain in CHAINS:
        c = df[df["chain"] == chain]
        if c.empty:
            summary_rows.append({"chain": chain, "n_events": 0})
            continue
        n_events = len(c)
        n_borrowers = c["borrower_address"].nunique()
        n_collateral_assets = c["collateral_symbol"].nunique()
        n_debt_assets = c["debt_symbol"].nunique()
        # proxy for multi-asset: borrowers hit on >=2 distinct (collateral, debt) pairs
        borrower_coll = c.groupby("borrower_address")["collateral_symbol"].nunique()
        borrower_debt = c.groupby("borrower_address")["debt_symbol"].nunique()
        n_multiasset_coll = (borrower_coll >= 2).sum()
        n_multiasset_debt = (borrower_debt >= 2).sum()
        total_usd = pd.to_numeric(c["collateral_usd"], errors="coerce").sum()
        summary_rows.append({
            "chain": chain,
            "n_events": n_events,
            "n_borrowers": n_borrowers,
            "n_collateral_assets": n_collateral_assets,
            "n_debt_assets": n_debt_assets,
            "borrowers_multi_coll": int(n_multiasset_coll),
            "borrowers_multi_debt": int(n_multiasset_debt),
            "total_collateral_usd": float(total_usd),
        })
    s = pd.DataFrame(summary_rows)
    s.to_csv(OUT / "allium_multichain_liqs_summary.csv", index=False)
    print(f"\n{s.to_string(index=False)}")


if __name__ == "__main__":
    main()
