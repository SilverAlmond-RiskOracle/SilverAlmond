"""Phase 1.5 Polygon Pilot — Step 1: discover candidate borrower population.

Pulls all distinct addresses (topic2 = onBehalfOf) that emitted a Supply or
Borrow event on the Aave V3 Polygon Pool in the `CANDIDATE_LOOKBACK_DAYS`
before the snapshot. This gives the pool of wallets that may hold active
positions at snapshot time — filtering to actually-active is done in step 2
via on-chain state reconstruction.

Writes:
  data/phase15_polygon_<window>_candidates.csv  (single column: borrower_lc)
"""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from phase15_config import (
    AAVE_V3_POOL,
    BORROW_TOPIC0,
    CANDIDATE_LOOKBACK_DAYS,
    SUPPLY_TOPIC0,
    WINDOWS,
)

load_dotenv()
ALLIUM_KEY = os.environ["ALLIUM_API_KEY"]
BASE = "https://api.allium.so/api/v1/explorer"
H = {"X-API-Key": ALLIUM_KEY, "Content-Type": "application/json"}

DATA = Path(__file__).parent / "data"


def run_allium(sql: str, title: str, poll_timeout_s: int = 600) -> list[dict]:
    r = requests.post(f"{BASE}/queries", headers=H,
                      json={"title": title, "config": {"sql": sql, "limit": 200000}})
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
            raise RuntimeError(f"Allium query failed: {s.get('error')}")
    else:
        raise TimeoutError(f"Allium query {run_id} did not finish in {poll_timeout_s}s")

    all_rows: list[dict] = []
    offset = 0
    page = 10000
    while True:
        r = requests.get(f"{BASE}/query-runs/{run_id}/results", headers=H,
                         params={"limit": page, "offset": offset})
        if r.status_code != 200:
            raise RuntimeError(f"results http {r.status_code}: {r.text[:200]}")
        rows = r.json().get("data", [])
        if not rows:
            break
        all_rows.extend(rows)
        if len(rows) < page:
            break
        offset += page
    return all_rows


def topic2_to_address(topic2: str) -> str:
    """Strip 12-byte left-pad from a 32-byte indexed-address topic."""
    return "0x" + topic2.lower().removeprefix("0x")[-40:]


def discover_candidates(window_name: str) -> Path:
    """Cursor-paginate DISTINCT topic2 by sorting ASC and using the last value
    as the cursor. Works around Allium's 2,000-row per-query result cap."""
    win = WINDOWS[window_name]
    snap = datetime.fromisoformat(win.snapshot_ts)
    start = (snap - timedelta(days=CANDIDATE_LOOKBACK_DAYS)).astimezone(timezone.utc)
    end = snap.astimezone(timezone.utc)
    start_sql = start.strftime("%Y-%m-%d %H:%M:%S")
    end_sql = end.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{window_name}] discovering candidates: {start_sql} → {end_sql}")

    cursor = ""  # lexicographic lower bound (empty string sorts before any hex value)
    all_borrowers: set[str] = set()
    page = 0
    while True:
        sql = f"""
SELECT DISTINCT topic2 AS borrower_topic
FROM polygon.decoded.logs
WHERE block_timestamp >= '{start_sql}'
  AND block_timestamp <  '{end_sql}'
  AND lower(address) = '{AAVE_V3_POOL}'
  AND topic0 IN ('{BORROW_TOPIC0}', '{SUPPLY_TOPIC0}')
  AND topic2 > '{cursor}'
ORDER BY topic2 ASC
"""
        rows = run_allium(sql, f"phase15_poly_cand_{window_name}_p{page}")
        if not rows:
            break
        page_borrowers = [r["borrower_topic"] for r in rows]
        new_set = {topic2_to_address(t) for t in page_borrowers}
        all_borrowers.update(new_set)
        print(f"[{window_name}] page {page}: +{len(rows):4d} rows → {len(all_borrowers):,} unique borrowers")
        # advance cursor to last topic2 of this page
        cursor = max(page_borrowers)
        page += 1
        if len(rows) < 2000:
            # last page
            break

    borrowers = sorted(all_borrowers)
    print(f"[{window_name}] unique borrower addresses: {len(borrowers):,}")

    out = DATA / f"phase15_polygon_{window_name}_candidates.csv"
    pd.DataFrame({"borrower_lc": borrowers}).to_csv(out, index=False)
    print(f"[{window_name}] wrote {out.name}")
    return out


def main() -> None:
    for name in WINDOWS:
        discover_candidates(name)


if __name__ == "__main__":
    main()
