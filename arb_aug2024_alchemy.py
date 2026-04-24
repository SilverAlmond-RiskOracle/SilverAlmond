"""
arb_aug2024_alchemy.py — Path A via Alchemy RPC.

Direct-from-chain reconstruction of Aave V3 Arbitrum borrower portfolios at the
block BEFORE each Aug 2024 liquidation. Uses AaveProtocolDataProvider at a
historical block, so state is exact (no truncation / no event-reconstruction
bias — the only remaining biases are static LT and oracle-price rounding).

Flow:
  1. Binary-search Arbitrum blocks for Aug 1 / Aug 11 2024 UTC.
  2. eth_getLogs on Pool for the LiquidationCall topic in chunks.
  3. Dedupe to first liquidation per borrower.
  4. Pool.getReservesList() once (assume reserve set stable within the window).
  5. For each (borrower, reserve): AaveProtocolDataProvider.getUserReserveData
     @ liq_block-1, batched 100 requests per JSON-RPC call.
  6. AaveOracle.getAssetsPrices(reserves) @ liq_block-1, one call per liq.
  7. Post-process: compute weights, LT-weighted collateral, HF; filter
     multi-asset + HF band; write CSVs; sanity report.

Output:
  data/clean_arb_aug2024_alchemy_assets.csv    — one row per (borrower, asset, side)
  data/clean_arb_aug2024_alchemy_positions.csv — one row per liquidation
"""

from __future__ import annotations

import os
import pathlib
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from eth_abi import decode, encode
from eth_utils import keccak, to_checksum_address

load_dotenv()
API_KEY = os.environ["ALCHEMY_ARB_KEY"]
# Split endpoints: official RPC for eth_getLogs (permissive block range, no CU cost),
# Alchemy for archive eth_call (reliable, fast, free-tier archive access).
RPC_LOGS = "https://arb1.arbitrum.io/rpc"
RPC_CALL = f"https://arb-mainnet.g.alchemy.com/v2/{API_KEY}"
OUT = pathlib.Path("data")
OUT.mkdir(exist_ok=True)

# ── Aave V3 Arbitrum addresses (well-known, verified against aave docs) ─────
POOL = "0x794a61358D6845594F94dc1DB02A252b5b4814aD"
DATA_PROVIDER = "0x69FA688f1Dc47d4B5d8029D5a35FB7a548310654"  # AaveProtocolDataProvider
ORACLE = "0xb56c2F0B653B2e0b10C9b928C8580Ac5Df02C7C7"

# Time window (UTC)
CRASH_START_TS = 1722470400  # 2024-08-01 00:00:00 UTC
CRASH_END_TS = 1723334400  # 2024-08-11 00:00:00 UTC

# Function selectors
SEL_GET_RESERVES_LIST = "0xd1946dbc"  # Pool.getReservesList()
SEL_GET_USER_RESERVE = "0x28dd2d01"  # DataProvider.getUserReserveData(address,address)
SEL_GET_ASSETS_PRICES = "0xb3596f07"  # Oracle.getAssetsPrices(address[])
SEL_GET_ASSET_PRICE = "0x" + keccak(text="getAssetPrice(address)")[:4].hex()  # Oracle.getAssetPrice(address)

# LiquidationCall(address,address,address,uint256,uint256,address,bool)
LIQ_TOPIC = "0x" + keccak(text="LiquidationCall(address,address,address,uint256,uint256,address,bool)").hex()

# Oracle returns price in BASE_CURRENCY (USD, 8 decimals for Aave V3)
ORACLE_PRICE_DECIMALS = 8

# Static asset metadata (LT is V3 governance parameters, approximate).
ASSET_META_ARB: dict[str, dict[str, Any]] = {
    "0x82af49447d8a07e3bd95bd0d56f35241523fbab1": {"symbol": "WETH", "lt": 0.825, "vol_bucket": "major", "vol": 0.60},
    "0x2f2a2543b76a4166549f7aab2e75bef0aefc5b0f": {"symbol": "WBTC", "lt": 0.780, "vol_bucket": "major", "vol": 0.50},
    "0x5979d7b546e38e414f7e9822514be443a4800529": {"symbol": "wstETH", "lt": 0.795, "vol_bucket": "major", "vol": 0.60},
    "0xec70dcb4a1efa46b8f2d97c310c9c4790ba5ffa8": {"symbol": "rETH", "lt": 0.795, "vol_bucket": "major", "vol": 0.60},
    "0xaf88d065e77c8cc2239327c5edb3a432268e5831": {"symbol": "USDC", "lt": 0.850, "vol_bucket": "stable", "vol": 0.15},
    "0xff970a61a04b1ca14834a43f5de4533ebddb5cc8": {
        "symbol": "USDC.e",
        "lt": 0.850,
        "vol_bucket": "stable",
        "vol": 0.15,
    },
    "0xfd086bc7cd5c481dcc9c85ebe478a1c0b69fcbb9": {"symbol": "USDT", "lt": 0.780, "vol_bucket": "stable", "vol": 0.15},
    "0xda10009cbd5d07dd0cecc66161fc93d7c9000da1": {"symbol": "DAI", "lt": 0.800, "vol_bucket": "stable", "vol": 0.15},
    "0xf97f4df75117a78c1a5a0dbb814af92458539fb4": {
        "symbol": "LINK",
        "lt": 0.750,
        "vol_bucket": "long_tail",
        "vol": 1.00,
    },
    "0xba5ddd1f9d7f570dc94a51479a000e3bce967196": {
        "symbol": "AAVE",
        "lt": 0.660,
        "vol_bucket": "long_tail",
        "vol": 1.00,
    },
    "0x912ce59144191c1204e64559fe8253a0e49e6548": {
        "symbol": "ARB",
        "lt": 0.530,
        "vol_bucket": "long_tail",
        "vol": 1.00,
    },
    "0x17fc002b466eec40dae837fc4be5c67993ddbd6f": {"symbol": "FRAX", "lt": 0.700, "vol_bucket": "stable", "vol": 0.15},
    "0x93b346b6bc2548da6a1e7d98e9a421b42541425b": {"symbol": "LUSD", "lt": 0.700, "vol_bucket": "stable", "vol": 0.15},
    "0x3f56e0c36d275367b8c502090edf38289b3dea0d": {"symbol": "MAI", "lt": 0.700, "vol_bucket": "stable", "vol": 0.15},
    "0xd22a58f79e9481d1a88e00c343885a588b34b68b": {"symbol": "EURS", "lt": 0.700, "vol_bucket": "stable", "vol": 0.15},
    "0x35751007a407ca6feffe80b3cb397736d2cf4dbe": {"symbol": "weETH", "lt": 0.720, "vol_bucket": "major", "vol": 0.60},
    "0x7dff72693f6a4149b17e7c6314655f6a9f7c8b33": {
        "symbol": "GHO",
        "lt": 0.000,
        "vol_bucket": "stable",
        "vol": 0.15,
    },  # borrow-only on Aave
    "0x2416092f143378750bb29b79ed961ab195cceea5": {"symbol": "ezETH", "lt": 0.720, "vol_bucket": "major", "vol": 0.60},
    "0x4186bfc76e2e237523cbc30fd220fe055156b41f": {"symbol": "rsETH", "lt": 0.720, "vol_bucket": "major", "vol": 0.60},
    "0x6c84a8f1c29108f47a79964b5fe888d4f4d0de40": {"symbol": "tBTC", "lt": 0.750, "vol_bucket": "major", "vol": 0.50},
}

DEFAULT_DECIMALS = 18
DECIMAL_OVERRIDES = {
    "0x2f2a2543b76a4166549f7aab2e75bef0aefc5b0f": 8,  # WBTC
    "0x6c84a8f1c29108f47a79964b5fe888d4f4d0de40": 18,  # tBTC (18 on Arb)
    "0xaf88d065e77c8cc2239327c5edb3a432268e5831": 6,  # USDC
    "0xff970a61a04b1ca14834a43f5de4533ebddb5cc8": 6,  # USDC.e
    "0xfd086bc7cd5c481dcc9c85ebe478a1c0b69fcbb9": 6,  # USDT
    "0xd22a58f79e9481d1a88e00c343885a588b34b68b": 2,  # EURS
}


# ── JSON-RPC plumbing ────────────────────────────────────────────────────────
_session = requests.Session()
_req_id = 0


def _next_id() -> int:
    global _req_id
    _req_id += 1
    return _req_id


def rpc(method: str, params: list[Any], endpoint: str = RPC_CALL) -> Any:
    r = _session.post(
        endpoint,
        json={"jsonrpc": "2.0", "id": _next_id(), "method": method, "params": params},
        timeout=120,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"{method} HTTP {r.status_code}: {r.text[:500]}")
    data = r.json()
    if "error" in data:
        raise RuntimeError(f"{method} error: {data['error']}")
    return data["result"]


def rpc_batch(
    calls: list[tuple[str, list[Any]]],
    chunk_size: int = 25,
    endpoint: str = RPC_CALL,
    pace_seconds: float = 0.0,
    allow_revert: bool = False,
) -> list[Any]:
    """Batched JSON-RPC with per-item 429 retry.

    Alchemy can return a 200 batch whose individual items carry code=429 when
    compute-units-per-second is exceeded. We treat those as retryable with
    exponential backoff, per-item, rather than failing the whole batch.
    """
    results: list[Any | None] = [None] * len(calls)
    pending: list[int] = list(range(len(calls)))  # indices still needing a successful result
    retry_round = 0
    t_start = time.time()

    while pending:
        # Divide current pending into chunks.
        chunk_count = 0
        next_pending: list[int] = []
        for start in range(0, len(pending), chunk_size):
            chunk_idxs = pending[start : start + chunk_size]
            payload = [
                {"jsonrpc": "2.0", "id": idx, "method": calls[idx][0], "params": calls[idx][1]} for idx in chunk_idxs
            ]
            for attempt in range(5):
                try:
                    r = _session.post(endpoint, json=payload, timeout=120)
                    if r.status_code == 429:
                        raise requests.exceptions.RequestException("transport 429")
                    r.raise_for_status()
                    break
                except requests.exceptions.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(1.5 * (2**attempt))
            out = r.json()
            retryable_markers = (
                "capacity",
                "stale",
                "timeout",
                "too many requests",
                "execution timeout",
                "rate limit",
                "layer",
            )
            for item in out:
                idx = item["id"]
                if "error" in item:
                    err = item["error"]
                    code = err.get("code")
                    msg = str(err).lower()
                    if code == 429 or any(m in msg for m in retryable_markers):
                        next_pending.append(idx)  # retry later
                        continue
                    if allow_revert and ("revert" in msg or code == 3):
                        results[idx] = None  # sentinel: call reverted, leave as None
                        continue
                    raise RuntimeError(f"batch item {idx} error: {err}")
                results[idx] = item["result"]
            chunk_count += 1
            if pace_seconds > 0:
                time.sleep(pace_seconds)

        if next_pending:
            retry_round += 1
            if retry_round > 15:
                raise RuntimeError(f"rpc_batch: {len(next_pending):,} calls still failing after 15 retry rounds")
            backoff = min(2.0 * (2**retry_round), 30.0)
            print(
                f"    [retry round {retry_round}] {len(next_pending):,}/{len(calls):,} "
                f"need retry, sleeping {backoff:.1f}s"
            )
            time.sleep(backoff)
            pending = next_pending
        else:
            pending = []

        elapsed = time.time() - t_start
        done = sum(1 for r_ in results if r_ is not None)
        print(f"    progress: {done:,}/{len(calls):,}  elapsed={elapsed:.1f}s")

    return results  # type: ignore[return-value]


# ── Block-timestamp helpers ──────────────────────────────────────────────────
def block_timestamp(block_number: int) -> int:
    b = rpc("eth_getBlockByNumber", [hex(block_number), False])
    return int(b["timestamp"], 16)


def find_block_at_timestamp(target_ts: int, lo: int, hi: int) -> int:
    """Binary search for the smallest block with timestamp >= target_ts."""
    while lo < hi:
        mid = (lo + hi) // 2
        ts = block_timestamp(mid)
        if ts < target_ts:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ── LiquidationCall log fetch ────────────────────────────────────────────────
def fetch_liq_logs(from_block: int, to_block: int, chunk: int = 2_000_000) -> list[dict[str, Any]]:
    """Fetch LiquidationCall logs via official Arbitrum RPC (permissive range)."""
    logs: list[dict[str, Any]] = []
    cur = from_block
    while cur <= to_block:
        end = min(cur + chunk - 1, to_block)
        print(f"  eth_getLogs {cur:,}..{end:,} (via {RPC_LOGS})")
        batch = rpc(
            "eth_getLogs",
            [
                {
                    "fromBlock": hex(cur),
                    "toBlock": hex(end),
                    "address": POOL,
                    "topics": [LIQ_TOPIC],
                }
            ],
            endpoint=RPC_LOGS,
        )
        logs.extend(batch)
        cur = end + 1
    print(f"  → {len(logs):,} LiquidationCall logs")
    return logs


def parse_liq_log(log: dict[str, Any]) -> dict[str, Any]:
    # Topics: [sig, collateralAsset, debtAsset, user]; data: (debtToCover, liquidatedCollateralAmount, liquidator, receiveAToken)
    topics = log["topics"]
    borrower = "0x" + topics[3][-40:]
    collateral_asset = "0x" + topics[1][-40:]
    debt_asset = "0x" + topics[2][-40:]
    data = bytes.fromhex(log["data"][2:])
    debt_to_cover, liq_coll_amount, liquidator, receive_atoken = decode(["uint256", "uint256", "address", "bool"], data)
    return {
        "tx_hash": log["transactionHash"],
        "liq_block": int(log["blockNumber"], 16),
        "log_index": int(log["logIndex"], 16),
        "borrower": borrower.lower(),
        "collateral_asset": collateral_asset.lower(),
        "debt_asset": debt_asset.lower(),
        "debt_to_cover": debt_to_cover,
        "liquidated_collateral_amount": liq_coll_amount,
        "liquidator": liquidator.lower(),
        "receive_atoken": receive_atoken,
    }


# ── Aave contract reads ──────────────────────────────────────────────────────
def get_reserves_list(at_block: int) -> list[str]:
    hex_data = rpc("eth_call", [{"to": POOL, "data": SEL_GET_RESERVES_LIST}, hex(at_block)])
    (reserves,) = decode(["address[]"], bytes.fromhex(hex_data[2:]))
    return [a.lower() for a in reserves]


def encode_get_user_reserve(asset: str, user: str) -> str:
    payload = encode(["address", "address"], [to_checksum_address(asset), to_checksum_address(user)])
    return SEL_GET_USER_RESERVE + payload.hex()


def decode_user_reserve(hex_data: str) -> tuple[int, int, int]:
    """Returns (atoken_balance, stable_debt, variable_debt) as raw integers."""
    b = bytes.fromhex(hex_data[2:])
    atk, sd, vd, *_ = decode(
        ["uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint40", "bool"],
        b,
    )
    return atk, sd, vd


def encode_get_assets_prices(assets: Sequence[str]) -> str:
    payload = encode(["address[]"], [[to_checksum_address(a) for a in assets]])
    return SEL_GET_ASSETS_PRICES + payload.hex()


def decode_assets_prices(hex_data: str) -> list[int]:
    (prices,) = decode(["uint256[]"], bytes.fromhex(hex_data[2:]))
    return list(prices)


def encode_get_asset_price(asset: str) -> str:
    payload = encode(["address"], [to_checksum_address(asset)])
    return SEL_GET_ASSET_PRICE + payload.hex()


# ── Main pipeline ────────────────────────────────────────────────────────────
def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    # 1. Latest block for binary-search upper bound
    latest_hex = rpc("eth_blockNumber", [])
    latest = int(latest_hex, 16)
    print(f"[1] latest Arbitrum block: {latest:,}")

    print(f"[2] searching for start block @ ts={CRASH_START_TS} (2024-08-01)...")
    start_block = find_block_at_timestamp(CRASH_START_TS, 100_000_000, latest)
    print(f"    start_block = {start_block:,}")

    print(f"[3] searching for end block @ ts={CRASH_END_TS} (2024-08-11)...")
    end_block = find_block_at_timestamp(CRASH_END_TS, start_block, latest)
    print(f"    end_block   = {end_block:,}  (span {end_block - start_block:,} blocks)")

    # 2. Fetch liquidation logs
    print("[4] fetching LiquidationCall logs...")
    logs = fetch_liq_logs(start_block, end_block - 1)
    if not logs:
        return pd.DataFrame(), pd.DataFrame()

    liqs = pd.DataFrame([parse_liq_log(lg) for lg in logs])
    # Dedupe: first liquidation per borrower
    liqs_first = liqs.sort_values(["borrower", "liq_block", "log_index"]).drop_duplicates("borrower", keep="first")
    print(f"    {len(liqs):,} total liquidation events → {len(liqs_first):,} unique borrowers")

    # Attach block timestamps (one call per unique liq_block)
    unique_blocks = sorted(liqs_first["liq_block"].unique())
    print(f"    fetching timestamps for {len(unique_blocks):,} unique liq blocks...")
    ts_calls = [("eth_getBlockByNumber", [hex(b), False]) for b in unique_blocks]
    ts_results = rpc_batch(ts_calls, chunk_size=20, pace_seconds=0.4)
    block_ts = {b: int(r["timestamp"], 16) for b, r in zip(unique_blocks, ts_results, strict=True)}
    liqs_first["liq_ts"] = liqs_first["liq_block"].map(block_ts)
    liqs_first["liq_time"] = pd.to_datetime(liqs_first["liq_ts"], unit="s", utc=True)

    # 3. Reserves list
    reserves = get_reserves_list(end_block)
    print(
        f"[5] {len(reserves)} reserves in Pool: {', '.join(ASSET_META_ARB.get(r, {}).get('symbol', r[:8]) for r in reserves)}"
    )

    # 4. getUserReserveData per (borrower, reserve) at liq_block - 1
    state_cache = OUT / "_cache_alchemy_state.parquet"
    if state_cache.exists():
        state_df = pd.read_parquet(state_cache)
        print(f"[6] [cache] loaded {len(state_df):,} state rows from {state_cache}")
    else:
        print(f"[6] fetching user state @ liq_block-1 for {len(liqs_first)} borrowers × {len(reserves)} reserves...")
        calls: list[tuple[str, list[Any]]] = []
        call_meta: list[tuple[str, int, str]] = []  # (borrower, liq_block, asset)
        for _, row in liqs_first.iterrows():
            state_block = int(row["liq_block"]) - 1
            for asset in reserves:
                calls.append(
                    (
                        "eth_call",
                        [
                            {"to": DATA_PROVIDER, "data": encode_get_user_reserve(asset, row["borrower"])},
                            hex(state_block),
                        ],
                    )
                )
                call_meta.append((row["borrower"], int(row["liq_block"]), asset))

        print(f"    → {len(calls):,} eth_call requests (batched 20/call, paced)...")
        t0 = time.time()
        results = rpc_batch(calls, chunk_size=20, pace_seconds=0.4)
        print(f"    → done in {time.time() - t0:.1f}s")

        state_rows = []
        for (borrower, liq_block, asset), hex_data in zip(call_meta, results, strict=True):
            atk, sd, vd = decode_user_reserve(hex_data)
            if atk == 0 and sd == 0 and vd == 0:
                continue
            state_rows.append(
                {
                    "borrower": borrower,
                    "liq_block": liq_block,
                    "asset": asset,
                    "atoken_raw": str(atk),
                    "stable_debt_raw": str(sd),
                    "variable_debt_raw": str(vd),
                }
            )
        state_df = pd.DataFrame(state_rows)
        print(f"    {len(state_df):,} non-zero (borrower, asset) positions")
        state_df.to_parquet(state_cache)
        # Cast uint256 columns to string so pyarrow can serialise.
        liqs_cache = liqs_first.copy()
        for c in ("debt_to_cover", "liquidated_collateral_amount"):
            if c in liqs_cache.columns:
                liqs_cache[c] = liqs_cache[c].astype(str)
        liqs_cache.to_parquet(OUT / "_cache_alchemy_liqs.parquet")
        print(f"    [cache] state → {state_cache}")

    # 5. Prices per unique (liq_block, asset) appearing in state_df — singular
    # getAssetPrice to avoid whole-batch revert if one reserve has no feed.
    pairs = state_df[["liq_block", "asset"]].drop_duplicates().reset_index(drop=True)
    print(f"[7] fetching oracle prices for {len(pairs):,} unique (liq_block, asset) pairs...")
    price_calls = []
    for _, row in pairs.iterrows():
        state_block = int(row["liq_block"]) - 1
        price_calls.append(
            (
                "eth_call",
                [{"to": ORACLE, "data": encode_get_asset_price(row["asset"])}, hex(state_block)],
            )
        )

    t0 = time.time()
    price_results = rpc_batch(price_calls, chunk_size=20, pace_seconds=0.4, allow_revert=True)
    print(f"    → done in {time.time() - t0:.1f}s")

    price_rows = []
    for (_, row), hex_data in zip(pairs.iterrows(), price_results, strict=True):
        price_raw = 0 if hex_data is None else int(hex_data, 16)
        price_rows.append(
            {
                "liq_block": int(row["liq_block"]),
                "asset": row["asset"],
                "price_raw": str(price_raw),
            }
        )
    price_df = pd.DataFrame(price_rows)
    price_df.to_parquet(OUT / "_cache_alchemy_prices.parquet")
    print(f"    [cache] prices → {OUT / '_cache_alchemy_prices.parquet'}")

    # 6. Join state + prices + metadata; compute USD values
    df = state_df.merge(price_df, on=["liq_block", "asset"], how="left")
    df["symbol"] = df["asset"].map(lambda a: ASSET_META_ARB.get(a, {}).get("symbol", a[:10]))
    df["lt"] = df["asset"].map(lambda a: ASSET_META_ARB.get(a, {}).get("lt", 0.70))
    df["vol_bucket"] = df["asset"].map(lambda a: ASSET_META_ARB.get(a, {}).get("vol_bucket", "long_tail"))
    df["vol"] = df["asset"].map(lambda a: ASSET_META_ARB.get(a, {}).get("vol", 1.00))
    df["decimals"] = df["asset"].map(lambda a: DECIMAL_OVERRIDES.get(a, DEFAULT_DECIMALS))

    df["price_usd"] = df["price_raw"].astype(float) / (10**ORACLE_PRICE_DECIMALS)
    df["atoken_tokens"] = df["atoken_raw"].astype(float) / (10.0 ** df["decimals"])
    df["debt_tokens"] = (df["stable_debt_raw"].astype(float) + df["variable_debt_raw"].astype(float)) / (
        10.0 ** df["decimals"]
    )

    # Emit rows per side (c / d)
    col_df = df[df["atoken_tokens"] > 0].copy()
    col_df["balance_tokens"] = col_df["atoken_tokens"]
    col_df["usd_value"] = col_df["atoken_tokens"] * col_df["price_usd"]
    col_df["side"] = "c"

    debt_df = df[df["debt_tokens"] > 0].copy()
    debt_df["balance_tokens"] = debt_df["debt_tokens"]
    debt_df["usd_value"] = debt_df["debt_tokens"] * debt_df["price_usd"]
    debt_df["side"] = "d"

    cols = [
        "borrower",
        "liq_block",
        "asset",
        "symbol",
        "lt",
        "vol_bucket",
        "vol",
        "balance_tokens",
        "price_usd",
        "usd_value",
        "side",
    ]
    df_raw = pd.concat([col_df[cols], debt_df[cols]], ignore_index=True)

    # Attach tx_hash + liq_time
    liqs_first["liq_block"] = liqs_first["liq_block"].astype(int)
    df_raw = df_raw.merge(
        liqs_first[["borrower", "tx_hash", "liq_block", "liq_time"]].drop_duplicates("borrower"),
        on=["borrower", "liq_block"],
        how="left",
    )

    # 7. Position-level aggregation + filter
    col = df_raw[df_raw["side"] == "c"].copy()
    debt = df_raw[df_raw["side"] == "d"].copy()

    col_totals = col.groupby("tx_hash", as_index=False).agg(total_col_usd=("usd_value", "sum"))
    col = col.merge(col_totals, on="tx_hash")
    col["weight"] = col["usd_value"] / col["total_col_usd"].where(col["total_col_usd"] > 0, np.nan)
    col["weighted_lt_contribution_usd"] = col["usd_value"] * col["lt"]

    debt_totals = debt.groupby("tx_hash", as_index=False).agg(total_debt_usd=("usd_value", "sum"))

    pos = (
        col.groupby("tx_hash", as_index=False)
        .agg(
            borrower=("borrower", "first"),
            liq_block=("liq_block", "first"),
            liq_time=("liq_time", "first"),
            total_col_usd=("total_col_usd", "first"),
            weighted_collateral_usd=("weighted_lt_contribution_usd", "sum"),
            n_col_assets=("asset", "nunique"),
            clean_multi_asset_count=("weight", lambda w: int((w > 0.05).sum())),
            max_asset_share=("weight", "max"),
            herfindahl=("weight", lambda w: float((w**2).sum())),
        )
        .merge(debt_totals, on="tx_hash", how="left")
    )
    pos["total_debt_usd"] = pos["total_debt_usd"].fillna(0.0)
    pos["reconstructed_hf"] = pos["weighted_collateral_usd"] / pos["total_debt_usd"].where(
        pos["total_debt_usd"] > 0, np.nan
    )
    pos["lt_ratio"] = pos["weighted_collateral_usd"] / pos["total_col_usd"].where(pos["total_col_usd"] > 0, np.nan)

    # Clean-set filter: ≥2 collateral assets above 5% weight, HF in [0.9, 1.25]
    keep = (pos["clean_multi_asset_count"] >= 2) & (pos["reconstructed_hf"].between(0.9, 1.25))
    pos_clean = pos[keep].copy()
    pos_clean["label"] = 1
    pos_clean["source"] = "alchemy_rpc"

    surviving = set(pos_clean["tx_hash"])
    col_clean = col[col["tx_hash"].isin(surviving)].copy()
    col_clean["label"] = 1

    return col_clean, pos_clean


def print_sanity_report(col: pd.DataFrame, pos: pd.DataFrame) -> None:
    n = len(pos)
    print("\n" + "=" * 70)
    print(f"  CLEAN ARBITRUM AUG 2024 (Alchemy RPC) — {n} multi-asset positions")
    print("=" * 70)
    if n == 0:
        print("  [WARN] zero positions survived filters.")
        return

    print("\n── 5-row sample ────────────────────────────────────────────────────")
    cols = [
        "tx_hash",
        "n_col_assets",
        "clean_multi_asset_count",
        "total_col_usd",
        "total_debt_usd",
        "reconstructed_hf",
        "max_asset_share",
        "herfindahl",
    ]
    print(pos.sample(min(5, n), random_state=42)[cols].to_string(index=False))

    print("\n── HF distribution ─────────────────────────────────────────────────")
    hf = pos["reconstructed_hf"]
    print(f"  count={len(hf)}  mean={hf.mean():.3f}  std={hf.std():.3f}")
    print(
        f"  p10={hf.quantile(0.10):.3f}  p25={hf.quantile(0.25):.3f}  "
        f"p50={hf.quantile(0.50):.3f}  p75={hf.quantile(0.75):.3f}  p90={hf.quantile(0.90):.3f}"
    )

    print("\n── Asset count distribution ────────────────────────────────────────")
    for k, v in pos["n_col_assets"].value_counts().sort_index().items():
        print(f"  {k} assets: {v:3d}  {'█' * min(int(v), 40)}")

    print("\n── Clean multi-asset count (weight > 5%) ───────────────────────────")
    for k, v in pos["clean_multi_asset_count"].value_counts().sort_index().items():
        print(f"  {k} assets: {v}")

    print("\n── Collateral asset mix ────────────────────────────────────────────")
    for sym, count in col["symbol"].value_counts().head(15).items():
        print(f"  {sym}: {count}")

    print("\n── LT ratio (weighted_col / raw_col) ──────────────────────────────")
    ltr = pos["lt_ratio"]
    print(
        f"  mean={ltr.mean():.3f}  p10={ltr.quantile(0.1):.3f}  "
        f"p50={ltr.quantile(0.5):.3f}  p90={ltr.quantile(0.9):.3f}"
    )


def main() -> None:
    out_assets = OUT / "clean_arb_aug2024_alchemy_assets.csv"
    out_positions = OUT / "clean_arb_aug2024_alchemy_positions.csv"

    if out_assets.exists() and out_positions.exists():
        print(f"[SKIP] Reusing cached {out_assets} and {out_positions}")
        col = pd.read_csv(out_assets)
        pos = pd.read_csv(out_positions)
    else:
        col, pos = build_dataset()
        if pos.empty:
            print("[WARN] Empty result.")
            return
        col.to_csv(out_assets, index=False)
        pos.to_csv(out_positions, index=False)
        print(f"[SAVE] {out_assets} ({len(col):,} rows)")
        print(f"[SAVE] {out_positions} ({len(pos):,} rows)")

    print_sanity_report(col, pos)


if __name__ == "__main__":
    main()
