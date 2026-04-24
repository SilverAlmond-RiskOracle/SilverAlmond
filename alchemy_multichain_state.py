"""
alchemy_multichain_state.py — Aave V3 portfolio reconstruction across
Optimism / Polygon / Avalanche / Base (Arbitrum has its own completed script).

Inputs:
  data/allium_multichain_liqs_raw.parquet   — Allium-fetched liq events
Outputs per chain:
  data/clean_<chain>_aug2024_alchemy_positions.csv
  data/clean_<chain>_aug2024_alchemy_assets.csv
  data/_cache_<chain>_state.parquet
  data/_cache_<chain>_prices.parquet
  data/_cache_<chain>_reserves.parquet
"""

from __future__ import annotations

import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from eth_abi import decode, encode
from eth_utils import keccak, to_checksum_address

load_dotenv()
ALCHEMY_KEY = os.environ["ALCHEMY_ARB_KEY"]  # same key works all chains
OUT = pathlib.Path("data")
OUT.mkdir(exist_ok=True)

# ── Per-chain Aave V3 addresses (from bgd-labs aave-address-book) ────────────
CHAINS: dict[str, dict[str, str]] = {
    "optimism": {
        "rpc": f"https://opt-mainnet.g.alchemy.com/v2/{ALCHEMY_KEY}",
        "pool": "0x794a61358D6845594F94dc1DB02A252b5b4814aD",
        "data_provider": "0x69FA688f1Dc47d4B5d8029D5a35FB7a548310654",
        "oracle": "0xD81eb3728a631871a7eBBaD631b5f424909f0c77",
    },
    "polygon": {
        "rpc": f"https://polygon-mainnet.g.alchemy.com/v2/{ALCHEMY_KEY}",
        "pool": "0x794a61358D6845594F94dc1DB02A252b5b4814aD",
        "data_provider": "0x69FA688f1Dc47d4B5d8029D5a35FB7a548310654",
        "oracle": "0xb023e699F5a33916Ea823A16485e259257cA8Bd1",
    },
    "avalanche": {
        "rpc": f"https://avax-mainnet.g.alchemy.com/v2/{ALCHEMY_KEY}",
        "pool": "0x794a61358D6845594F94dc1DB02A252b5b4814aD",
        "data_provider": "0x69FA688f1Dc47d4B5d8029D5a35FB7a548310654",
        "oracle": "0xEBd36016B3eD09D4693Ed4251c67Bd858c3c7C9C",
    },
    "base": {
        "rpc": f"https://base-mainnet.g.alchemy.com/v2/{ALCHEMY_KEY}",
        "pool": "0xA238Dd80C259a72e81d7e4664a9801593F98d1c5",
        "data_provider": "0x2d8A3C5677189723C4cB8873CfC9C8976FDF38Ac",
        "oracle": "0x2Cc0Fc26eD4563A5ce5e8bdcfe1A2878676Ae156",
    },
}

ORACLE_PRICE_DECIMALS = 8

# Selectors
SEL_GET_RESERVES_LIST = "0xd1946dbc"  # Pool.getReservesList()
SEL_GET_USER_RESERVE = "0x28dd2d01"  # DataProvider.getUserReserveData(address,address)
SEL_GET_RESERVE_CONFIG = "0x3e150141"  # DataProvider.getReserveConfigurationData(address)
SEL_GET_ASSET_PRICE = "0x" + keccak(text="getAssetPrice(address)")[:4].hex()

_session = requests.Session()
_req_id = 0


def _next_id() -> int:
    global _req_id
    _req_id += 1
    return _req_id


def rpc(method: str, params: list[Any], endpoint: str) -> Any:
    r = _session.post(
        endpoint, json={"jsonrpc": "2.0", "id": _next_id(), "method": method, "params": params}, timeout=120
    )
    if r.status_code >= 400:
        raise RuntimeError(f"{method} HTTP {r.status_code}: {r.text[:500]}")
    data = r.json()
    if "error" in data:
        raise RuntimeError(f"{method} error: {data['error']}")
    return data["result"]


def rpc_batch(calls, endpoint, chunk_size=20, pace_seconds=0.4, allow_revert=False):
    results: list[Any | None] = [None] * len(calls)
    pending = list(range(len(calls)))
    retry_round = 0
    t0 = time.time()
    while pending:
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
            retryable = (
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
                    if code == 429 or any(m in msg for m in retryable):
                        next_pending.append(idx)
                        continue
                    if allow_revert and ("revert" in msg or code == 3 or code == -32000):
                        results[idx] = None
                        continue
                    raise RuntimeError(f"batch item {idx} error: {err}")
                results[idx] = item["result"]
            if pace_seconds > 0:
                time.sleep(pace_seconds)

        if next_pending:
            retry_round += 1
            if retry_round > 20:
                raise RuntimeError(f"{len(next_pending):,} calls still failing after 20 retries")
            backoff = min(2.0 * (2**retry_round), 30.0)
            print(f"    [retry {retry_round}] {len(next_pending):,} left, sleep {backoff:.1f}s")
            time.sleep(backoff)
            pending = next_pending
        else:
            pending = []
        done = sum(1 for r_ in results if r_ is not None)
        elapsed = time.time() - t0
        print(f"    {done:,}/{len(calls):,} done ({elapsed:.0f}s, {done / max(elapsed, 1):.1f}/s)")
    return results


def encode_get_user_reserve(asset: str, user: str) -> str:
    payload = encode(["address", "address"], [to_checksum_address(asset), to_checksum_address(user)])
    return SEL_GET_USER_RESERVE + payload.hex()


def decode_user_reserve(hex_data: str) -> tuple[int, int, int]:
    b = bytes.fromhex(hex_data[2:])
    atk, sd, vd, *_ = decode(
        ["uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint40", "bool"], b
    )
    return atk, sd, vd


def encode_get_asset_price(asset: str) -> str:
    return SEL_GET_ASSET_PRICE + encode(["address"], [to_checksum_address(asset)]).hex()


def encode_get_reserve_config(asset: str) -> str:
    return SEL_GET_RESERVE_CONFIG + encode(["address"], [to_checksum_address(asset)]).hex()


def decode_reserve_config(hex_data: str) -> dict:
    b = bytes.fromhex(hex_data[2:])
    decimals, ltv, lt, lb, rf, *_ = decode(
        ["uint256", "uint256", "uint256", "uint256", "uint256", "bool", "bool", "bool", "bool", "bool"], b
    )
    return {"decimals": int(decimals), "ltv_bps": int(ltv), "lt_bps": int(lt), "lb_bps": int(lb)}


def fetch_reserves_with_config(cfg: dict, at_block_hex: str) -> pd.DataFrame:
    """Fetch Pool.getReservesList() and getReserveConfigurationData per reserve."""
    reserves_hex = rpc(
        "eth_call", [{"to": cfg["pool"], "data": SEL_GET_RESERVES_LIST}, at_block_hex], endpoint=cfg["rpc"]
    )
    (reserves,) = decode(["address[]"], bytes.fromhex(reserves_hex[2:]))
    reserves = [a.lower() for a in reserves]
    print(f"    {len(reserves)} reserves")

    cfg_calls = [
        ("eth_call", [{"to": cfg["data_provider"], "data": encode_get_reserve_config(a)}, at_block_hex])
        for a in reserves
    ]
    results = rpc_batch(cfg_calls, endpoint=cfg["rpc"], chunk_size=20, pace_seconds=0.3, allow_revert=True)
    rows = []
    for asset, hex_data in zip(reserves, results, strict=True):
        if hex_data is None:
            rows.append({"asset": asset, "decimals": 18, "ltv_bps": 0, "lt_bps": 0, "lb_bps": 10000})
        else:
            d = decode_reserve_config(hex_data)
            d["asset"] = asset
            rows.append(d)
    df = pd.DataFrame(rows)
    df["lt"] = df["lt_bps"] / 10000.0
    return df


def process_chain(chain: str):
    cfg = CHAINS[chain]
    print(f"\n{'=' * 70}\n[{chain}]\n{'=' * 70}")

    pos_csv = OUT / f"clean_{chain}_aug2024_alchemy_positions.csv"
    assets_csv = OUT / f"clean_{chain}_aug2024_alchemy_assets.csv"
    if pos_csv.exists() and assets_csv.exists():
        print(f"  [SKIP] {pos_csv} exists")
        return pd.read_csv(assets_csv), pd.read_csv(pos_csv)

    # 1. Load events for this chain
    all_liqs = pd.read_parquet(OUT / "allium_multichain_liqs_raw.parquet")
    liqs = all_liqs[all_liqs["chain"] == chain].copy()
    liqs["borrower"] = liqs["borrower_address"].str.lower()
    liqs["liq_block"] = liqs["block_number"].astype(int)
    # Precision-safe: .astype('int64') on naive datetimes yields µs (pandas 2.x),
    # on tz-aware yields ns. total_seconds() is precision-agnostic.
    liqs["liq_ts"] = (
        (pd.to_datetime(liqs["block_timestamp"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC"))
        .dt.total_seconds()
        .astype("int64")
    )
    # First liq per borrower (matches Arb methodology)
    liqs_first = liqs.sort_values(["borrower", "liq_block", "log_index"]).drop_duplicates("borrower", keep="first")
    print(f"  events={len(liqs):,}  unique borrowers={len(liqs_first):,}")

    # 2. Latest block for reserves list and config fetch
    latest_hex = rpc("eth_blockNumber", [], endpoint=cfg["rpc"])
    latest = int(latest_hex, 16)
    # Anchor config fetch at max(liq_block)+10 — within Aug 2024, so config matches historical state
    anchor_block = int(liqs_first["liq_block"].max()) + 10
    anchor_block = min(anchor_block, latest)
    print(f"  anchor block for reserves/config: {anchor_block:,}")

    reserves_cache = OUT / f"_cache_{chain}_reserves.parquet"
    if reserves_cache.exists():
        rcfg = pd.read_parquet(reserves_cache)
        print(f"  [cache] {len(rcfg)} reserves loaded")
    else:
        print("  fetching reserves + config...")
        rcfg = fetch_reserves_with_config(cfg, hex(anchor_block))
        rcfg.to_parquet(reserves_cache)

    reserves = rcfg["asset"].tolist()
    dec_map = dict(zip(rcfg["asset"], rcfg["decimals"]))
    lt_map = dict(zip(rcfg["asset"], rcfg["lt"]))

    # 3. State cache: user balances at liq_block-1 for each (borrower, reserve)
    state_cache = OUT / f"_cache_{chain}_state.parquet"
    if state_cache.exists():
        state_df = pd.read_parquet(state_cache)
        print(f"  [cache] {len(state_df):,} state rows")
    else:
        print(
            f"  fetching {len(liqs_first):,} borrowers × {len(reserves)} reserves = "
            f"{len(liqs_first) * len(reserves):,} state calls..."
        )
        calls = []
        meta = []
        for _, row in liqs_first.iterrows():
            state_block = int(row["liq_block"]) - 1
            for asset in reserves:
                calls.append(
                    (
                        "eth_call",
                        [
                            {"to": cfg["data_provider"], "data": encode_get_user_reserve(asset, row["borrower"])},
                            hex(state_block),
                        ],
                    )
                )
                meta.append((row["borrower"], int(row["liq_block"]), asset))
        t0 = time.time()
        results = rpc_batch(calls, endpoint=cfg["rpc"], chunk_size=20, pace_seconds=0.4)
        print(f"    → {time.time() - t0:.0f}s")

        rows = []
        for (borrower, liq_block, asset), hex_data in zip(meta, results, strict=True):
            if hex_data is None:
                continue
            atk, sd, vd = decode_user_reserve(hex_data)
            if atk == 0 and sd == 0 and vd == 0:
                continue
            rows.append(
                {
                    "borrower": borrower,
                    "liq_block": liq_block,
                    "asset": asset,
                    "atoken_raw": str(atk),
                    "stable_debt_raw": str(sd),
                    "variable_debt_raw": str(vd),
                }
            )
        state_df = pd.DataFrame(rows)
        print(f"  {len(state_df):,} non-zero (borrower, asset) rows")
        state_df.to_parquet(state_cache)

    if state_df.empty:
        print("  [WARN] empty state — skipping chain")
        return pd.DataFrame(), pd.DataFrame()

    # 4. Prices — singular per unique (liq_block, asset)
    prices_cache = OUT / f"_cache_{chain}_prices.parquet"
    if prices_cache.exists():
        price_df = pd.read_parquet(prices_cache)
        print(f"  [cache] {len(price_df):,} price rows")
    else:
        pairs = state_df[["liq_block", "asset"]].drop_duplicates().reset_index(drop=True)
        print(f"  fetching {len(pairs):,} oracle prices...")
        price_calls = []
        for _, row in pairs.iterrows():
            price_calls.append(
                (
                    "eth_call",
                    [
                        {"to": cfg["oracle"], "data": encode_get_asset_price(row["asset"])},
                        hex(int(row["liq_block"]) - 1),
                    ],
                )
            )
        results = rpc_batch(price_calls, endpoint=cfg["rpc"], chunk_size=20, pace_seconds=0.4, allow_revert=True)
        price_rows = []
        for (_, row), hex_data in zip(pairs.iterrows(), results, strict=True):
            price_raw = 0 if hex_data is None else int(hex_data, 16)
            price_rows.append({"liq_block": int(row["liq_block"]), "asset": row["asset"], "price_raw": str(price_raw)})
        price_df = pd.DataFrame(price_rows)
        price_df.to_parquet(prices_cache)

    # 5. Join + compute
    df = state_df.merge(price_df, on=["liq_block", "asset"], how="left")
    df["decimals"] = df["asset"].map(dec_map).fillna(18).astype(int)
    df["lt"] = df["asset"].map(lt_map).fillna(0.0)
    df["price_usd"] = df["price_raw"].astype(float) / (10**ORACLE_PRICE_DECIMALS)
    df["atoken_tokens"] = df["atoken_raw"].astype(float) / (10.0 ** df["decimals"])
    df["debt_tokens"] = (df["stable_debt_raw"].astype(float) + df["variable_debt_raw"].astype(float)) / (
        10.0 ** df["decimals"]
    )

    col_df = df[df["atoken_tokens"] > 0].copy()
    col_df["balance_tokens"] = col_df["atoken_tokens"]
    col_df["usd_value"] = col_df["atoken_tokens"] * col_df["price_usd"]
    col_df["side"] = "c"

    debt_df = df[df["debt_tokens"] > 0].copy()
    debt_df["balance_tokens"] = debt_df["debt_tokens"]
    debt_df["usd_value"] = debt_df["debt_tokens"] * debt_df["price_usd"]
    debt_df["side"] = "d"

    cols = ["borrower", "liq_block", "asset", "lt", "balance_tokens", "price_usd", "usd_value", "side"]
    df_raw = pd.concat([col_df[cols], debt_df[cols]], ignore_index=True)

    # Attach tx_hash + liq_time from the selected first-liq per borrower
    liqs_first["liq_time"] = pd.to_datetime(liqs_first["liq_ts"], unit="s", utc=True)
    df_raw = df_raw.merge(
        liqs_first[["borrower", "transaction_hash", "liq_block", "liq_time"]]
        .rename(columns={"transaction_hash": "tx_hash"})
        .drop_duplicates("borrower"),
        on=["borrower", "liq_block"],
        how="left",
    )

    # Aggregate positions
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

    keep = (pos["clean_multi_asset_count"] >= 2) & (pos["reconstructed_hf"].between(0.9, 1.25))
    pos_clean = pos[keep].copy()
    pos_clean["label"] = 1
    pos_clean["source"] = "alchemy_rpc"
    pos_clean["chain"] = chain
    surviving = set(pos_clean["tx_hash"])
    col_clean = col[col["tx_hash"].isin(surviving)].copy()
    col_clean["label"] = 1
    col_clean["chain"] = chain
    # Attach symbol from Allium event stream (for this chain)
    sym_map = (
        liqs.groupby("collateral_address")["collateral_symbol"].first().to_dict()
        | liqs.groupby("debt_address")["debt_symbol"].first().to_dict()
    )
    sym_map = {k.lower(): v for k, v in sym_map.items() if k}
    col_clean["symbol"] = col_clean["asset"].map(sym_map).fillna(col_clean["asset"].str[:10])

    col_clean.to_csv(assets_csv, index=False)
    pos_clean.to_csv(pos_csv, index=False)
    print(f"  → {len(pos_clean):,} clean multi-asset positions")
    print(
        f"  HF: mean={pos_clean['reconstructed_hf'].mean():.3f} "
        f"p10={pos_clean['reconstructed_hf'].quantile(0.1):.3f} "
        f"p50={pos_clean['reconstructed_hf'].quantile(0.5):.3f} "
        f"p90={pos_clean['reconstructed_hf'].quantile(0.9):.3f}"
    )
    print(f"  LT ratio: mean={pos_clean['lt_ratio'].mean():.3f}")
    return col_clean, pos_clean


def main():
    chains_to_run = sys.argv[1:] or list(CHAINS.keys())
    for chain in chains_to_run:
        if chain not in CHAINS:
            print(f"[skip] unknown chain: {chain}")
            continue
        try:
            process_chain(chain)
        except Exception as e:
            import traceback

            print(f"[ERROR] {chain}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
