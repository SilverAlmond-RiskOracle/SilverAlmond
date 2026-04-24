"""Phase 1.5 Polygon Pilot — Step 2: reconstruct state at snapshot block.

Two-pass Alchemy pull:
  Pass A — getUserAccountData for every candidate (1 RPC call each). Returns
           totalCollateralBase, totalDebtBase, HF. Filters to HF ∈ [1.0, 1.4],
           totalDebtBase > 0, totalCollateralBase > MIN_TOTAL_COLLATERAL_USD.
  Pass B — for filtered users, call getUserReserveData per reserve to get
           per-asset balances, then getAssetPrice per reserve at snapshot block.
           Aggregates to per-position rows matching Phase 1.3 schema.

Reuses RPC scaffolding from alchemy_multichain_state.py.

Writes:
  data/phase15_polygon_<window>_snapshot_hf.csv       — Pass A output (all candidates with HF, totals)
  data/phase15_polygon_<window>_snapshot_positions.csv — Pass B filtered + per-position
  data/phase15_polygon_<window>_snapshot_assets.csv    — Pass B per-asset rows
  data/_cache_phase15_poly_<window>_{hf,state,prices}.parquet
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from eth_abi import decode, encode
from eth_utils import keccak, to_checksum_address

sys.path.insert(0, str(Path(__file__).parent))
from alchemy_multichain_state import (
    CHAINS,
    ORACLE_PRICE_DECIMALS,
    encode_get_asset_price,
    encode_get_user_reserve,
    fetch_reserves_with_config,
    rpc,
    rpc_batch,
)
from phase15_config import (
    HF_MAX,
    HF_MIN,
    MIN_ASSET_WEIGHT,
    MIN_MULTI_ASSET_COUNT,
    MIN_TOTAL_COLLATERAL_USD,
    WINDOWS,
)

DATA = Path(__file__).parent / "data"

SEL_GET_USER_ACCOUNT = "0x" + keccak(text="getUserAccountData(address)")[:4].hex()


def encode_get_user_account(user: str) -> str:
    return SEL_GET_USER_ACCOUNT + encode(["address"], [to_checksum_address(user)]).hex()


def decode_user_account(hex_data: str) -> dict:
    """Decode Pool.getUserAccountData return tuple.
    Returns (totalCollateralBase, totalDebtBase, availableBorrowsBase,
             currentLiquidationThreshold, ltv, healthFactor).
    Base currency decimals = 8 (USD). HF is 1e18-scaled.
    """
    b = bytes.fromhex(hex_data[2:])
    tcb, tdb, abb, clt_bps, ltv_bps, hf = decode(["uint256", "uint256", "uint256", "uint256", "uint256", "uint256"], b)
    return {
        "total_col_usd": int(tcb) / 10**ORACLE_PRICE_DECIMALS,
        "total_debt_usd": int(tdb) / 10**ORACLE_PRICE_DECIMALS,
        "available_borrows_usd": int(abb) / 10**ORACLE_PRICE_DECIMALS,
        "clt_bps": int(clt_bps),
        "ltv_bps": int(ltv_bps),
        "hf": float(int(hf) / 1e18) if int(hf) < (1 << 255) else float("inf"),
    }


def find_snapshot_block(rpc_url: str, target_unix: int) -> int:
    """Binary-search for the Polygon block with block.timestamp closest to target."""
    latest_hex = rpc("eth_blockNumber", [], endpoint=rpc_url)
    hi = int(latest_hex, 16)
    lo = 1
    # narrow quickly — polygon ~2.2s/block
    while hi - lo > 1:
        mid = (hi + lo) // 2
        blk = rpc("eth_getBlockByNumber", [hex(mid), False], endpoint=rpc_url)
        if blk is None:
            hi = mid
            continue
        ts = int(blk["timestamp"], 16)
        if ts < target_unix:
            lo = mid
        else:
            hi = mid
    return lo


def pass_a_user_account(
    candidates: list[str], snapshot_block: int, rpc_url: str, pool: str, cache_path: Path
) -> pd.DataFrame:
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"  [cache] pass A — {len(df):,} rows loaded")
        return df

    at_block = hex(snapshot_block)
    calls = [("eth_call", [{"to": pool, "data": encode_get_user_account(u)}, at_block]) for u in candidates]
    print(f"  pass A: {len(calls):,} getUserAccountData calls at block {snapshot_block}")
    t0 = time.time()
    results = rpc_batch(calls, endpoint=rpc_url, chunk_size=25, pace_seconds=0.3, allow_revert=True)
    print(f"    pass A complete: {time.time() - t0:.0f}s")

    rows = []
    for user, hex_data in zip(candidates, results, strict=True):
        if hex_data is None:
            continue
        d = decode_user_account(hex_data)
        d["borrower_lc"] = user
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_parquet(cache_path)
    return df


def filter_pass_a(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df["hf"] >= HF_MIN)
        & (df["hf"] <= HF_MAX)
        & (df["total_debt_usd"] > 0)
        & (df["total_col_usd"] >= MIN_TOTAL_COLLATERAL_USD)
    ].copy()


def pass_b_reserve_state(
    users: list[str], reserves: list[str], snapshot_block: int, rpc_url: str, data_provider: str, cache_path: Path
) -> pd.DataFrame:
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"  [cache] pass B state — {len(df):,} rows loaded")
        return df

    at_block = hex(snapshot_block)
    calls = []
    meta = []
    for u in users:
        for a in reserves:
            calls.append(("eth_call", [{"to": data_provider, "data": encode_get_user_reserve(a, u)}, at_block]))
            meta.append((u, a))
    print(f"  pass B: {len(calls):,} state calls ({len(users)} users × {len(reserves)} reserves)")
    t0 = time.time()
    results = rpc_batch(calls, endpoint=rpc_url, chunk_size=25, pace_seconds=0.3, allow_revert=True)
    print(f"    pass B state complete: {time.time() - t0:.0f}s")

    rows = []
    for (u, a), hex_data in zip(meta, results, strict=True):
        if hex_data is None:
            continue
        b = bytes.fromhex(hex_data[2:])
        atk, sd, vd, *_ = decode(
            ["uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint40", "bool"], b
        )
        if atk == 0 and sd == 0 and vd == 0:
            continue
        rows.append(
            {
                "borrower_lc": u,
                "asset": a,
                "atoken_raw": str(atk),
                "stable_debt_raw": str(sd),
                "variable_debt_raw": str(vd),
            }
        )
    df = pd.DataFrame(rows)
    df.to_parquet(cache_path)
    return df


def pass_b_prices(
    pairs: pd.DataFrame, snapshot_block: int, rpc_url: str, oracle: str, cache_path: Path
) -> pd.DataFrame:
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"  [cache] pass B prices — {len(df):,} rows loaded")
        return df

    at_block = hex(snapshot_block)
    assets = pairs["asset"].tolist()
    calls = [("eth_call", [{"to": oracle, "data": encode_get_asset_price(a)}, at_block]) for a in assets]
    print(f"  pass B prices: {len(calls):,} oracle calls")
    t0 = time.time()
    results = rpc_batch(calls, endpoint=rpc_url, chunk_size=25, pace_seconds=0.3, allow_revert=True)
    print(f"    pass B prices complete: {time.time() - t0:.0f}s")

    rows = []
    for asset, hex_data in zip(assets, results, strict=True):
        price_raw = 0 if hex_data is None else int(hex_data, 16)
        rows.append({"asset": asset, "price_raw": str(price_raw)})
    df = pd.DataFrame(rows)
    df.to_parquet(cache_path)
    return df


def aggregate_positions(
    state_df: pd.DataFrame, price_df: pd.DataFrame, dec_map: dict, lt_map: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = state_df.merge(price_df, on="asset", how="left")
    df["decimals"] = df["asset"].map(dec_map).fillna(18).astype(int)
    df["lt"] = df["asset"].map(lt_map).fillna(0.0)
    df["price_usd"] = df["price_raw"].astype(float) / (10**ORACLE_PRICE_DECIMALS)
    df["atoken_tokens"] = df["atoken_raw"].astype(float) / (10.0 ** df["decimals"])
    df["debt_tokens"] = (df["stable_debt_raw"].astype(float) + df["variable_debt_raw"].astype(float)) / (
        10.0 ** df["decimals"]
    )

    col = df[df["atoken_tokens"] > 0].copy()
    col["usd_value"] = col["atoken_tokens"] * col["price_usd"]
    col["side"] = "c"
    col["balance_tokens"] = col["atoken_tokens"]

    debt = df[df["debt_tokens"] > 0].copy()
    debt["usd_value"] = debt["debt_tokens"] * debt["price_usd"]
    debt["side"] = "d"
    debt["balance_tokens"] = debt["debt_tokens"]

    col_totals = col.groupby("borrower_lc", as_index=False).agg(total_col_usd=("usd_value", "sum"))
    col = col.merge(col_totals, on="borrower_lc")
    col["weight"] = col["usd_value"] / col["total_col_usd"].where(col["total_col_usd"] > 0)
    col["weighted_lt_contribution_usd"] = col["usd_value"] * col["lt"]

    debt_totals = debt.groupby("borrower_lc", as_index=False).agg(total_debt_usd=("usd_value", "sum"))

    pos = (
        col.groupby("borrower_lc", as_index=False)
        .agg(
            total_col_usd=("total_col_usd", "first"),
            weighted_collateral_usd=("weighted_lt_contribution_usd", "sum"),
            n_col_assets=("asset", "nunique"),
            clean_multi_asset_count=("weight", lambda w: int((w > MIN_ASSET_WEIGHT).sum())),
            max_asset_share=("weight", "max"),
            herfindahl=("weight", lambda w: float((w**2).sum())),
        )
        .merge(debt_totals, on="borrower_lc", how="left")
    )
    pos["total_debt_usd"] = pos["total_debt_usd"].fillna(0.0)
    pos["reconstructed_hf"] = pos["weighted_collateral_usd"] / pos["total_debt_usd"].where(pos["total_debt_usd"] > 0)
    pos["lt_ratio"] = pos["weighted_collateral_usd"] / pos["total_col_usd"].where(pos["total_col_usd"] > 0)

    assets = pd.concat([col, debt], ignore_index=True)[
        ["borrower_lc", "asset", "lt", "balance_tokens", "price_usd", "usd_value", "side"]
    ]
    return pos, assets


def process_window(window_name: str, pass_a_only: bool = False, real_world: bool = False) -> None:
    from datetime import datetime

    win = WINDOWS[window_name]
    cfg = CHAINS["polygon"]
    snap_ts = int(datetime.fromisoformat(win.snapshot_ts).timestamp())

    suffix = "_rw" if real_world else ""
    print(f"\n{'=' * 70}\n[phase15/polygon/{window_name}{suffix}]\n{'=' * 70}")
    cand_path = DATA / f"phase15_polygon_{window_name}_candidates.csv"
    if not cand_path.exists():
        raise SystemExit(f"missing {cand_path}; run phase15_polygon_population.py first")
    candidates = pd.read_csv(cand_path)["borrower_lc"].str.lower().tolist()
    print(f"  {len(candidates):,} candidates loaded")

    if real_world:
        print("  [real-world] no positive augmentation — candidate pool only")
    else:
        # Augment with all liquidated borrowers (benchmark mode only)
        positives_path = DATA / "clean_multichain_aug2024_positions_dedup.csv"
        if positives_path.exists() and window_name == "aug2024":
            positives = pd.read_csv(positives_path)
            positives = positives[positives["chain"] == "polygon"].copy()
            positives["liq_time"] = pd.to_datetime(positives["liq_time"], utc=True)
            positives = positives[
                (positives["liq_time"] >= pd.Timestamp(win.snapshot_ts))
                & (positives["liq_time"] < pd.Timestamp(win.prediction_end_ts))
            ]
            pos_addrs = set(positives["borrower"].str.lower())
            before = len(candidates)
            candidates = sorted(set(candidates) | pos_addrs)
            print(f"  augmented with {len(pos_addrs):,} positive borrowers → {len(candidates):,} (was {before:,})")

    snap_block = find_snapshot_block(cfg["rpc"], snap_ts)
    print(f"  snapshot block: {snap_block:,} (target ts {snap_ts})")

    # Reuse the existing reserves cache if present (from Phase 1.3 Polygon run).
    reserves_cache = DATA / "_cache_polygon_reserves.parquet"
    if reserves_cache.exists():
        rcfg = pd.read_parquet(reserves_cache)
        print(f"  [cache] reserves: {len(rcfg)}")
    else:
        rcfg = fetch_reserves_with_config(cfg, hex(snap_block))
        rcfg.to_parquet(reserves_cache)
    reserves = rcfg["asset"].tolist()
    dec_map = dict(zip(rcfg["asset"], rcfg["decimals"]))
    lt_map = dict(zip(rcfg["asset"], rcfg["lt"]))

    hf_cache = DATA / f"_cache_phase15_poly_{window_name}_hf.parquet"
    hf_df = pass_a_user_account(candidates, snap_block, cfg["rpc"], cfg["pool"], hf_cache)
    # Cache may contain rows from prior runs (e.g., augmented). Restrict to current candidates.
    cand_set = set(candidates)
    hf_df = hf_df[hf_df["borrower_lc"].isin(cand_set)].copy()
    print(f"  pass A total: {len(hf_df):,} valid decodes (after candidate restrict)")
    hf_df.to_csv(DATA / f"phase15_polygon_{window_name}{suffix}_snapshot_hf.csv", index=False)

    filtered = filter_pass_a(hf_df)
    print(f"  pass A filtered: {len(filtered):,} (HF ∈ [{HF_MIN},{HF_MAX}], debt>0, col≥${MIN_TOTAL_COLLATERAL_USD})")
    if filtered.empty:
        return
    if pass_a_only:
        print("  [--pass-a-only] stopping before pass B for HF-distribution review")
        return
    users = filtered["borrower_lc"].tolist()

    state_cache = DATA / f"_cache_phase15_poly_{window_name}_state.parquet"
    state_df = pass_b_reserve_state(users, reserves, snap_block, cfg["rpc"], cfg["data_provider"], state_cache)
    if state_df.empty:
        print("  [WARN] pass B empty")
        return

    prices_cache = DATA / f"_cache_phase15_poly_{window_name}_prices.parquet"
    pairs = state_df[["asset"]].drop_duplicates().reset_index(drop=True)
    price_df = pass_b_prices(pairs, snap_block, cfg["rpc"], cfg["oracle"], prices_cache)

    pos, assets = aggregate_positions(state_df, price_df, dec_map, lt_map)
    print(f"  aggregated positions: {len(pos):,}")

    if real_world:
        # State cache may contain previously-augmented users; restrict to candidates.
        pos = pos[pos["borrower_lc"].isin(cand_set)].copy()
        final_pos = pos.copy()
        print(f"  [real-world] no ≥{MIN_MULTI_ASSET_COUNT}-asset filter, candidate-restricted: {len(final_pos):,}")
    else:
        final_pos = pos[pos["clean_multi_asset_count"] >= MIN_MULTI_ASSET_COUNT].copy()
        print(f"  after ≥{MIN_MULTI_ASSET_COUNT}-asset filter: {len(final_pos):,}")

    pos_out = DATA / f"phase15_polygon_{window_name}{suffix}_snapshot_positions.csv"
    assets_out = DATA / f"phase15_polygon_{window_name}{suffix}_snapshot_assets.csv"
    final_pos.to_csv(pos_out, index=False)
    final_assets = assets[assets["borrower_lc"].isin(final_pos["borrower_lc"])].copy()
    final_assets.to_csv(assets_out, index=False)
    print(f"  wrote {pos_out.name}, {assets_out.name}")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pass-a-only", action="store_true", help="stop after pass A so HF distribution can be reviewed")
    ap.add_argument(
        "--real-world",
        action="store_true",
        help="skip positive augmentation and ≥2-asset filter — real bot universe (higher base rate, honest precision)",
    )
    ap.add_argument("--window", default=None, help="process only this window (e.g., ftx_nov2022)")
    args = ap.parse_args()
    names = [args.window] if args.window else list(WINDOWS)
    for name in names:
        process_window(name, pass_a_only=args.pass_a_only, real_world=args.real_world)


if __name__ == "__main__":
    main()
