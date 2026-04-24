"""Phase 1.5 — Decision-layer analysis (Aug 2024 window).

Answers the only question that matters for the pilot:
  "If a liquidation bot ranks by our score instead of by HF, does it catch
   more liquidations per monitored wallet and make more money?"

Three outputs:
  (A) Precision@K — fraction of top-K that liquidated in the window.
      Universe: ALL 1,537 multi-asset wallets at snapshot (NOT the AUC sample).
  (B) PnL proxy — per-hit revenue = 2.5% of debt_usd, per-watch cost = $5.
  (C) Timing lead — first block DTL > 0.30 vs first block HF < 1.05, replaying
      daily oracle prices on snapshot balances.

Writes:
  data/phase15_decision_precision_at_k.csv
  data/phase15_decision_pnl.csv
  data/phase15_decision_timing_lead.csv
  data/phase15_decision_summary.json
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
from alchemy_multichain_state import CHAINS, ORACLE_PRICE_DECIMALS, encode_get_asset_price, rpc, rpc_batch
from data_feed import DEFAULT_VOL
from phase15_config import WINDOWS

DATA = Path(__file__).parent / "data"
DEFAULT_SYMBOL_VOL = 0.70

# Thresholds
DTL_CROSS = 0.30  # DTL score threshold for "alert"
HF_CROSS = 1.05  # HF threshold for "alert" (standard liquidation bot trigger zone)

# PnL model
BONUS_FRAC = 0.05  # 5% liquidation bonus
CLOSE_FACTOR = 0.50  # Aave V3 max single-liq close factor
REVENUE_PER_HIT_PER_DEBT = BONUS_FRAC * CLOSE_FACTOR  # 2.5% of debt_usd
WATCH_COST_USD = 5.0  # infra/monitoring per wallet in the watch list


def load_symbol_map() -> dict[str, str]:
    raw = pd.read_parquet(DATA / "allium_multichain_liqs_raw.parquet")
    poly = raw[raw["chain"] == "polygon"]
    sym = (
        poly.groupby(poly["collateral_address"].str.lower())["collateral_symbol"].first().to_dict()
        | poly.groupby(poly["debt_address"].str.lower())["debt_symbol"].first().to_dict()
    )
    return {a.lower(): s for a, s in sym.items()}


def vol_adj_dtl(ltv: float, lt: float, vol: float, days: float = 7.0) -> float:
    if ltv <= 0 or lt <= 0:
        return 0.0
    if ltv >= lt:
        return 1.0
    sigma_t = vol * math.sqrt(days / 365.0)
    if sigma_t <= 0:
        return 0.0
    d = math.log(lt / ltv) / sigma_t
    return float(min(2.0 * float(norm.cdf(-d)), 1.0))


def score_wallet(
    assets_df: pd.DataFrame,
    symbol_map: dict[str, str],
    price_overrides: dict[str, float] | None = None,
    days: float = 7.0,
) -> tuple[float, float, float, float]:
    """Return (weighted_score, max_score, portfolio_ltv, total_col)."""
    col = assets_df[assets_df["side"] == "c"].copy()
    debt = assets_df[assets_df["side"] == "d"].copy()
    if price_overrides is not None:
        col["price_usd"] = col["asset"].str.lower().map(price_overrides).fillna(col["price_usd"])
        debt["price_usd"] = debt["asset"].str.lower().map(price_overrides).fillna(debt["price_usd"])
        col["usd_value"] = col["balance_tokens"] * col["price_usd"]
        debt["usd_value"] = debt["balance_tokens"] * debt["price_usd"]
    total_col = float(col["usd_value"].sum())
    total_debt = float(debt["usd_value"].sum())
    if total_col <= 0:
        return 0.0, 0.0, 0.0, 0.0
    portfolio_ltv = total_debt / total_col
    scores = []
    weights = []
    for _, row in col.iterrows():
        sym = symbol_map.get(str(row["asset"]).lower(), "")
        vol = DEFAULT_VOL.get(sym, DEFAULT_SYMBOL_VOL)
        lt = float(row["lt"])
        weight = float(row["usd_value"]) / total_col
        p = vol_adj_dtl(portfolio_ltv, lt, vol, days=days)
        scores.append(p)
        weights.append(weight)
    if not scores:
        return 0.0, 0.0, portfolio_ltv, total_col
    return (float(np.average(scores, weights=weights)), float(max(scores)), portfolio_ltv, total_col)


def reconstruct_hf(assets_df: pd.DataFrame, price_overrides: dict[str, float] | None = None) -> float:
    col = assets_df[assets_df["side"] == "c"].copy()
    debt = assets_df[assets_df["side"] == "d"].copy()
    if price_overrides is not None:
        col["price_usd"] = col["asset"].str.lower().map(price_overrides).fillna(col["price_usd"])
        debt["price_usd"] = debt["asset"].str.lower().map(price_overrides).fillna(debt["price_usd"])
        col["usd_value"] = col["balance_tokens"] * col["price_usd"]
        debt["usd_value"] = debt["balance_tokens"] * debt["price_usd"]
    weighted_col = float((col["usd_value"] * col["lt"]).sum())
    total_debt = float(debt["usd_value"].sum())
    if total_debt <= 0:
        return float("inf")
    return weighted_col / total_debt


def build_universe(window: str, real_world: bool, liqs_source: Path) -> pd.DataFrame:
    """Score the snapshot universe. Returns per-wallet (hf, score_*, label)."""
    symbol_map = load_symbol_map()
    suffix = "_rw" if real_world else ""
    positions = pd.read_csv(DATA / f"phase15_polygon_{window}{suffix}_snapshot_positions.csv")
    assets = pd.read_csv(DATA / f"phase15_polygon_{window}{suffix}_snapshot_assets.csv")
    positions["borrower_lc"] = positions["borrower_lc"].str.lower()
    assets["borrower_lc"] = assets["borrower_lc"].str.lower()

    liqs = pd.read_csv(liqs_source)
    liqs = liqs[liqs["chain"] == "polygon"].copy()
    liqs["liq_time"] = pd.to_datetime(liqs["liq_time"], utc=True)
    win = WINDOWS[window]
    liqs = liqs[
        (liqs["liq_time"] >= pd.Timestamp(win.snapshot_ts)) & (liqs["liq_time"] < pd.Timestamp(win.prediction_end_ts))
    ]
    liqs["borrower_lc"] = liqs["borrower"].str.lower()
    pos_set = set(liqs["borrower_lc"])

    rows = []
    for _, pos in positions.iterrows():
        bl = pos["borrower_lc"]
        wa = assets[assets["borrower_lc"] == bl]
        w, m, ltv, tcol = score_wallet(wa, symbol_map)
        rows.append(
            {
                "borrower_lc": bl,
                "hf": float(pos["reconstructed_hf"]),
                "total_col_usd": float(pos["total_col_usd"]),
                "total_debt_usd": float(pos["total_debt_usd"]),
                "n_col_assets": int(pos["clean_multi_asset_count"]),
                "portfolio_ltv": ltv,
                "score_weighted_7d": w,
                "score_max_7d": m,
                "hf_inv": 1.0 / max(float(pos["reconstructed_hf"]), 0.01),
                "label": int(bl in pos_set),
            }
        )
    return pd.DataFrame(rows)


def precision_at_k(df: pd.DataFrame, score_col: str, ks: list[int], ascending: bool = False) -> list[dict]:
    """Top-K by score_col — return precision, hits, cumulative debt exposure."""
    ranked = df.sort_values(score_col, ascending=ascending).reset_index(drop=True)
    out = []
    for k in ks:
        top = ranked.head(k)
        hits = int(top["label"].sum())
        out.append(
            {
                "score": score_col,
                "K": k,
                "hits": hits,
                "precision": hits / k,
                "captured_debt_usd": float(top["total_debt_usd"].sum()),
                "captured_hits_debt_usd": float(top[top["label"] == 1]["total_debt_usd"].sum()),
            }
        )
    return out


def pnl_at_k(df: pd.DataFrame, score_col: str, ks: list[int], ascending: bool = False) -> list[dict]:
    ranked = df.sort_values(score_col, ascending=ascending).reset_index(drop=True)
    out = []
    for k in ks:
        top = ranked.head(k)
        hits = top[top["label"] == 1]
        revenue = float((hits["total_debt_usd"] * REVENUE_PER_HIT_PER_DEBT).sum())
        cost = k * WATCH_COST_USD
        out.append(
            {
                "score": score_col,
                "K": k,
                "n_hits": int(len(hits)),
                "gross_revenue_usd": revenue,
                "monitoring_cost_usd": cost,
                "net_pnl_usd": revenue - cost,
                "roi": (revenue - cost) / cost if cost > 0 else float("nan"),
            }
        )
    return out


def fetch_daily_prices(
    snap_block: int, snap_ts: int, days: int = 8, assets_lc: list[str] | None = None
) -> pd.DataFrame:
    """Fetch Polygon oracle prices at 24h intervals starting at snapshot.
    Returns long-format: (day_offset, block, asset_lc, price_usd)."""
    cfg = CHAINS["polygon"]
    rpc_url = cfg["rpc"]
    oracle = cfg["oracle"]

    print(f"  fetching daily prices: {days} days × {len(assets_lc)} assets")
    # Find block at each daily offset
    daily_blocks: list[tuple[int, int]] = [(0, snap_block)]
    for d in range(1, days):
        target_ts = snap_ts + d * 86400
        # Approximate: polygon ~2.2s/block → 86400/2.2 ≈ 39,272 blocks/day
        guess = snap_block + d * 39272
        latest = int(rpc("eth_blockNumber", [], endpoint=rpc_url), 16)
        if guess >= latest:
            guess = latest - 1
        # refine: step backward if ts > target, forward if < target
        # (short linear search — oracles change rarely mid-block anyway)
        blk = rpc("eth_getBlockByNumber", [hex(guess), False], endpoint=rpc_url)
        if blk is None:
            continue
        ts = int(blk["timestamp"], 16)
        it = 0
        while abs(ts - target_ts) > 600 and it < 20:
            delta_blocks = int((target_ts - ts) / 2.2)
            guess = max(1, guess + delta_blocks)
            blk = rpc("eth_getBlockByNumber", [hex(guess), False], endpoint=rpc_url)
            if blk is None:
                break
            ts = int(blk["timestamp"], 16)
            it += 1
        daily_blocks.append((d, guess))
    print(f"    daily blocks: {[b for _, b in daily_blocks]}")

    rows = []
    for d, blk in daily_blocks:
        calls = [("eth_call", [{"to": oracle, "data": encode_get_asset_price(a)}, hex(blk)]) for a in assets_lc]
        results = rpc_batch(calls, endpoint=rpc_url, chunk_size=25, pace_seconds=0.3, allow_revert=True)
        for a, hex_data in zip(assets_lc, results, strict=True):
            if hex_data is None:
                continue
            p = int(hex_data, 16) / 10**ORACLE_PRICE_DECIMALS
            rows.append({"day_offset": d, "block": blk, "asset_lc": a.lower(), "price_usd": p})
    return pd.DataFrame(rows)


def timing_lead(
    universe: pd.DataFrame, daily_prices: pd.DataFrame, assets_df: pd.DataFrame, symbol_map: dict[str, str]
) -> pd.DataFrame:
    """For each liquidated borrower: find first day DTL > DTL_CROSS and
    first day HF < HF_CROSS. Report (lead_days)."""
    liquidated = universe[universe["label"] == 1].copy()
    out = []
    # Pivot daily prices to asset → list[(day, price)]
    price_by_day = {d: dict(zip(g["asset_lc"], g["price_usd"])) for d, g in daily_prices.groupby("day_offset")}
    max_day = int(daily_prices["day_offset"].max())

    for _, row in liquidated.iterrows():
        bl = row["borrower_lc"]
        wa = assets_df[assets_df["borrower_lc"] == bl]
        dtl_cross_day = None
        hf_cross_day = None
        dtl_curve = []
        hf_curve = []
        for d in range(max_day + 1):
            overrides = price_by_day.get(d)
            if overrides is None:
                continue
            w, _, _, _ = score_wallet(wa, symbol_map, price_overrides=overrides, days=max(7.0 - d, 0.5))
            h = reconstruct_hf(wa, price_overrides=overrides)
            dtl_curve.append(w)
            hf_curve.append(h)
            if dtl_cross_day is None and w >= DTL_CROSS:
                dtl_cross_day = d
            if hf_cross_day is None and h <= HF_CROSS:
                hf_cross_day = d
        out.append(
            {
                "borrower_lc": bl,
                "dtl_cross_day": dtl_cross_day,
                "hf_cross_day": hf_cross_day,
                "dtl_leads_by_days": (hf_cross_day - dtl_cross_day)
                if (dtl_cross_day is not None and hf_cross_day is not None)
                else None,
                "dtl_path": dtl_curve,
                "hf_path": hf_curve,
                "snapshot_dtl": dtl_curve[0] if dtl_curve else None,
                "snapshot_hf": hf_curve[0] if hf_curve else None,
            }
        )
    return pd.DataFrame(out)


def run_analysis(window: str, real_world: bool, liqs_source: Path, snap_block: int) -> dict:
    suffix = "_rw" if real_world else ""
    label = f"{window}{suffix}"
    print("=" * 70)
    print(f"[phase15/decision/{label}]")
    print("=" * 70)

    print(f"\n[step 1] build universe (real_world={real_world})")
    universe = build_universe(window, real_world, liqs_source)
    print(
        f"  universe: {len(universe):,}  positives: {int(universe['label'].sum()):,}  "
        f"base rate: {universe['label'].mean():.1%}"
    )

    ks = [5, 10, 20, 50, 100, 200, 500]
    print("\n[step 2] precision@K")
    precision_rows = []
    precision_rows.extend(precision_at_k(universe, "score_weighted_7d", ks))
    precision_rows.extend(precision_at_k(universe, "score_max_7d", ks))
    precision_rows.extend(precision_at_k(universe, "hf_inv", ks))
    pk = pd.DataFrame(precision_rows)
    pk.to_csv(DATA / f"phase15_decision_{label}_precision_at_k.csv", index=False)
    print(pk.pivot(index="K", columns="score", values="precision"))

    print("\n[step 3] PnL proxy")
    pnl_rows = []
    pnl_rows.extend(pnl_at_k(universe, "score_weighted_7d", ks))
    pnl_rows.extend(pnl_at_k(universe, "score_max_7d", ks))
    pnl_rows.extend(pnl_at_k(universe, "hf_inv", ks))
    pnl = pd.DataFrame(pnl_rows)
    pnl.to_csv(DATA / f"phase15_decision_{label}_pnl.csv", index=False)
    print(pnl.pivot(index="K", columns="score", values="net_pnl_usd"))

    print("\n[step 4] timing lead")
    win = WINDOWS[window]
    snap_ts = int(datetime.fromisoformat(win.snapshot_ts).timestamp())

    assets = pd.read_csv(DATA / f"phase15_polygon_{window}{suffix}_snapshot_assets.csv")
    assets["borrower_lc"] = assets["borrower_lc"].str.lower()
    unique_assets = assets["asset"].str.lower().unique().tolist()

    daily_prices_cache = DATA / f"_cache_phase15_poly_{window}_daily_prices.parquet"
    if daily_prices_cache.exists():
        daily_prices = pd.read_parquet(daily_prices_cache)
        print(f"  [cache] daily prices: {len(daily_prices)} rows")
    else:
        daily_prices = fetch_daily_prices(snap_block, snap_ts, days=8, assets_lc=unique_assets)
        daily_prices.to_parquet(daily_prices_cache)

    symbol_map = load_symbol_map()
    timing_df = timing_lead(universe, daily_prices, assets, symbol_map)
    timing_out = timing_df.drop(columns=["dtl_path", "hf_path"])
    timing_out.to_csv(DATA / f"phase15_decision_{label}_timing_lead.csv", index=False)

    both = timing_df.dropna(subset=["dtl_leads_by_days"])
    print(f"  liquidated wallets with both crossings: {len(both):,} / {len(timing_df):,}")
    if len(both):
        print(
            f"    DTL leads by (days): mean={both['dtl_leads_by_days'].mean():+.2f}  "
            f"median={both['dtl_leads_by_days'].median():+.1f}"
        )
        lead_dist = both["dtl_leads_by_days"].value_counts().sort_index().to_dict()
        print(f"    distribution: {lead_dist}")
    dtl_only = timing_df[timing_df["dtl_cross_day"].notna() & timing_df["hf_cross_day"].isna()]
    hf_only = timing_df[timing_df["hf_cross_day"].notna() & timing_df["dtl_cross_day"].isna()]
    neither = timing_df[timing_df["dtl_cross_day"].isna() & timing_df["hf_cross_day"].isna()]
    print(
        f"  DTL crosses only: {len(dtl_only):,}   HF crosses only: {len(hf_only):,}   neither crosses: {len(neither):,}"
    )

    summary = {
        "window": window,
        "real_world": real_world,
        "universe_n": len(universe),
        "positives": int(universe["label"].sum()),
        "base_rate": float(universe["label"].mean()),
        "precision_at_k": precision_rows,
        "pnl_at_k": pnl_rows,
        "timing_lead": {
            "threshold_dtl": DTL_CROSS,
            "threshold_hf": HF_CROSS,
            "both_cross": int(len(both)),
            "dtl_only_cross": int(len(dtl_only)),
            "hf_only_cross": int(len(hf_only)),
            "neither_cross": int(len(neither)),
            "lead_mean_days": float(both["dtl_leads_by_days"].mean()) if len(both) else None,
            "lead_median_days": float(both["dtl_leads_by_days"].median()) if len(both) else None,
        },
    }
    (DATA / f"phase15_decision_{label}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== summary: data/phase15_decision_{label}_summary.json ===")
    return summary


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="aug2024", choices=list(WINDOWS.keys()))
    ap.add_argument(
        "--real-world", action="store_true", help="use real-world mode artifacts (no augmentation, no ≥2-asset filter)"
    )
    ap.add_argument(
        "--liqs", default=None, help="path to liquidations CSV (default: clean_multichain_<date>_positions_dedup.csv)"
    )
    ap.add_argument(
        "--snap-block", type=int, default=None, help="snapshot block (only used for daily-prices fetch if cache miss)"
    )
    args = ap.parse_args()

    if args.liqs:
        liqs = Path(args.liqs)
    elif args.window == "aug2024":
        liqs = DATA / "clean_multichain_aug2024_positions_dedup.csv"
    else:
        liqs = DATA / f"clean_multichain_{args.window}_positions_dedup.csv"

    # Fallback snapshot blocks (from pass A logs). For new windows this needs to be set.
    snap_block = args.snap_block
    if snap_block is None:
        defaults = {"aug2024": 60046223}
        snap_block = defaults.get(args.window, 0)
        if snap_block == 0:
            raise SystemExit(f"need --snap-block for window {args.window}")

    run_analysis(args.window, args.real_world, liqs, snap_block)


if __name__ == "__main__":
    main()
