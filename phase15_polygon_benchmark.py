"""Phase 1.5 Polygon Pilot — Step 3: score, sample, and compute AUC.

Combines Phase 1.3 positives (filtered + re-scored at snapshot block) with
Phase 1.5 negatives (all other candidates passing the same snapshot filter),
stratified-samples 3× negatives per positive by HF bucket, scores both groups
with closed_form.vol_adj_dtl, and reports AUC + Brier.

Strict temporal alignment: every score is computed on state reconstructed
at the same snapshot block. Positives are NOT scored at liq_time-7d; they're
scored at t0-7d just like negatives.

Writes:
  data/phase15_polygon_<window>_benchmark.json
  data/phase15_polygon_<window>_scored.csv        (per-wallet: score, label, fold)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
from data_feed import DEFAULT_VOL
from phase15_config import (
    HF_MAX,
    HF_MIN,
    NEGATIVES_PER_POSITIVE,
    WINDOWS,
)

DATA = Path(__file__).parent / "data"
RNG = np.random.default_rng(seed=42)

DEFAULT_SYMBOL_VOL = 0.70  # fallback when asset not in DEFAULT_VOL map


def load_symbol_map() -> dict[str, str]:
    raw = pd.read_parquet(DATA / "allium_multichain_liqs_raw.parquet")
    poly = raw[raw["chain"] == "polygon"]
    sym = (
        poly.groupby(poly["collateral_address"].str.lower())["collateral_symbol"].first().to_dict()
        | poly.groupby(poly["debt_address"].str.lower())["debt_symbol"].first().to_dict()
    )
    return {a.lower(): s for a, s in sym.items()}


def vol_adj_dtl(ltv: float, lt: float, vol: float, days: int = 7) -> float:
    if ltv <= 0 or lt <= 0:
        return 0.0
    if ltv >= lt:
        return 1.0
    sigma_t = vol * math.sqrt(days / 365.0)
    if sigma_t <= 0:
        return 0.0
    d = math.log(lt / ltv) / sigma_t
    return float(min(2.0 * float(norm.cdf(-d)), 1.0))


def score_wallet(assets_df: pd.DataFrame, symbol_map: dict[str, str], days: int = 7) -> tuple[float, float]:
    """Return (weighted_score, max_score) multi-asset DTL.
    Per-asset ltv = portfolio_ltv (debt allocated proportionally to collateral);
    lt and vol vary per asset. Matches benchmark_multi_asset.py conventions."""
    col = assets_df[assets_df["side"] == "c"]
    debt = assets_df[assets_df["side"] == "d"]
    total_col = float(col["usd_value"].sum())
    total_debt = float(debt["usd_value"].sum())
    if total_col <= 0:
        return 0.0, 0.0
    portfolio_ltv = total_debt / total_col

    scores = []
    weights = []
    for _, row in col.iterrows():
        asset_lc = str(row["asset"]).lower()
        sym = symbol_map.get(asset_lc, "")
        vol = DEFAULT_VOL.get(sym, DEFAULT_SYMBOL_VOL)
        lt = float(row["lt"])
        weight = float(row["usd_value"]) / total_col
        p = vol_adj_dtl(portfolio_ltv, lt, vol, days=days)
        scores.append(p)
        weights.append(weight)
    if not scores:
        return 0.0, 0.0
    weighted = float(np.average(scores, weights=weights))
    max_s = float(max(scores))
    return weighted, max_s


def auc_mann_whitney(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(neg < p)) + 0.5 * float(np.sum(neg == p))
    return wins / (len(pos) * len(neg))


def brier(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((scores - labels) ** 2))


def stratified_sample_negatives(
    neg_df: pd.DataFrame, pos_df: pd.DataFrame, ratio: int, bucket_col: str = "hf_bucket"
) -> pd.DataFrame:
    """Sample negatives to match the positive HF distribution, at `ratio`× per positive.
    Prevents AUC from being driven purely by HF separation."""
    out = []
    target_counts = pos_df[bucket_col].value_counts()
    shortfalls: list[str] = []
    for bucket, n_pos in target_counts.items():
        n_want = ratio * int(n_pos)
        pool = neg_df[neg_df[bucket_col] == bucket]
        if len(pool) == 0:
            shortfalls.append(f"{bucket}: 0 available (want {n_want})")
            continue
        take = min(n_want, len(pool))
        if take < n_want:
            shortfalls.append(f"{bucket}: only {len(pool)} available (want {n_want})")
        out.append(pool.sample(take, random_state=42))
    if shortfalls:
        print(f"  [strat] shortfalls: {shortfalls}")
    return pd.concat(out, ignore_index=True) if out else neg_df.head(0).copy()


def hf_bucket(hf: float) -> str:
    # 4 buckets across [HF_MIN, HF_MAX]
    edges = np.linspace(HF_MIN, HF_MAX, 5)
    for i in range(len(edges) - 1):
        if edges[i] <= hf < edges[i + 1]:
            return f"[{edges[i]:.2f},{edges[i + 1]:.2f})"
    return f"[{edges[-2]:.2f},{edges[-1]:.2f}]"


def load_positives_at_snapshot(window_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Phase 1.3 Polygon liquidations and filter to those:
    (a) liquidated in [t0-7d, t0]
    (b) present in the Phase 1.5 snapshot filter (state reconstructed at t0-7d
        with HF ∈ [HF_MIN, HF_MAX] and ≥2 assets with >5% weight at that time).
    Returns (positions_df, assets_df) — both limited to the final positive set.
    """
    win = WINDOWS[window_name]
    positions = pd.read_csv(DATA / "clean_multichain_aug2024_positions_dedup.csv")
    assets = pd.read_csv(DATA / "clean_multichain_aug2024_assets_dedup.csv")
    positions = positions[positions["chain"] == "polygon"].copy()
    assets = assets[assets["chain"] == "polygon"].copy()
    positions["liq_time"] = pd.to_datetime(positions["liq_time"], utc=True)

    start = pd.Timestamp(win.snapshot_ts)
    end = pd.Timestamp(win.prediction_end_ts)
    positions = positions[(positions["liq_time"] >= start) & (positions["liq_time"] < end)].copy()
    print(f"  positives in window [{start.date()},{end.date()}): {len(positions):,}")

    # Load snapshot state of positives — they were not in the Phase 1.5 snapshot
    # (we only reconstructed negatives there). So we need their state at snapshot
    # block separately. For the pilot, we read from the snapshot positions CSV
    # if they happen to be in the candidate set; otherwise we'll need to
    # reconstruct them in a supplementary pass. For now, use positions that ARE
    # in the snapshot file (i.e., their wallet touched Aave V3 in the lookback).
    snap_positions = pd.read_csv(DATA / f"phase15_polygon_{window_name}_snapshot_positions.csv")
    snap_positions["borrower_lc"] = snap_positions["borrower_lc"].str.lower()
    snap_assets = pd.read_csv(DATA / f"phase15_polygon_{window_name}_snapshot_assets.csv")
    snap_assets["borrower_lc"] = snap_assets["borrower_lc"].str.lower()

    positions["borrower_lc"] = positions["borrower"].str.lower()
    pos_in_snap = positions[positions["borrower_lc"].isin(snap_positions["borrower_lc"])].copy()
    print(f"  positives ALSO passing snapshot filter: {len(pos_in_snap):,}")

    pos_ids = set(pos_in_snap["borrower_lc"])
    pos_snap_positions = snap_positions[snap_positions["borrower_lc"].isin(pos_ids)].copy()
    pos_snap_assets = snap_assets[snap_assets["borrower_lc"].isin(pos_ids)].copy()
    return pos_snap_positions, pos_snap_assets


def load_negatives(window_name: str, positive_ids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    snap_positions = pd.read_csv(DATA / f"phase15_polygon_{window_name}_snapshot_positions.csv")
    snap_assets = pd.read_csv(DATA / f"phase15_polygon_{window_name}_snapshot_assets.csv")
    snap_positions["borrower_lc"] = snap_positions["borrower_lc"].str.lower()
    snap_assets["borrower_lc"] = snap_assets["borrower_lc"].str.lower()
    neg_pos = snap_positions[~snap_positions["borrower_lc"].isin(positive_ids)].copy()
    neg_assets = snap_assets[snap_assets["borrower_lc"].isin(neg_pos["borrower_lc"])].copy()
    return neg_pos, neg_assets


def score_group(
    positions_df: pd.DataFrame, assets_df: pd.DataFrame, symbol_map: dict[str, str], label: int, days: int = 7
) -> pd.DataFrame:
    rows = []
    for _, pos in positions_df.iterrows():
        bl = pos["borrower_lc"]
        wallet_assets = assets_df[assets_df["borrower_lc"] == bl]
        weighted, max_s = score_wallet(wallet_assets, symbol_map, days=days)
        rows.append(
            {
                "borrower_lc": bl,
                "hf": float(pos["reconstructed_hf"]),
                "total_col_usd": float(pos["total_col_usd"]),
                "total_debt_usd": float(pos["total_debt_usd"]),
                "n_col_assets": int(pos["clean_multi_asset_count"]),
                "score_weighted_7d": weighted,
                "score_max_7d": max_s,
                "hf_inv": 1.0 / max(float(pos["reconstructed_hf"]), 0.1),  # naive baseline
                "label": label,
            }
        )
    return pd.DataFrame(rows)


def process_window(window_name: str) -> dict:
    print(f"\n{'=' * 70}\n[benchmark/{window_name}]\n{'=' * 70}")
    symbol_map = load_symbol_map()

    pos_pos, pos_ass = load_positives_at_snapshot(window_name)
    positive_ids = set(pos_pos["borrower_lc"])
    print(f"  positives (scoring): {len(positive_ids):,}")

    neg_pos, neg_ass = load_negatives(window_name, positive_ids)
    print(f"  negatives raw pool: {len(neg_pos):,}")

    # HF bucket-stratified sampling — match positive HF distribution
    neg_pos["hf_bucket"] = neg_pos["reconstructed_hf"].apply(hf_bucket)
    pos_pos["hf_bucket"] = pos_pos["reconstructed_hf"].apply(hf_bucket)
    neg_sampled = stratified_sample_negatives(neg_pos, pos_pos, ratio=NEGATIVES_PER_POSITIVE)
    print(
        f"  negatives sampled: {len(neg_sampled):,} "
        f"(target {NEGATIVES_PER_POSITIVE}× positives = {NEGATIVES_PER_POSITIVE * len(positive_ids)})"
    )

    pos_scored = score_group(pos_pos, pos_ass, symbol_map, label=1)
    neg_scored = score_group(
        neg_sampled, neg_ass[neg_ass["borrower_lc"].isin(neg_sampled["borrower_lc"])], symbol_map, label=0
    )
    df = pd.concat([pos_scored, neg_scored], ignore_index=True)

    labels = df["label"].to_numpy()
    result = {
        "window": window_name,
        "n_positives": int(labels.sum()),
        "n_negatives": int(len(labels) - labels.sum()),
        "base_rate": float(labels.mean()),
        "brier_baseline": brier(np.full_like(labels, labels.mean(), dtype=float), labels),
        "pos_hf_mean": float(df[df["label"] == 1]["hf"].mean()),
        "neg_hf_mean": float(df[df["label"] == 0]["hf"].mean()),
    }
    for col in ["score_weighted_7d", "score_max_7d", "hf_inv"]:
        s = df[col].to_numpy()
        result[f"auc_{col}"] = auc_mann_whitney(s, labels)
        result[f"brier_{col}"] = brier(np.clip(s, 0.0, 1.0), labels)
        result[f"pos_mean_{col}"] = float(s[labels == 1].mean())
        result[f"neg_mean_{col}"] = float(s[labels == 0].mean())
    print(json.dumps(result, indent=2))

    (DATA / f"phase15_polygon_{window_name}_scored.csv").write_text(df.to_csv(index=False))
    (DATA / f"phase15_polygon_{window_name}_benchmark.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    all_results = {}
    for name in WINDOWS:
        all_results[name] = process_window(name)
    print("\n=== summary ===")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
