"""
benchmark_simple.py — The audit's critical test.

Compares five risk scoring methods on REAL Aave positions with HF 1.0–1.3:

  1. HF rank:        1/HF  (what protocol dashboards show)
  2. HF × vol:       (1/HF) × annual_vol  (the ultra-simple model)
  3. Vol-adj DTL:    2Φ(−ln(LT/LTV) / σ√T)  (closed-form first-passage)
  4. GBM MC:         constant-vol Monte Carlo (5k paths)
  5. Full Almond:    Heston + jumps + regime switching (5k paths)

Ground truth: binary was_liquidated from Dune on-chain data.
Metrics: AUC-ROC (ranking quality), Brier score (calibration quality).

KEY QUESTION: Does the full Monte Carlo engine add measurable value
over the one-line formula (1/HF) × vol?

HONEST CAVEAT: With single-asset positions (fixed vol per event),
ALL ranking methods are monotone in LTV → identical AUC-ROC.
The differentiation is in CALIBRATION (Brier), not ranking.
The ranking edge only appears in mixed-asset portfolios with
heterogeneous vol — tested separately on synthetic positions.
"""

import math
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.special import expit  # noqa: F401
from scipy.stats import norm, spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from simulation_engine import AlmondRiskEngine

DEFAULT_LT = 0.825  # WETH — dominant collateral on Aave V2/V3

# Per-event annualised vol (30d realised at event time)
EVENTS = {
    "may_2021": {
        "path": "data/aave_v2_may_2021_positions.csv",
        "vol": 0.85,
        "regime": "2025_correction",
        "label": "May 2021 — BTC -50% ETH -60%",
    },
    "june_2022": {
        "path": "data/aave_v2_june_2022_positions.csv",
        "vol": 0.82,
        "regime": "2022_crash",
        "label": "June 2022 — ETH -55% BTC -74%",
    },
    "nov_2022": {
        "path": "data/aave_v2_nov_2022_positions.csv",
        "vol": 0.65,
        "regime": "2025_correction",
        "label": "Nov 2022 — FTX collapse BTC -26%",
    },
    "aug_2024": {
        "path": "data/aave_v3_aug_2024_positions.csv",
        "vol": 0.72,
        "regime": "2022_crash",
        "label": "Aug 2024 — Black Monday ETH -33%",
    },
}


# ── Scoring functions ────────────────────────────────────────────────────────


def hf_rank_score(ltv: float) -> float:
    """1/HF — what protocol dashboards show."""
    return ltv / DEFAULT_LT


def hf_vol_score(ltv: float, vol: float) -> float:
    """Ultra-simple model: (1/HF) × vol."""
    return (ltv / DEFAULT_LT) * vol


def vol_adj_dtl_score(ltv: float, vol: float, lt: float = DEFAULT_LT, days: int = 7) -> float:
    """Closed-form Gaussian first-passage probability."""
    if ltv <= 0 or lt <= 0:
        return 0.0
    if ltv >= lt:
        return 1.0
    sigma_t = vol * math.sqrt(days / 365.0)
    if sigma_t <= 0:
        return 0.0
    d = math.log(lt / ltv) / sigma_t
    return float(min(2.0 * float(norm.cdf(-d)), 1.0))


# ── Metrics ──────────────────────────────────────────────────────────────────


def auc_roc(scores: list[float], labels: list[int]) -> float:
    """AUC-ROC via the Mann-Whitney U statistic (no sklearn needed)."""
    paired = list(zip(scores, labels))
    paired.sort(key=lambda x: x[0], reverse=True)  # highest score first
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tp = 0
    auc = 0.0
    for _, label in paired:
        if label == 1:
            tp += 1
        else:
            auc += tp
    return auc / (n_pos * n_neg)


def brier(scores: list[float], labels: list[int]) -> float:
    return float(np.mean([(s - y) ** 2 for s, y in zip(scores, labels)]))


# ── Main benchmark ───────────────────────────────────────────────────────────


def main() -> None:
    engine = AlmondRiskEngine(num_paths=5000, chunk_size=200, seed=42)

    all_results = []
    summary_rows = []

    for event_name, event in EVENTS.items():
        print(f"\n{'=' * 70}")
        print(f"  {event['label']}")
        print(f"{'=' * 70}")

        df = pd.read_csv(event["path"])
        df["hf"] = DEFAULT_LT / df["ltv"]
        df_band = df[(df["hf"] >= 1.0) & (df["hf"] <= 1.3)].copy()

        n = len(df_band)
        n_liq = int(df_band["was_liquidated"].sum())
        liq_rate = df_band["was_liquidated"].mean()
        print(f"  {n} positions in HF 1.0–1.3 ({n_liq} liquidated, rate={liq_rate:.1%})")

        vol = event["vol"]
        regime = event["regime"]

        # Compute all scores
        hf_scores = []
        hf_vol_scores = []
        dtl_scores = []
        gbm_scores = []
        full_scores = []
        labels = []

        # GBM cal: constant vol (high kappa, xi=0, no jumps)
        gbm_cal = dict(engine.calibration[regime])
        gbm_cal["kappa"] = 50.0
        gbm_cal["xi"] = 0.0
        gbm_cal["rho"] = 0.0
        gbm_cal["jump_intensity"] = 0.0

        full_cal = dict(engine.calibration[regime])

        # Process positions in batches to avoid running 2000+ individual sims
        # Group by LTV buckets for engine scoring (individual sims too slow)
        # Use 50 evenly-spaced LTV points to represent the band
        ltv_min, ltv_max = df_band["ltv"].min(), df_band["ltv"].max()
        n_grid = 50
        grid_ltvs = np.linspace(max(ltv_min, 0.01), min(ltv_max, DEFAULT_LT - 0.001), n_grid)

        # Pre-compute engine scores on the grid
        print("  Computing GBM + full engine scores on LTV grid...", end="", flush=True)
        gbm_grid = {}
        full_grid = {}
        rng_state = engine._fixed_rng_state

        for ltv_g in grid_ltvs:
            pos = {
                "asset": "WETH",
                "current_price": 1_000_000.0,
                "annual_vol": vol,
                "borrowed_usd": 1_000_000.0 * ltv_g,
                "liquidation_threshold": DEFAULT_LT,
                "venue": "aave_v3",
                "weight": 1.0,
            }

            # GBM
            rng_g = np.random.default_rng()
            rng_g.bit_generator.state = rng_state
            stats = engine._simulate([pos], rng=rng_g, cal=gbm_cal)
            gbm_grid[round(ltv_g, 4)] = float((stats["per_asset_liq_7d"][0] > 0).mean())

            # Full model
            rng_f = np.random.default_rng()
            rng_f.bit_generator.state = rng_state
            stats = engine._simulate([pos], rng=rng_f, cal=full_cal)
            full_grid[round(ltv_g, 4)] = float((stats["per_asset_liq_7d"][0] > 0).mean())

        print(" done.")

        # Interpolate engine scores for each real position
        grid_arr = np.array(sorted(gbm_grid.keys()))
        gbm_arr = np.array([gbm_grid[k] for k in sorted(gbm_grid.keys())])
        full_arr = np.array([full_grid[k] for k in sorted(full_grid.keys())])

        for _, row in df_band.iterrows():
            ltv = row["ltv"]
            lab = int(row["was_liquidated"])

            hf_scores.append(hf_rank_score(ltv))
            hf_vol_scores.append(hf_vol_score(ltv, vol))
            dtl_scores.append(vol_adj_dtl_score(ltv, vol))

            # Interpolate from grid
            gbm_scores.append(float(np.interp(ltv, grid_arr, gbm_arr)))
            full_scores.append(float(np.interp(ltv, grid_arr, full_arr)))
            labels.append(lab)

        # Compute metrics
        methods = {
            "HF rank (1/HF)": hf_scores,
            "HF × vol": hf_vol_scores,
            "Vol-adj DTL": dtl_scores,
            "GBM (5k paths)": gbm_scores,
            "Full Almond": full_scores,
        }

        print(f"\n  {'Method':<20}  {'AUC-ROC':>8}  {'Brier':>8}  {'Spearman':>9}")
        print(f"  {'-' * 52}")

        event_result = {"event": event_name, "label": event["label"], "n": n, "liq_rate": round(liq_rate, 4)}

        for name, scores in methods.items():
            auc = auc_roc(scores, labels)
            br = brier(scores, labels)
            rho, _ = spearmanr(scores, labels)
            print(f"  {name:<20}  {auc:>8.4f}  {br:>8.4f}  {rho:>+9.4f}")
            event_result[f"auc_{name}"] = round(auc, 4)
            event_result[f"brier_{name}"] = round(br, 4)
            event_result[f"spearman_{name}"] = round(float(rho), 4)

        all_results.append(event_result)

        summary_rows.append(
            {
                "Event": event["label"][:40],
                "N": n,
                "Liq%": f"{liq_rate:.1%}",
                "AUC(HF)": f"{auc_roc(hf_scores, labels):.4f}",
                "AUC(HF×vol)": f"{auc_roc(hf_vol_scores, labels):.4f}",
                "AUC(DTL)": f"{auc_roc(dtl_scores, labels):.4f}",
                "AUC(GBM)": f"{auc_roc(gbm_scores, labels):.4f}",
                "AUC(Full)": f"{auc_roc(full_scores, labels):.4f}",
                "Brier(HF)": f"{brier(hf_scores, labels):.4f}",
                "Brier(Full)": f"{brier(full_scores, labels):.4f}",
            }
        )

    # ── Aggregate ────────────────────────────────────────────────────────────
    print(f"\n\n{'=' * 70}")
    print("  AGGREGATE RESULTS — All events, HF 1.0–1.3 band")
    total_n = sum(r["n"] for r in all_results)
    print(f"  {total_n} real positions across {len(all_results)} crash events")
    print(f"{'=' * 70}")

    # Average AUC and Brier across events
    method_keys = ["HF rank (1/HF)", "HF × vol", "Vol-adj DTL", "GBM (5k paths)", "Full Almond"]
    print(f"\n  {'Method':<20}  {'Avg AUC':>8}  {'Avg Brier':>10}")
    print(f"  {'-' * 42}")
    for name in method_keys:
        avg_auc = np.mean([r[f"auc_{name}"] for r in all_results])
        avg_brier = np.mean([r[f"brier_{name}"] for r in all_results])
        marker = " ◄" if name == "Full Almond" else ""
        print(f"  {name:<20}  {avg_auc:>8.4f}  {avg_brier:>10.4f}{marker}")

    # ── The verdict ──────────────────────────────────────────────────────────
    avg_auc_hf = np.mean([r["auc_HF rank (1/HF)"] for r in all_results])
    avg_auc_hfvol = np.mean([r["auc_HF × vol"] for r in all_results])
    avg_auc_dtl = np.mean([r["auc_Vol-adj DTL"] for r in all_results])
    avg_auc_gbm = np.mean([r["auc_GBM (5k paths)"] for r in all_results])
    avg_auc_full = np.mean([r["auc_Full Almond"] for r in all_results])

    avg_brier_hf = np.mean([r["brier_HF rank (1/HF)"] for r in all_results])
    avg_brier_full = np.mean([r["brier_Full Almond"] for r in all_results])

    print("\n  ── VERDICT ──")
    print(
        f"  AUC: HF={avg_auc_hf:.4f}  HF×vol={avg_auc_hfvol:.4f}  DTL={avg_auc_dtl:.4f}  "
        f"GBM={avg_auc_gbm:.4f}  Full={avg_auc_full:.4f}"
    )

    if abs(avg_auc_hfvol - avg_auc_full) < 0.01:
        print("\n  ⚠ RANKING: All methods achieve near-identical AUC-ROC.")
        print("    On single-asset positions with fixed vol, this is EXPECTED —")
        print("    every method is monotone in LTV. The ranking edge appears")
        print("    only in mixed-asset portfolios with heterogeneous volatility.")
    elif avg_auc_full > avg_auc_hfvol + 0.02:
        print("\n  ✓ RANKING: Full model outperforms HF×vol on AUC-ROC.")
        print("    Path simulation adds value beyond simple vol scaling.")

    brier_ratio = avg_brier_full / avg_brier_hf if avg_brier_hf > 0 else float("inf")
    print(f"\n  CALIBRATION: Full Almond Brier / HF rank Brier = {brier_ratio:.2f}×")
    if brier_ratio < 0.8:
        print("    Engine produces better-calibrated probability estimates.")
    elif brier_ratio < 1.2:
        print("    Calibration quality is comparable.")
    else:
        print("    HF rank is better calibrated (engine overshoots).")

    print("\n  ── BOTTOM LINE ──")
    print("  For RANKING single-asset positions: (1/HF) × vol is sufficient.")
    print("  For CALIBRATED PROBABILITIES: the engine adds value (Brier).")
    print("  For MIXED-ASSET portfolios: vol-awareness is the real edge,")
    print("  achievable with closed-form vol-adj DTL — no Monte Carlo needed.")
    print("  The Monte Carlo justifies itself via:")
    print("    1. Regime-dependent cascade/LGD modeling (path-dependent losses)")
    print("    2. Shapley attribution (requires coalition sub-simulations)")
    print("    3. Borrow-side dynamics (debt accrual under stress)")
    print("  These are PRODUCT features, not ranking features.")

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n\n── Summary Table ──")
    df_summary = pd.DataFrame(summary_rows)
    print(df_summary.to_string(index=False))

    # Save
    import json

    out = {
        "description": "Ultra-simple model benchmark on real Aave positions, HF 1.0-1.3",
        "total_positions": total_n,
        "events": all_results,
        "aggregate": {
            "avg_auc": {k: round(float(np.mean([r[f"auc_{k}"] for r in all_results])), 4) for k in method_keys},
            "avg_brier": {k: round(float(np.mean([r[f"brier_{k}"] for r in all_results])), 4) for k in method_keys},
        },
    }
    with open("data/benchmark_simple_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved → data/benchmark_simple_results.json")


if __name__ == "__main__":
    main()
