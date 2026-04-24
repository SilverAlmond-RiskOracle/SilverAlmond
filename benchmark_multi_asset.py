"""
benchmark_multi_asset.py — The existential test for the simulation engine.

Loads multi-asset portfolio data from Dune (pulled by dune_multi_asset.py)
and answers: does the full Monte Carlo simulation catch liquidation cases
that simple per-asset closed-form scoring misses?

For each multi-asset wallet:
  1. Simple score: max of per-asset vol_adj_dtl  (closed-form, <1ms)
  2. Sum score:    weighted sum of per-asset vol_adj_dtl
  3. Full sim:     engine with cascade, correlation, borrow-side dynamics

Metrics:
  - AUC-ROC against binary was_liquidated
  - Brier score (calibration)
  - Case analysis: wallets where simple said "low risk" but got liquidated

If simulation AUC > simple AUC by ≥0.03: Pro tier justified.
If not: simulation adds no ranking value for real portfolios.
"""

import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.special import expit  # noqa: F401
from scipy.stats import norm, spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from dune_multi_asset import ASSET_META
from simulation_engine import AlmondRiskEngine

OUT = pathlib.Path("data")

# Default metadata for unknown assets
DEFAULT_LT = 0.780  # conservative mid-range
DEFAULT_VOL = 0.70  # moderate crypto vol

# ── Data files ───────────────────────────────────────────────────────────────
DATA_FILES = [
    ("v2_may_2021", "data/multi_asset_v2_may_2021.csv", "2025_correction", "May 2021"),
    ("v2_june_2022", "data/multi_asset_v2_june_2022.csv", "2022_crash", "June 2022"),
    ("v2_nov_2022", "data/multi_asset_v2_nov_2022.csv", "2025_correction", "Nov 2022"),
    ("v3_aug_2024", "data/multi_asset_v3_aug_2024.csv", "2022_crash", "Aug 2024"),
]


# ── Scoring functions ────────────────────────────────────────────────────────


def vol_adj_dtl(ltv: float, lt: float, vol: float, days: int = 7) -> float:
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


def get_asset_meta(asset_address: str) -> dict:
    """Look up LT and vol for an asset address."""
    addr = str(asset_address).lower()
    if addr in ASSET_META:
        return ASSET_META[addr]
    return {"symbol": addr[:10], "lt": DEFAULT_LT, "vol": DEFAULT_VOL}


def auc_roc(scores: list[float], labels: list[int]) -> float:
    """AUC-ROC via Mann-Whitney U statistic."""
    paired = list(zip(scores, labels))
    paired.sort(key=lambda x: x[0], reverse=True)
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


# ── Portfolio construction ───────────────────────────────────────────────────


def build_portfolios(df: pd.DataFrame) -> list[dict]:
    """Group per-asset rows into per-user portfolios."""
    portfolios = []
    for user_addr, group in df.groupby("user_addr"):
        positions = []
        total_col = group["collateral_usd"].sum()
        total_debt = group["total_debt_usd"].iloc[0]
        was_liq = int(group["was_liquidated"].iloc[0])

        for _, row in group.iterrows():
            addr = str(row["asset_address"]).lower()
            meta = get_asset_meta(addr)
            col_usd = float(row["collateral_usd"])
            # Allocate debt proportionally by collateral weight
            weight = col_usd / total_col if total_col > 0 else 1.0 / len(group)
            asset_debt = total_debt * weight

            positions.append(
                {
                    "asset": meta["symbol"],
                    "asset_address": addr,
                    "current_price": col_usd,
                    "annual_vol": meta["vol"],
                    "borrowed_usd": asset_debt,
                    "liquidation_threshold": meta["lt"],
                    "venue": "aave_v3",
                    "weight": weight,
                    "lt": meta["lt"],
                    "vol": meta["vol"],
                    "ltv": asset_debt / col_usd if col_usd > 0 else 1.0,
                }
            )

        portfolios.append(
            {
                "user_addr": str(user_addr),
                "positions": positions,
                "n_assets": len(positions),
                "total_col_usd": total_col,
                "total_debt_usd": total_debt,
                "was_liquidated": was_liq,
            }
        )
    return portfolios


# ── Scoring ──────────────────────────────────────────────────────────────────


def score_simple_max(portfolio: dict) -> float:
    """Max of per-asset vol-adj DTL scores."""
    scores = []
    for pos in portfolio["positions"]:
        scores.append(vol_adj_dtl(pos["ltv"], pos["lt"], pos["vol"]))
    return max(scores) if scores else 0.0


def score_simple_weighted(portfolio: dict) -> float:
    """Weighted sum of per-asset vol-adj DTL scores."""
    total = 0.0
    for pos in portfolio["positions"]:
        total += pos["weight"] * vol_adj_dtl(pos["ltv"], pos["lt"], pos["vol"])
    return total


def score_engine(portfolio: dict, engine: AlmondRiskEngine, regime: str) -> float:
    """Full simulation engine score (liq probability 7d)."""
    # Build engine-compatible position list
    engine_positions = []
    for pos in portfolio["positions"]:
        engine_positions.append(
            {
                "asset": pos["asset"],
                "current_price": pos["current_price"],
                "annual_vol": pos["vol"],
                "borrowed_usd": pos["borrowed_usd"],
                "liquidation_threshold": pos["lt"],
                "venue": "aave_v3",
                "weight": pos["weight"],
            }
        )
    try:
        result = engine.run_risk_score(engine_positions, regime=regime)
        return result["liquidation_probability_7d"]
    except Exception as e:
        print(f"    [WARN] Engine error for {portfolio['user_addr']}: {e}")
        return 0.0


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    engine = AlmondRiskEngine(num_paths=5000, chunk_size=200, seed=42)

    all_event_results = []
    case_studies = []  # Wallets where simple missed but sim caught

    for event_key, data_path, regime, label in DATA_FILES:
        path = pathlib.Path(data_path)
        if not path.exists():
            print(f"\n[SKIP] {label} — {data_path} not found. Run dune_multi_asset.py first.")
            continue

        print(f"\n{'=' * 70}")
        print(f"  {label}  [regime: {regime}]")
        print(f"{'=' * 70}")

        df = pd.read_csv(path)
        portfolios = build_portfolios(df)
        n_users = len(portfolios)
        n_liq = sum(1 for p in portfolios if p["was_liquidated"])
        print(f"  {n_users} multi-asset wallets ({n_liq} liquidated, rate={n_liq / n_users:.1%})")
        print(f"  Avg assets per wallet: {np.mean([p['n_assets'] for p in portfolios]):.1f}")

        if n_liq == 0 or n_users - n_liq == 0:
            print("  [SKIP] Need both liquidated and non-liquidated wallets for AUC.")
            continue

        # Score all portfolios
        simple_max_scores = []
        simple_wt_scores = []
        engine_scores = []
        labels_list = []

        print(f"  Scoring {n_users} portfolios...", end="", flush=True)
        for i, port in enumerate(portfolios):
            if (i + 1) % 50 == 0:
                print(f" {i + 1}", end="", flush=True)

            simple_max_scores.append(score_simple_max(port))
            simple_wt_scores.append(score_simple_weighted(port))
            engine_scores.append(score_engine(port, engine, regime))
            labels_list.append(port["was_liquidated"])
        print(" done.")

        # Metrics
        methods = {
            "Simple (max DTL)": simple_max_scores,
            "Simple (wtd DTL)": simple_wt_scores,
            "Full simulation": engine_scores,
        }

        print(f"\n  {'Method':<22}  {'AUC-ROC':>8}  {'Brier':>8}  {'Spearman':>9}")
        print(f"  {'-' * 54}")

        event_metrics = {"event": event_key, "label": label, "n_users": n_users, "n_liq": n_liq}

        for name, scores in methods.items():
            auc = auc_roc(scores, labels_list)
            br = brier(scores, labels_list)
            rho, _ = spearmanr(scores, labels_list)
            print(f"  {name:<22}  {auc:>8.4f}  {br:>8.4f}  {rho:>+9.4f}")
            event_metrics[f"auc_{name}"] = round(auc, 4)
            event_metrics[f"brier_{name}"] = round(br, 4)
            event_metrics[f"spearman_{name}"] = round(float(rho), 4)

        all_event_results.append(event_metrics)

        # ── Case analysis: where did simple miss? ────────────────────────────
        # Find wallets where simple score < median but was liquidated
        median_simple = np.median(simple_max_scores)
        median_engine = np.median(engine_scores)

        for port, s_score, e_score in zip(portfolios, simple_max_scores, engine_scores):
            if port["was_liquidated"] and s_score < median_simple and e_score > median_engine:
                assets_str = ", ".join(f"{p['asset']}({p['weight']:.0%})" for p in port["positions"])
                case_studies.append(
                    {
                        "event": label,
                        "user": port["user_addr"][:10] + "...",
                        "assets": assets_str,
                        "n_assets": port["n_assets"],
                        "simple_score": round(s_score, 4),
                        "engine_score": round(e_score, 4),
                        "total_debt": round(port["total_debt_usd"], 0),
                    }
                )

    # ── Aggregate results ────────────────────────────────────────────────────
    if not all_event_results:
        print("\n\n  No data files found. Run dune_multi_asset.py first to pull Dune data.")
        print("  Command: uv run python dune_multi_asset.py")
        print("\n  This requires a DUNE_API_KEY in your .env file.")
        return

    print(f"\n\n{'=' * 70}")
    print("  AGGREGATE — Multi-Asset Portfolio Validation")
    total_users = sum(r["n_users"] for r in all_event_results)
    total_liq = sum(r["n_liq"] for r in all_event_results)
    print(f"  {total_users} wallets across {len(all_event_results)} events ({total_liq} liquidated)")
    print(f"{'=' * 70}")

    method_keys = ["Simple (max DTL)", "Simple (wtd DTL)", "Full simulation"]
    print(f"\n  {'Method':<22}  {'Avg AUC':>8}  {'Avg Brier':>10}")
    print(f"  {'-' * 44}")
    for name in method_keys:
        vals = [r.get(f"auc_{name}", float("nan")) for r in all_event_results]
        valid = [v for v in vals if not np.isnan(v)]
        avg_auc = np.mean(valid) if valid else float("nan")
        vals_b = [r.get(f"brier_{name}", float("nan")) for r in all_event_results]
        valid_b = [v for v in vals_b if not np.isnan(v)]
        avg_brier = np.mean(valid_b) if valid_b else float("nan")
        marker = " ◄" if name == "Full simulation" else ""
        print(f"  {name:<22}  {avg_auc:>8.4f}  {avg_brier:>10.4f}{marker}")

    # Delta
    auc_simple = np.mean([r["auc_Simple (max DTL)"] for r in all_event_results if "auc_Simple (max DTL)" in r])
    auc_full = np.mean([r["auc_Full simulation"] for r in all_event_results if "auc_Full simulation" in r])
    delta_auc = float(auc_full - auc_simple)

    print(f"\n  ΔAUC (Full sim − Simple max): {delta_auc:+.4f}")

    if delta_auc >= 0.03:
        print("  ✓ VERDICT: Simulation adds meaningful ranking value for multi-asset portfolios.")
        print("    Pro tier is JUSTIFIED.")
    elif delta_auc >= 0.01:
        print("  ~ VERDICT: Marginal improvement. Simulation has some value but may not justify pricing.")
    else:
        print("  ✗ VERDICT: Simulation adds NO ranking value over per-asset closed-form scoring.")
        print("    Pro tier is NOT justified by ranking alone.")
        print("    Remaining value: Shapley attribution, sensitivity analysis, cascade LGD quantification.")

    # ── Case studies ─────────────────────────────────────────────────────────
    if case_studies:
        print(f"\n  ── CASE STUDIES: Simple missed, simulation caught ({len(case_studies)} cases) ──")
        for case in case_studies[:10]:  # show top 10
            print(f"    {case['event']}: {case['user']} ({case['n_assets']} assets: {case['assets']})")
            print(
                f"      Simple={case['simple_score']:.4f}  Engine={case['engine_score']:.4f}  "
                f"Debt=${case['total_debt']:,.0f}"
            )
    else:
        print("\n  No case studies found where simulation caught what simple missed.")
        print("  This suggests per-asset closed-form scoring is sufficient even for multi-asset portfolios.")

    # ── Save ─────────────────────────────────────────────────────────────────
    output = {
        "description": "Multi-asset portfolio simulation validation",
        "total_wallets": total_users,
        "total_liquidated": total_liq,
        "events": all_event_results,
        "delta_auc": round(delta_auc, 4),
        "case_studies": case_studies[:20],
    }
    out_path = OUT / "benchmark_multi_asset_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
