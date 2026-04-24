"""Build the killer chart: one visual that makes our thesis obvious in 5s.

Thesis: HF-inverse ranking misses multi-asset concentration risk that our
        vol-adjusted score catches. We complement HF, we don't replace it.

Design (per founder brief):
  X-axis: HF rank (position in HF-ascending ranking — "worst" HF first)
  Y-axis: liquidation outcome (1 = liquidated in window, 0 = survived)
  Colour: multi-asset (≥2 collateral) vs single-asset
  Overlay: our (score_max) top-K band vs HF-inverse top-K band

Data source: Phase 1.5 Polygon pilot — both windows concatenated.
Writes docs/images/thesis_chart.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from phase15_decision_analysis import build_universe  # noqa: E402

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "docs" / "images" / "thesis_chart.png"


def load_window(window: str) -> pd.DataFrame:
    liqs = DATA / f"clean_multichain_{window}_positions_dedup.csv"
    uni = build_universe(window, real_world=True, liqs_source=liqs)
    uni["window"] = window
    return uni


def main() -> None:
    aug = load_window("aug2024")
    ftx = load_window("ftx_nov2022")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    fig.suptitle("HF ranking misses multi-asset concentration risk — we cover the gap", fontsize=14, fontweight="bold")

    for ax, df, title in [
        (axes[0], aug, "Aug 2024 (yen-carry unwind)"),
        (axes[1], ftx, "Nov 2022 (FTX collapse)"),
    ]:
        # Rank by HF ascending — worst HF first (i.e. what an HF-inv bot watches first)
        ranked = df.sort_values("hf", ascending=True).reset_index(drop=True)
        ranked["hf_rank"] = np.arange(1, len(ranked) + 1)
        ranked["is_multi"] = ranked["n_col_assets"] >= 2

        # Scatter: each wallet placed at its HF rank, y = 1 if liquidated else 0
        # Jitter the y so single- and multi-asset don't overlap on 0/1 lines
        y = ranked["label"].astype(float).to_numpy()
        jitter = np.where(ranked["is_multi"], 0.06, -0.06)
        y_plot = y + jitter + np.random.default_rng(42).uniform(-0.02, 0.02, len(y))

        # Colour by multi/single asset
        colors = np.where(ranked["is_multi"], "#d62728", "#1f77b4")  # red / blue
        sizes = np.where(ranked["label"] == 1, 18, 6)
        ax.scatter(ranked["hf_rank"], y_plot, c=colors, s=sizes, alpha=0.55, linewidths=0)

        # Overlay: our score_max top-K band (highlight boxes)
        k_our = 50
        # Which HF ranks fall into our top-50 by score_max?
        our_top = ranked.sort_values("score_max_7d", ascending=False).head(k_our)
        our_hf_ranks = our_top["hf_rank"].to_numpy()
        # Strip plot under y=0 showing where our top-K picks sit in HF-rank space
        ax.scatter(
            our_hf_ranks,
            np.full_like(our_hf_ranks, -0.18, dtype=float),
            marker="|",
            s=80,
            color="#2ca02c",
            alpha=0.8,
            label=f"our top-{k_our} (score_max)",
        )
        # HF top-50 band (bottom of plot)
        ax.axvspan(0.5, k_our + 0.5, color="#ff7f0e", alpha=0.10, label=f"HF top-{k_our} (HF-inverse)")

        # Count liquidations in each band
        hf_hits = int(ranked.head(k_our)["label"].sum())
        our_hits = int(our_top["label"].sum())
        multi_share_our = our_top["is_multi"].mean() * 100
        multi_share_hf = ranked.head(k_our)["is_multi"].mean() * 100

        stats = (
            f"Top-{k_our} hits\n"
            f"HF-inv: {hf_hits}  (multi-asset: {multi_share_hf:.0f}%)\n"
            f"ours:   {our_hits}  (multi-asset: {multi_share_our:.0f}%)"
        )
        ax.text(
            0.98,
            0.65,
            stats,
            transform=ax.transAxes,
            ha="right",
            va="top",
            family="monospace",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85, edgecolor="#aaa"),
        )

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("HF rank (ascending — lowest HF first)")
        ax.set_ylim(-0.35, 1.35)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["survived", "liquidated"])
        ax.grid(True, axis="x", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    # Shared legend for colour coding
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#d62728", label="multi-asset wallet (≥2 collateral)"),
        Patch(facecolor="#1f77b4", label="single-asset wallet"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=10, frameon=False
    )

    axes[0].set_ylabel("outcome (7-day window)")
    plt.tight_layout(rect=(0, 0.03, 1, 0.96))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=120, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
