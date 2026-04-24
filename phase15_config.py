"""Phase 1.5 Polygon Pilot — window and filter configuration.

Strict design per 2026-04-19 spec:
  - Score every wallet at exactly t0 - T (snapshot). No "latest state" or
    "closest block" — same snapshot block for positives and negatives.
  - Filter at snapshot: HF ∈ [1.0, 1.4], ≥2 collateral assets with >5% weight.
  - Positive = liquidated in [t0-7d, t0]. Negative = not liquidated in that window.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    name: str
    snapshot_ts: str  # ISO UTC — the t0 - T moment at which we score everyone
    prediction_end_ts: str  # t0 — end of the 7-day observation window
    snapshot_block: int  # Polygon block closest to snapshot_ts (set after lookup)


# Aave V3 canonical Pool proxy address (same on Polygon, Arbitrum, Optimism, Base)
AAVE_V3_POOL = "0x794a61358d6845594f94dc1db02a252b5b4814ad"

# Event topic0 hashes
BORROW_TOPIC0 = "0xb3d084820fb1a9decffb176436bd02558d15fac9b0ddfed8c465bc7359d7dce0"
SUPPLY_TOPIC0 = "0x2b627736bca15cd5381dcf80b0bf11fd197d01a037c52b927a881a10fb73ba61"

# Filter thresholds (tight, per spec)
HF_MIN = 1.0
HF_MAX = 1.4
MIN_MULTI_ASSET_COUNT = 2  # ≥2 collateral assets with >5% weight
MIN_ASSET_WEIGHT = 0.05  # 5% threshold (matches Phase 1.3 definition)
MIN_TOTAL_COLLATERAL_USD = 100.0  # noise floor — matches Phase 1.3

# Sampling
NEGATIVES_PER_POSITIVE = 3  # 3× negatives, stratified by HF bucket

# Candidate lookback for Allium discovery (before snapshot)
CANDIDATE_LOOKBACK_DAYS = 180

# ── Windows ──────────────────────────────────────────────────────────────
# Window 1: Aug 2024 yen-carry unwind
# t0 = 2024-08-08 (end of crash aftermath), snapshot t0-7d = 2024-08-01
# Snapshot block will be filled in by phase15_polygon_population.py via block lookup
WINDOW_AUG2024 = Window(
    name="aug2024",
    snapshot_ts="2024-08-01T00:00:00+00:00",
    prediction_end_ts="2024-08-08T00:00:00+00:00",
    snapshot_block=0,  # filled in by block-timestamp lookup
)

# Window 2: FTX collapse (Nov 2022). Chosen over USDC depeg because FTX is a
# broad systemic / multi-asset shock — stresses the model's vol-adjusted edge.
# Cascade peaked Nov 8-11 2022 (FTX solvency revelation → BTC/ETH/AAVE/etc drop).
# t0 = 2022-11-10, snapshot t0-7d = 2022-11-03.
WINDOW_FTX_NOV2022 = Window(
    name="ftx_nov2022",
    snapshot_ts="2022-11-03T00:00:00+00:00",
    prediction_end_ts="2022-11-10T00:00:00+00:00",
    snapshot_block=0,
)

WINDOWS: dict[str, Window] = {
    "aug2024": WINDOW_AUG2024,
    "ftx_nov2022": WINDOW_FTX_NOV2022,
}
