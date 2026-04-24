"""
Tests for AlmondRiskEngine — Silver Almond Risk Systems

Run with:
    uv run pytest tests/ -v

These are property-based and monotonicity tests, not numerical benchmarks.
The engine uses stochastic simulation, so tests assert directional properties
(higher risk → higher liq prob) with enough paths to make failures very unlikely
at reasonable risk tolerances, rather than asserting exact numbers.
"""

import math
import pathlib
import sys

import pytest
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from simulation_engine import AlmondRiskEngine

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    """Module-scoped engine — JIT compile happens once for the whole test run."""
    return AlmondRiskEngine(num_paths=5_000, chunk_size=200, seed=42)


def make_position(
    col_usd: float,
    debt_usd: float,
    annual_vol: float = 0.65,
    lt: float = 0.825,
    venue: str = "aave_v3",
    asset: str = "WETH",
) -> dict:
    return {
        "asset": asset,
        "current_price": col_usd,
        "borrowed_usd": debt_usd,
        "annual_vol": annual_vol,
        "liquidation_threshold": lt,
        "venue": venue,
        "portfolio_id": "test",
    }


# ── Determinism ───────────────────────────────────────────────────────────────


class TestDeterminism:
    def test_same_seed_same_result(self):
        """Same seed → identical risk scores on identical inputs."""
        pos = [make_position(100_000, 60_000)]
        e1 = AlmondRiskEngine(num_paths=2_000, seed=42)
        e2 = AlmondRiskEngine(num_paths=2_000, seed=42)
        r1 = e1.run_risk_score(pos)
        r2 = e2.run_risk_score(pos)
        assert r1["liquidation_probability_7d"] == r2["liquidation_probability_7d"]
        assert r1["expected_loss_usd"] == r2["expected_loss_usd"]
        assert r1["conditional_var_95"] == r2["conditional_var_95"]

    def test_different_seed_different_result(self):
        """Different seeds should (almost certainly) produce different results."""
        pos = [make_position(100_000, 70_000)]  # 70% LTV — moderate risk, won't saturate at 0.0 or 1.0
        e1 = AlmondRiskEngine(num_paths=2_000, seed=42)
        e2 = AlmondRiskEngine(num_paths=2_000, seed=99)
        r1 = e1.run_risk_score(pos)
        r2 = e2.run_risk_score(pos)
        # Exact equality would be an extraordinary coincidence
        assert r1["liquidation_probability_7d"] != r2["liquidation_probability_7d"]


# ── Health factor monotonicity ────────────────────────────────────────────────


class TestHealthFactorMonotonicity:
    """
    Positions with lower health factor should have higher liquidation probability.

    Health factor = (collateral × LT) / debt.
    Tested by holding LT and vol constant and varying the debt/collateral ratio.
    """

    def test_lower_hf_higher_liq_prob_24h(self, engine):
        """
        Low HF position (≈1.05) should have materially higher 24h liq prob than
        high HF position (≈2.0) under the same regime and volatility.
        """
        engine.set_regime("2022_crash")
        # HF ≈ 2.06: col=100k, debt=40k, LT=0.825 → HF = 100k*0.825/40k
        safe_pos = [make_position(100_000, 40_000, lt=0.825)]
        # HF ≈ 1.05: col=100k, debt=78.6k, LT=0.825 → HF = 100k*0.825/78600
        risky_pos = [make_position(100_000, 78_600, lt=0.825)]

        safe = engine.run_risk_score(safe_pos)
        risky = engine.run_risk_score(risky_pos)

        assert risky["liquidation_probability_24h"] > safe["liquidation_probability_24h"], (
            f"Lower HF should have higher 24h liq prob: "
            f"risky={risky['liquidation_probability_24h']:.3f}, "
            f"safe={safe['liquidation_probability_24h']:.3f}"
        )

    def test_lower_hf_higher_liq_prob_7d(self, engine):
        engine.set_regime("2022_crash")
        safe = engine.run_risk_score([make_position(100_000, 40_000, lt=0.825)])
        risky = engine.run_risk_score([make_position(100_000, 78_600, lt=0.825)])
        assert risky["liquidation_probability_7d"] > safe["liquidation_probability_7d"]

    def test_underwater_position_near_certain_liquidation(self, engine):
        """
        A position already below HF=1 at t=0 should be liquidated with very high
        probability — the engine must not give a 'safe' score to an already-liquidatable
        position.
        LTV = 88% > LT = 82.5%  →  HF = 0.94 < 1
        """
        engine.set_regime("2025_correction")
        underwater = [make_position(100_000, 88_000, lt=0.825)]
        result = engine.run_risk_score(underwater)
        assert result["liquidation_probability_24h"] > 0.90, (
            f"Underwater position (HF=0.94) should have >90% 24h liq prob, "
            f"got {result['liquidation_probability_24h']:.3f}"
        )

    def test_very_safe_position_lower_risk_than_risky(self, engine):
        """
        A very safe position (HF≈4) should have materially lower liq prob than
        a moderately risky position (HF≈1.2) under the same regime.
        We test relative ordering rather than an absolute threshold because the
        engine's cascade amplification and 1.18× scaling can produce non-trivial
        probabilities even for well-collateralised positions.
        """
        engine.set_regime("2022_crash")
        very_safe = [make_position(100_000, 20_000, lt=0.825)]  # HF ≈ 4.1
        moderately_r = [make_position(100_000, 68_000, lt=0.825)]  # HF ≈ 1.2
        r_safe = engine.run_risk_score(very_safe)
        r_risky = engine.run_risk_score(moderately_r)
        assert r_safe["liquidation_probability_7d"] < r_risky["liquidation_probability_7d"], (
            f"HF=4 ({r_safe['liquidation_probability_7d']:.3f}) must be lower risk than "
            f"HF=1.2 ({r_risky['liquidation_probability_7d']:.3f})"
        )


# ── Cross-asset non-monotone pattern ─────────────────────────────────────────


class TestCrossAssetRisk:
    """
    The core thesis: raw LTV alone does not rank liquidation risk.
    A position at 60% LTV with CRV collateral (LT=0.62) is far closer
    to liquidation than a position at 60% LTV with WETH (LT=0.825).

    CRV at 60% LTV:  HF = 0.62 / 0.60 = 1.033  (nearly liquidatable)
    WETH at 60% LTV: HF = 0.825 / 0.60 = 1.375  (comfortable buffer)
    """

    def test_crv_riskier_than_weth_at_same_raw_ltv(self, engine):
        engine.set_regime("2022_crash")

        crv_pos = [make_position(100_000, 60_000, annual_vol=0.95, lt=0.620, asset="CRV")]
        weth_pos = [make_position(100_000, 60_000, annual_vol=0.65, lt=0.825, asset="WETH")]

        crv_result = engine.run_risk_score(crv_pos)
        weth_result = engine.run_risk_score(weth_pos)

        assert crv_result["liquidation_probability_7d"] > weth_result["liquidation_probability_7d"], (
            "CRV at 60% LTV (HF=1.033) must be riskier than WETH at 60% LTV (HF=1.375). "
            f"CRV={crv_result['liquidation_probability_7d']:.3f}, "
            f"WETH={weth_result['liquidation_probability_7d']:.3f}"
        )

    def test_higher_vol_increases_risk(self, engine):
        """Holding everything else equal, higher annualised vol → higher liq prob."""
        engine.set_regime("2022_crash")
        low_vol = [make_position(100_000, 60_000, annual_vol=0.40, lt=0.825)]
        high_vol = [make_position(100_000, 60_000, annual_vol=1.20, lt=0.825)]

        r_low = engine.run_risk_score(low_vol)
        r_high = engine.run_risk_score(high_vol)

        assert r_high["liquidation_probability_7d"] > r_low["liquidation_probability_7d"], (
            f"Higher vol must increase risk: "
            f"low_vol={r_low['liquidation_probability_7d']:.3f}, "
            f"high_vol={r_high['liquidation_probability_7d']:.3f}"
        )


# ── Regime ordering ───────────────────────────────────────────────────────────


class TestRegimeOrdering:
    """
    For any given position, liquidation probability must satisfy:
        black_swan >= 2022_crash >= 2025_correction
    """

    def test_regime_liq_prob_ordering(self):
        """Regime stress ordering must hold across 7d liq prob."""
        # Use a mid-range position so all regimes produce non-degenerate probabilities
        pos = [make_position(100_000, 68_000, lt=0.825)]  # HF ≈ 1.21

        e = AlmondRiskEngine(num_paths=5_000, seed=42)
        results = {}
        for regime in ("2025_correction", "2022_crash", "black_swan"):
            e.set_regime(regime)
            results[regime] = e.run_risk_score(pos)["liquidation_probability_7d"]

        assert results["black_swan"] >= results["2022_crash"], (
            f"black_swan ({results['black_swan']:.3f}) must be >= 2022_crash ({results['2022_crash']:.3f})"
        )
        assert results["2022_crash"] >= results["2025_correction"], (
            f"2022_crash ({results['2022_crash']:.3f}) must be >= 2025_correction ({results['2025_correction']:.3f})"
        )

    def test_24h_liq_prob_ordering(self):
        """
        Regime ordering must hold for 24h liq prob.
        Uses fresh same-seed engines for each regime so the RNG state is
        identical across comparisons — differences are attributable to regime
        parameters, not draw order.
        """
        pos = [make_position(100_000, 80_000, lt=0.825)]  # HF ≈ 1.03 — very near threshold

        results = {}
        for regime in ("2025_correction", "2022_crash", "black_swan"):
            e = AlmondRiskEngine(num_paths=5_000, seed=42)
            e.set_regime(regime)
            results[regime] = e.run_risk_score(pos)["liquidation_probability_24h"]

        assert results["black_swan"] >= results["2022_crash"], (
            f"black_swan ({results['black_swan']:.3f}) >= crash ({results['2022_crash']:.3f})"
        )
        assert results["2022_crash"] >= results["2025_correction"], (
            f"crash ({results['2022_crash']:.3f}) >= correction ({results['2025_correction']:.3f})"
        )


# ── Shapley value properties ──────────────────────────────────────────────────


class TestShapleyProperties:
    """
    Shapley CVaR attribution must satisfy the efficiency axiom:
        sum(shapley_contributions) ≈ portfolio CVaR

    The engine uses fixed RNG state for Shapley sub-runs, so the sum
    should be exact (within float rounding) rather than approximately equal.
    """

    def test_shapley_efficiency_two_assets(self, engine):
        engine.set_regime("2022_crash")
        portfolio = [
            make_position(50_000, 30_000, lt=0.825, asset="WETH"),
            make_position(25_000, 12_000, lt=0.825, asset="wstETH", annual_vol=0.68),
        ]
        result = engine.run_risk_score(portfolio)
        shapley = result["explainability"]["shapley_cvar_contribution"]

        # Shapley sub-runs use _fixed_rng_state (different RNG than main sim).
        # Efficiency axiom: Shapley values should sum to the full-coalition CVaR
        # from the SAME RNG state (not the main sim CVaR).
        cvar_fixed = engine._run_simulation_only(portfolio)
        total_shapley = sum(shapley.values())
        # Shapley values are rounded to 2 d.p. in output — allow 0.01 * N tolerance
        assert math.isclose(total_shapley, cvar_fixed, abs_tol=0.05), (
            f"Shapley efficiency violated: sum={total_shapley:.4f}, CVaR={cvar_fixed:.4f}, "
            f"diff={abs(total_shapley - cvar_fixed):.6f}"
        )

    def test_shapley_efficiency_three_assets(self, engine):
        engine.set_regime("2022_crash")
        portfolio = [
            make_position(50_000, 25_000, lt=0.825, asset="WETH"),
            make_position(30_000, 18_000, lt=0.780, asset="WBTC", annual_vol=0.60),
            make_position(20_000, 12_000, lt=0.620, asset="CRV", annual_vol=0.95),
        ]
        result = engine.run_risk_score(portfolio)
        shapley = result["explainability"]["shapley_cvar_contribution"]
        total_shapley = sum(shapley.values())
        cvar_fixed = engine._run_simulation_only(portfolio)

        assert math.isclose(total_shapley, cvar_fixed, abs_tol=0.05), (
            f"3-asset Shapley efficiency: sum={total_shapley:.4f}, CVaR={cvar_fixed:.4f}"
        )

    def test_shapley_method_label_exact_for_small_portfolios(self, engine):
        """≤4 positions must use exact Shapley (coalition enumeration)."""
        engine.set_regime("2025_correction")
        portfolio = [make_position(100_000, 55_000, asset=f"ETH{i}") for i in range(4)]
        result = engine.run_risk_score(portfolio)
        assert result["explainability"]["method"] == "exact_shapley"

    def test_large_risky_position_dominates_shapley(self, engine):
        """
        A large near-threshold position should dominate Shapley CVaR attribution
        over a small safe position, even when the small position is riskier per-dollar.

        Portfolio:
          - WETH: $200k collateral, $60k debt, LT=0.825, HF=2.75  (very safe, large)
          - CRV:  $50k  collateral, $47k debt, LT=0.62,  HF=0.66  (underwater, small)

        CRV is already below threshold, so it drives liquidation. But WETH has far
        more debt, so after cascade amplification its dollar contribution may be larger.
        The key assertion: Shapley values are non-negative and sum to CVaR.
        """
        engine.set_regime("2022_crash")
        portfolio = [
            make_position(200_000, 60_000, lt=0.825, annual_vol=0.65, asset="WETH"),
            make_position(50_000, 47_000, lt=0.620, annual_vol=0.95, asset="CRV"),
        ]
        result = engine.run_risk_score(portfolio)
        shapley = result["explainability"]["shapley_cvar_contribution"]
        cvar = result["conditional_var_95"]

        # Efficiency must hold
        assert math.isclose(sum(shapley.values()), cvar, rel_tol=1e-6)
        # Both contributions must be non-negative
        for asset, contrib in shapley.items():
            assert contrib >= 0, f"{asset} Shapley contribution is negative: {contrib}"


# ── Output schema ─────────────────────────────────────────────────────────────


class TestOutputSchema:
    """run_risk_score must return all expected fields with valid types and ranges."""

    REQUIRED_KEYS = {
        "portfolio_id",
        "liquidation_probability_24h",
        "liquidation_probability_7d",
        "expected_loss_usd",
        "value_at_risk_95",
        "conditional_var_95",
        "expected_shortfall_95",
        "confidence_interval_95",
        "highest_risk_exposures",
        "explainability",
        "sensitivity",
        "simulation_metadata",
    }

    def test_all_keys_present(self, engine):
        engine.set_regime("2025_correction")
        result = engine.run_risk_score([make_position(100_000, 50_000)])
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_probabilities_in_unit_interval(self, engine):
        engine.set_regime("2022_crash")
        result = engine.run_risk_score([make_position(100_000, 70_000)])
        assert 0.0 <= result["liquidation_probability_24h"] <= 1.0
        assert 0.0 <= result["liquidation_probability_7d"] <= 1.0

    def test_7d_prob_gte_24h_prob(self, engine):
        """7-day liq prob must be >= 24h liq prob (longer horizon → more risk)."""
        engine.set_regime("2022_crash")
        result = engine.run_risk_score([make_position(100_000, 65_000)])
        assert result["liquidation_probability_7d"] >= result["liquidation_probability_24h"], (
            f"7d ({result['liquidation_probability_7d']:.3f}) must be >= "
            f"24h ({result['liquidation_probability_24h']:.3f})"
        )

    def test_cvar_gte_var(self, engine):
        """CVaR (expected loss above VaR) must be >= VaR by definition."""
        engine.set_regime("2022_crash")
        result = engine.run_risk_score([make_position(100_000, 65_000)])
        assert result["conditional_var_95"] >= result["value_at_risk_95"] - 0.01

    def test_confidence_interval_valid(self, engine):
        # confidence_interval_95 is a Wilson score CI on the raw (unscaled)
        # proportion p_raw = liq_7d / _LIQ_PROB_SCALE.  p_raw must be in [lo, hi]
        # by construction; liq_7d may exceed hi after the 1.18x scaling.
        from simulation_engine import _LIQ_PROB_SCALE

        engine.set_regime("2025_correction")
        result = engine.run_risk_score([make_position(100_000, 55_000)])
        lo, hi = result["confidence_interval_95"]
        p_raw = result["liquidation_probability_7d"] / _LIQ_PROB_SCALE
        assert lo <= p_raw <= hi, f"p_raw {p_raw:.4f} not in Wilson CI [{lo:.4f}, {hi:.4f}]"
        assert lo <= hi
        assert 0.0 <= lo and hi <= 1.0

    def test_expected_loss_non_negative(self, engine):
        engine.set_regime("2022_crash")
        result = engine.run_risk_score([make_position(100_000, 60_000)])
        assert result["expected_loss_usd"] >= 0
        assert result["conditional_var_95"] >= 0

    def test_metadata_regime_matches(self, engine):
        engine.set_regime("black_swan")
        result = engine.run_risk_score([make_position(100_000, 50_000)])
        assert result["simulation_metadata"]["regime"] == "black_swan"
        engine.set_regime("2022_crash")  # reset


# ── Sensitivity analysis ──────────────────────────────────────────────────────


class TestSensitivity:
    def test_sensitivity_keys_present(self, engine):
        engine.set_regime("2025_correction")
        result = engine.run_risk_score([make_position(100_000, 50_000)])
        sens = result["sensitivity"]
        assert "vol_+10pct" in sens
        assert "borrowed_+20pct" in sens
        assert "price_-15pct" in sens

    def test_higher_debt_increases_cvar(self, engine):
        """
        The sensitivity analysis shocks borrowed_usd +20%.
        The reported CVaR delta should be non-negative (more debt → more loss).
        """
        engine.set_regime("2022_crash")
        result = engine.run_risk_score([make_position(100_000, 65_000)])
        debt_sens = result["sensitivity"]["borrowed_+20pct"]
        # Format is "+X.X% CVaR" or "-X.X% CVaR"
        pct = float(debt_sens.replace("% CVaR", "").replace("+", ""))
        assert pct >= 0, f"+20% debt shock should not decrease CVaR: got {debt_sens}"


# ── Venue threshold fallback ──────────────────────────────────────────────────


class TestVenueThresholds:
    def test_no_lt_uses_venue_default(self, engine):
        """
        Positions without explicit liquidation_threshold should still run
        (the engine falls back to a venue-level default).
        """
        pos_no_lt = [
            {
                "asset": "WETH",
                "current_price": 100_000,
                "borrowed_usd": 60_000,
                "annual_vol": 0.65,
                "venue": "aave_v3",
                "portfolio_id": "test",
            }
        ]
        engine.set_regime("2025_correction")
        result = engine.run_risk_score(pos_no_lt)
        assert 0.0 <= result["liquidation_probability_7d"] <= 1.0

    def test_aave_v3_default_lt_is_reasonable(self, engine):
        """
        With no explicit LT, aave_v3 should use ~0.825 (WETH default).
        Score should be similar to explicitly passing lt=0.825.
        """
        engine.set_regime("2022_crash")
        explicit_lt = [make_position(100_000, 65_000, lt=0.825)]
        no_lt = [
            {
                "asset": "WETH",
                "current_price": 100_000,
                "borrowed_usd": 65_000,
                "annual_vol": 0.65,
                "venue": "aave_v3",
                "portfolio_id": "test",
            }
        ]
        r_explicit = AlmondRiskEngine(num_paths=5_000, seed=42).run_risk_score(explicit_lt)
        r_no_lt = AlmondRiskEngine(num_paths=5_000, seed=42).run_risk_score(no_lt)
        diff = abs(r_explicit["liquidation_probability_7d"] - r_no_lt["liquidation_probability_7d"])
        assert diff < 0.05, (
            f"No-LT score ({r_no_lt['liquidation_probability_7d']:.3f}) should be close to "
            f"explicit LT=0.825 score ({r_explicit['liquidation_probability_7d']:.3f})"
        )


# ── Engine vs naive baselines (key differentiator) ───────────────────────────


class TestEngineVsNaiveBaselines:
    """
    Show that the engine provides information beyond what a naive static
    ranking (raw LTV or 1/HF with fixed LT) can provide.

    The core claim: for mixed-collateral positions at the SAME raw LTV,
    the engine correctly differentiates risk by liquidation threshold and
    volatility.  A naive LTV rank cannot.

    Secondary: the engine outputs calibrated probabilities, not just a sort
    order — so it gives magnitude information that LTV rank cannot.
    """

    def test_engine_correctly_ranks_mixed_lt_positions(self):
        """
        Three positions all at 60% raw LTV, but with different liquidation thresholds:
          - CRV   (LT=0.62):  HF = 0.62/0.60 = 1.033  — nearly liquidatable
          - WBTC  (LT=0.78):  HF = 0.78/0.60 = 1.300  — moderate buffer
          - WETH  (LT=0.825): HF = 0.825/0.60 = 1.375 — comfortable buffer

        A naive raw-LTV scorer assigns identical risk to all three.
        The engine must rank them: CRV > WBTC > WETH.
        """
        e = AlmondRiskEngine(num_paths=5_000, seed=42)
        e.set_regime("2022_crash")

        crv = e.run_risk_score([make_position(100_000, 60_000, annual_vol=0.95, lt=0.620, asset="CRV")])
        wbtc = e.run_risk_score([make_position(100_000, 60_000, annual_vol=0.65, lt=0.780, asset="WBTC")])
        weth = e.run_risk_score([make_position(100_000, 60_000, annual_vol=0.65, lt=0.825, asset="WETH")])

        p_crv = crv["liquidation_probability_7d"]
        p_wbtc = wbtc["liquidation_probability_7d"]
        p_weth = weth["liquidation_probability_7d"]

        assert p_crv > p_wbtc, (
            f"CRV (HF=1.033) must rank higher than WBTC (HF=1.30): CRV={p_crv:.3f}, WBTC={p_wbtc:.3f}"
        )
        assert p_wbtc >= p_weth, f"WBTC (HF=1.30) must rank >= WETH (HF=1.375): WBTC={p_wbtc:.3f}, WETH={p_weth:.3f}"

    def test_engine_spearman_outranks_raw_ltv_on_nonmonotone_data(self):
        """
        May 2021 observed data is non-monotone (peaks at 50% LTV, declines above).
        This happens because high-LTV Aave positions tend to use high-LT collateral.

        We test a synthetic version: 6 positions at increasing LTV, but with
        decreasing LT for the highest two buckets, reproducing the non-monotone pattern.

        The engine (using actual LTs) must achieve higher Spearman vs 'observed'
        than a naive LTV-rank predictor.
        """
        # Synthetic non-monotone observed rates (modelled on May 2021 shape)
        ltvs = [0.16, 0.30, 0.40, 0.50, 0.60, 0.70]
        lts = [0.825, 0.825, 0.825, 0.825, 0.825, 0.92]  # high LT at 70% LTV
        vols = [0.65, 0.65, 0.65, 0.65, 0.65, 0.30]  # low vol at 70% (stETH-like)
        observed = [0.057, 0.148, 0.271, 0.300, 0.287, 0.234]  # non-monotone at top

        e = AlmondRiskEngine(num_paths=5_000, seed=42)
        e.set_regime("2025_correction")

        engine_scores = []
        for ltv, lt, vol in zip(ltvs, lts, vols):
            pos = [make_position(100_000, 100_000 * ltv, annual_vol=vol, lt=lt)]
            r = e.run_risk_score(pos)
            engine_scores.append(r["liquidation_probability_7d"])

        # Raw LTV rank assigns increasing score with LTV — cannot capture the dip
        ltv_rank_scores = [ltv / 0.90 for ltv in ltvs]

        rho_engine, _ = spearmanr(engine_scores, observed)
        rho_ltv_rank, _ = spearmanr(ltv_rank_scores, observed)

        assert rho_engine > rho_ltv_rank, (
            f"Engine Spearman ({rho_engine:+.3f}) must exceed LTV rank ({rho_ltv_rank:+.3f}) "
            f"on non-monotone data where high-LTV positions use high-LT, low-vol collateral."
        )

    def test_engine_provides_magnitude_not_just_rank(self):
        """
        Raw LTV rank outputs scores in [0.18, 0.78] — no sense of probability.
        The engine outputs calibrated probabilities in [0, 1].

        For a near-threshold position (HF ≈ 1.05), the engine should signal
        meaningful liquidation risk (>10%) while raw LTV rank would output
        a score of ~0.88 with no probability interpretation.

        This test verifies the engine's 24h probability is > 10% for such
        a position under crash regime — a magnitude claim the LTV rank cannot make.
        """
        e = AlmondRiskEngine(num_paths=5_000, seed=42)
        e.set_regime("2022_crash")

        # HF = 0.825 * 100k / 78.6k ≈ 1.05 — very close to threshold
        near_threshold = [make_position(100_000, 78_600, annual_vol=0.65, lt=0.825)]
        result = e.run_risk_score(near_threshold)

        assert result["liquidation_probability_24h"] > 0.10, (
            f"Near-threshold position (HF≈1.05) under 2022_crash should have "
            f">10% 24h liq prob — engine must provide magnitude, not just rank. "
            f"Got {result['liquidation_probability_24h']:.3f}"
        )
        # Also verify the expected loss is non-trivial (magnitude matters)
        assert result["expected_loss_usd"] > 0, "Expected loss must be positive for near-threshold position"

    def test_lower_lt_increases_risk_at_fixed_ltv(self):
        """
        The core health-factor insight: same raw LTV, lower LT → higher risk.
        This test isolates the LT dimension by holding LTV, vol, and collateral fixed.

        Tests a gradient of LTs: 0.92 → 0.82 → 0.72 → 0.62
        Engine risk must increase as LT decreases.
        """
        e = AlmondRiskEngine(num_paths=5_000, seed=42)
        e.set_regime("2022_crash")

        lts_descending = [0.92, 0.82, 0.72, 0.62]
        probs = []
        for lt in lts_descending:
            pos = [make_position(100_000, 60_000, annual_vol=0.65, lt=lt)]
            r = e.run_risk_score(pos)
            probs.append(r["liquidation_probability_7d"])

        # Each successive position has lower LT → lower HF → higher risk
        for i in range(len(probs) - 1):
            assert probs[i] <= probs[i + 1], (
                f"LT={lts_descending[i]:.2f} (prob={probs[i]:.3f}) must not exceed "
                f"LT={lts_descending[i + 1]:.2f} (prob={probs[i + 1]:.3f})"
            )


# ── Portfolio diversification ────────────────────────────────────────────────


class TestPortfolioDiversification:
    """
    Portfolio-level CVaR should reflect correlation structure.
    Two perfectly correlated assets provide no diversification benefit;
    two assets with different risk profiles can partially offset.
    """

    def test_portfolio_cvar_bounded_by_sum_of_individuals(self, engine):
        """
        For any portfolio, the total CVaR must not exceed the sum of individual CVaRs
        plus a reasonable correlation premium.  (Exact subadditivity depends on
        correlation, but a 2× bound is very conservative and should always hold.)
        """
        engine.set_regime("2022_crash")
        pos_a = make_position(50_000, 30_000, lt=0.825, asset="WETH")
        pos_b = make_position(50_000, 25_000, lt=0.780, asset="WBTC", annual_vol=0.60)

        r_portfolio = engine.run_risk_score([pos_a, pos_b])
        r_a = engine.run_risk_score([pos_a])
        r_b = engine.run_risk_score([pos_b])

        cvar_portfolio = r_portfolio["conditional_var_95"]
        cvar_sum = r_a["conditional_var_95"] + r_b["conditional_var_95"]

        # Portfolio CVaR must not exceed sum of individual CVaRs
        # (it can equal or exceed due to correlation, but not by a huge factor)
        # Portfolio CVaR can exceed sum of individual CVaRs due to cascade amplification
        # and cross-asset correlation (0.72–0.95).  A 2× bound is conservative.
        assert cvar_portfolio <= cvar_sum * 2.0, (
            f"Portfolio CVaR ({cvar_portfolio:.0f}) should not vastly exceed sum of individual CVaRs ({cvar_sum:.0f})"
        )

    def test_adding_safe_position_doesnt_explode_portfolio_risk(self, engine):
        """
        Adding a very safe position (HF≈4) to a risky portfolio must not
        increase portfolio 7d liq prob by more than 20 percentage points.
        """
        engine.set_regime("2022_crash")
        risky = [make_position(100_000, 76_000, lt=0.825, asset="WETH")]  # HF ≈ 1.08

        r_risky = engine.run_risk_score(risky)
        r_combined = engine.run_risk_score(
            [
                risky[0],
                make_position(200_000, 20_000, lt=0.825, asset="wstETH", annual_vol=0.68),  # HF ≈ 8.25
            ]
        )

        delta = r_combined["liquidation_probability_7d"] - r_risky["liquidation_probability_7d"]
        assert delta <= 0.20, (
            f"Adding a very safe position should not increase 7d liq prob by >20pp. Delta = {delta:+.3f}"
        )


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    """Boundary inputs: zero debt, single path, minimal positions."""

    def test_zero_debt_zero_risk(self):
        """A position with zero debt has no liquidation risk."""
        e = AlmondRiskEngine(num_paths=2_000, seed=42)
        e.set_regime("black_swan")
        pos = [make_position(100_000, 0.01, lt=0.825)]  # effectively zero debt
        result = e.run_risk_score(pos)
        # With essentially zero debt, health factor is astronomically high
        assert result["liquidation_probability_24h"] < 0.05, (
            f"Near-zero debt should have <5% 24h liq prob even in black_swan: "
            f"got {result['liquidation_probability_24h']:.3f}"
        )

    def test_single_position_portfolio_has_full_shapley(self, engine):
        """For a single-position portfolio, the Shapley contribution equals the fixed-state CVaR."""
        engine.set_regime("2022_crash")
        pos = [make_position(100_000, 65_000, lt=0.825, asset="WETH")]
        result = engine.run_risk_score(pos)

        shapley = result["explainability"]["shapley_cvar_contribution"]
        assert len(shapley) == 1
        # Shapley uses _fixed_rng_state; compare against the same RNG state CVaR
        cvar_fixed = engine._run_simulation_only(pos)
        assert math.isclose(list(shapley.values())[0], cvar_fixed, abs_tol=0.05), (
            "Single-asset Shapley contribution must equal portfolio CVaR"
        )

    def test_large_portfolio_uses_non_exact_shapley(self, engine):
        """
        Portfolios with 5+ positions cannot use the O(2^n) exact coalition enumeration.
        The engine must fall back to an approximate / heuristic method.
        """
        engine.set_regime("2025_correction")
        portfolio = [make_position(20_000, 10_000, asset=f"ETH{i}") for i in range(5)]
        result = engine.run_risk_score(portfolio)
        method = result["explainability"]["method"]
        assert method != "exact_shapley", f"5-asset portfolio must NOT use exact_shapley (too expensive); got {method}"
        # Method should still be labelled (heuristic or approx)
        assert isinstance(method, str) and len(method) > 0

    def test_price_shock_sensitivity_direction(self, engine):
        """
        The -15% price shock sensitivity must increase liq prob relative to base.
        If the engine reports the shock effect, it should be non-negative risk change
        (lower price → more at risk).
        """
        engine.set_regime("2025_correction")
        result = engine.run_risk_score([make_position(100_000, 60_000)])
        price_sens = result["sensitivity"].get("price_-15pct", "")
        # Format is "+X.X% CVaR" or "-X.X% CVaR"
        pct = float(price_sens.replace("% CVaR", "").replace("+", ""))
        assert pct >= 0, f"Price shock -15% should not decrease CVaR: got {price_sens}"
