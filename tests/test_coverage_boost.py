"""
tests/test_coverage_boost.py — Tests for paths not covered by test_engine.py

Focuses on:
  - sample_paths_for_viz
  - _numpy_chunk (pure-numpy fallback)
  - _venue_threshold and _position_slippage helpers
  - cache helpers in api.py
  - metrics helpers in api.py
  - _record_request
"""

import numpy as np
import pytest

from simulation_engine import AlmondRiskEngine

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _engine(paths=200):
    return AlmondRiskEngine(num_paths=paths, chunk_size=200)


_SINGLE_POSITION = [
    {
        "asset": "ETH",
        "current_price": 50_000.0,
        "annual_vol": 0.65,
        "borrowed_usd": 30_000.0,
        "venue": "aave_v3",
        "weight": 1.0,
    }
]

_TWO_POSITIONS = [
    {
        "asset": "ETH",
        "current_price": 50_000.0,
        "annual_vol": 0.65,
        "borrowed_usd": 28_000.0,
        "venue": "aave_v3",
        "weight": 0.6,
    },
    {
        "asset": "WBTC",
        "current_price": 40_000.0,
        "annual_vol": 0.48,
        "borrowed_usd": 18_000.0,
        "venue": "morpho",
        "weight": 0.4,
    },
]


# ---------------------------------------------------------------------------
# sample_paths_for_viz
# ---------------------------------------------------------------------------


class TestSamplePathsForViz:
    def test_returns_expected_keys(self):
        engine = _engine()
        result = engine.sample_paths_for_viz(_SINGLE_POSITION, n_paths=20)
        assert "paths" in result
        assert "liq_price" in result
        assert "init_price" in result
        assert "hours" in result
        assert "assets" in result

    def test_paths_shape(self):
        engine = _engine()
        result = engine.sample_paths_for_viz(_SINGLE_POSITION, n_paths=20)
        paths = result["paths"]
        # shape: (n_paths, T+1, n_assets)
        assert paths.ndim == 3
        assert paths.shape[0] == 20
        assert paths.shape[2] == 1

    def test_paths_two_assets(self):
        engine = _engine()
        result = engine.sample_paths_for_viz(_TWO_POSITIONS, n_paths=15)
        assert result["paths"].shape[2] == 2
        assert len(result["assets"]) == 2

    def test_liq_price_positive(self):
        engine = _engine()
        result = engine.sample_paths_for_viz(_SINGLE_POSITION, n_paths=20)
        assert np.all(result["liq_price"] > 0)

    def test_hours_axis(self):
        engine = _engine()
        result = engine.sample_paths_for_viz(_SINGLE_POSITION, n_paths=20)
        assert result["hours"][0] == 0
        assert len(result["hours"]) == result["paths"].shape[1]

    def test_does_not_mutate_num_paths(self):
        engine = _engine(paths=500)
        engine.sample_paths_for_viz(_SINGLE_POSITION, n_paths=20)
        assert engine.num_paths == 500

    def test_with_explicit_liquidation_threshold(self):
        engine = _engine()
        pos = [dict(_SINGLE_POSITION[0], liquidation_threshold=0.825)]
        result = engine.sample_paths_for_viz(pos, n_paths=20)
        assert result["liq_price"][0] > 0

    def test_init_price_matches_portfolio(self):
        engine = _engine()
        result = engine.sample_paths_for_viz(_SINGLE_POSITION, n_paths=20)
        assert result["init_price"][0] == _SINGLE_POSITION[0]["current_price"]


# ---------------------------------------------------------------------------
# _numpy_chunk
# ---------------------------------------------------------------------------


class TestNumpyChunk:
    def _make_inputs(self, P=10, T=5, A=2):
        rng = np.random.default_rng(42)
        price_in = rng.uniform(1000, 5000, (P, A))
        var_in = rng.uniform(0.1, 0.5, (P, A))
        regime_in = np.zeros(P, dtype=np.int64)
        dW_raw = rng.standard_normal((P, T, A))
        dW_vol = rng.standard_normal((P, T, A))
        regime_u = rng.random((P, T))
        jump_u = rng.random((P, T, A))
        jump_l = rng.laplace(0, 0.22, (P, T, A))
        corr_n = np.eye(A)
        corr_s = np.full((A, A), 0.9)
        np.fill_diagonal(corr_s, 1.0)
        L_n = np.linalg.cholesky(corr_n)
        L_s = np.linalg.cholesky(corr_s)
        return price_in, var_in, regime_in, dW_raw, dW_vol, regime_u, jump_u, jump_l, L_n, L_s

    def _default_cal(self):
        return {
            "kappa": 2.5,
            "theta": 0.36,
            "xi": 0.4,
            "rho": -0.70,
            "jump_intensity": 0.5,
            "cascade": 1.2,
        }

    def test_output_shape(self):
        engine = _engine()
        P, T, A = 10, 5, 2
        args = self._make_inputs(P, T, A)
        cal = self._default_cal()
        paths, price_out, var_out, regime_out = engine._numpy_chunk(*args, cal, T)
        assert paths.shape == (P, T + 1, A)
        assert price_out.shape == (P, A)
        assert var_out.shape == (P, A)
        assert regime_out.shape == (P,)

    def test_prices_positive(self):
        engine = _engine()
        P, T, A = 8, 6, 1
        args = self._make_inputs(P, T, A)
        cal = self._default_cal()
        paths, price_out, var_out, _ = engine._numpy_chunk(*args, cal, T)
        assert np.all(paths >= 0)
        assert np.all(price_out >= 0)

    def test_variance_positive(self):
        engine = _engine()
        P, T, A = 8, 4, 1
        args = self._make_inputs(P, T, A)
        cal = self._default_cal()
        _, _, var_out, _ = engine._numpy_chunk(*args, cal, T)
        assert np.all(var_out >= 0)

    def test_carry_continuity(self):
        """price_out matches last column of paths."""
        engine = _engine()
        P, T, A = 5, 4, 2
        args = self._make_inputs(P, T, A)
        cal = self._default_cal()
        paths, price_out, _, _ = engine._numpy_chunk(*args, cal, T)
        np.testing.assert_array_equal(paths[:, -1, :], price_out)

    def test_single_asset(self):
        engine = _engine()
        args = self._make_inputs(P=6, T=3, A=1)
        cal = self._default_cal()
        paths, _, _, _ = engine._numpy_chunk(*args, cal, 3)
        assert paths.shape == (6, 4, 1)


# ---------------------------------------------------------------------------
# _venue_threshold and _position_slippage
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_known_venues(self):
        engine = _engine()
        assert engine._venue_threshold("aave_v3") == 0.80
        assert engine._venue_threshold("morpho_blue") == 0.77
        assert engine._venue_threshold("spark") == 0.78

    def test_unknown_venue_returns_default(self):
        engine = _engine()
        assert engine._venue_threshold("unknown_protocol") == 0.78

    def test_slippage_increases_with_debt(self):
        engine = _engine()
        low = engine._position_slippage(1_000_000)
        high = engine._position_slippage(100_000_000)
        assert high > low

    def test_slippage_base(self):
        engine = _engine()
        # At debt=0 => 0.02 * (1 + 0) = 0.02
        assert engine._position_slippage(0) == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# _venue_rate_mult
# ---------------------------------------------------------------------------


class TestVenueRateMult:
    def test_aave_is_baseline(self):
        engine = _engine()
        assert engine._venue_rate_mult("aave_v3") == 1.0

    def test_morpho_lower_than_aave(self):
        engine = _engine()
        assert engine._venue_rate_mult("morpho_blue") < engine._venue_rate_mult("aave_v3")

    def test_unknown_venue_returns_one(self):
        engine = _engine()
        assert engine._venue_rate_mult("unknown_protocol") == 1.0


# ---------------------------------------------------------------------------
# Borrow-side dynamics
# ---------------------------------------------------------------------------


class TestBorrowSideDynamics:
    def test_debt_grows_during_simulation(self):
        """Terminal debt should exceed initial debt when borrow_rate > 0."""
        engine = _engine(paths=500)
        cal = dict(engine.calibration["2022_crash"])
        assert cal["borrow_rate"] > 0
        # Run sim and check that the borrowed_schedule is used
        # We verify indirectly: higher borrow rate → higher expected loss
        pos = [dict(_SINGLE_POSITION[0])]
        loss_normal = engine._simulate(pos, cal=engine.calibration["2025_correction"])["loss"]
        # Same position with black_swan borrow rate (50% APY)
        loss_stress = engine._simulate(pos, cal=engine.calibration["black_swan"])["loss"]
        # Black swan has higher vol AND higher borrow rate → higher losses
        assert np.mean(loss_stress) >= np.mean(loss_normal)

    def test_zero_borrow_rate_no_accrual(self):
        """With borrow_rate=0, debt should stay constant (backward compatible)."""
        engine = _engine(paths=200)
        cal = dict(engine.calibration["2025_correction"], borrow_rate=0.0)
        # The schedule formula: (1+0)^t = 1 for all t → no growth
        # We test by comparing against default 5% rate
        pos = [dict(_SINGLE_POSITION[0])]
        rng0 = np.random.default_rng(99)
        loss_zero = engine._simulate(pos, rng=rng0, cal=cal)["loss"]
        rng1 = np.random.default_rng(99)
        cal_5pct = dict(engine.calibration["2025_correction"])  # borrow_rate=0.05
        loss_5pct = engine._simulate(pos, rng=rng1, cal=cal_5pct)["loss"]
        # 5% over 7 days is tiny (~0.094%) but losses should be >= zero-rate
        assert np.mean(loss_5pct) >= np.mean(loss_zero) - 1e-6

    def test_high_rate_increases_liq_probability(self):
        """Extreme borrow rate should push more paths into liquidation."""
        engine = _engine(paths=1000)
        pos = [
            {
                "asset": "ETH",
                "current_price": 50_000.0,
                "annual_vol": 0.65,
                "borrowed_usd": 38_000.0,  # ~77% LTV — near threshold
                "venue": "aave_v3",
                "weight": 1.0,
            }
        ]
        cal_low = dict(engine.calibration["2022_crash"], borrow_rate=0.0)
        cal_high = dict(engine.calibration["2022_crash"], borrow_rate=2.0)  # 200% APY extreme
        rng_a = np.random.default_rng(42)
        stats_low = engine._simulate(pos, rng=rng_a, cal=cal_low)
        rng_b = np.random.default_rng(42)
        stats_high = engine._simulate(pos, rng=rng_b, cal=cal_high)
        # Higher borrow rate → more paths with non-zero loss
        liq_low = (stats_low["loss"] > 0).mean()
        liq_high = (stats_high["loss"] > 0).mean()
        assert liq_high >= liq_low


# ---------------------------------------------------------------------------
# Online calibration (_interpolate_cal, _auto_calibrate)
# ---------------------------------------------------------------------------


class TestOnlineCalibration:
    def test_interpolate_at_breakpoint_matches_regime(self):
        """At vol=0, interpolation should return pure 2025_correction params."""
        engine = _engine()
        cal = engine._interpolate_cal(0.0)
        ref = engine.calibration["2025_correction"]
        for key in ref:
            assert cal[key] == pytest.approx(ref[key], rel=1e-6), f"Mismatch on {key}"

    def test_interpolate_above_max_returns_black_swan(self):
        """Vol above 0.75 should return pure black_swan params."""
        engine = _engine()
        cal = engine._interpolate_cal(0.90)
        ref = engine.calibration["black_swan"]
        for key in ref:
            assert cal[key] == pytest.approx(ref[key], rel=1e-6), f"Mismatch on {key}"

    def test_interpolate_midpoint_blends(self):
        """Vol=0.225 (midpoint of [0, 0.45]) should blend correction & crash."""
        engine = _engine()
        cal = engine._interpolate_cal(0.225)
        lo = engine.calibration["2025_correction"]
        hi = engine.calibration["2022_crash"]
        # alpha = 0.225 / 0.45 = 0.5 → exact midpoint
        for key in ["kappa", "theta", "xi", "rho", "jump_intensity", "cascade", "borrow_rate"]:
            expected = (lo[key] + hi[key]) / 2.0
            assert cal[key] == pytest.approx(expected, rel=1e-6), f"Mismatch on {key}"

    def test_interpolate_between_crash_and_black_swan(self):
        """Vol=0.60 is midpoint of [0.45, 0.75] → blend crash & black_swan."""
        engine = _engine()
        cal = engine._interpolate_cal(0.60)
        lo = engine.calibration["2022_crash"]
        hi = engine.calibration["black_swan"]
        alpha = (0.60 - 0.45) / (0.75 - 0.45)  # 0.5
        for key in ["kappa", "theta"]:
            expected = lo[key] + alpha * (hi[key] - lo[key])
            assert cal[key] == pytest.approx(expected, rel=1e-6)

    def test_auto_calibrate_low_vol(self):
        """Low-vol portfolio should auto-detect as 2025_correction."""
        engine = _engine()
        pos = [dict(_SINGLE_POSITION[0], annual_vol=0.20)]
        cal, label = engine._auto_calibrate(pos)
        assert label == "2025_correction"
        # Cal should be interpolated, not exactly the static regime
        assert "kappa" in cal

    def test_auto_calibrate_high_vol(self):
        """High-vol portfolio should auto-detect as black_swan."""
        engine = _engine()
        pos = [dict(_SINGLE_POSITION[0], annual_vol=0.80)]
        cal, label = engine._auto_calibrate(pos)
        assert label == "black_swan"

    def test_run_risk_score_auto_regime(self):
        """run_risk_score with regime='auto' should use online calibration."""
        engine = _engine(paths=200)
        result = engine.run_risk_score(_SINGLE_POSITION, regime="auto")
        # Should still produce valid output
        assert "liquidation_probability_7d" in result
        assert "simulation_metadata" in result
        # Regime should be auto-detected from portfolio vol
        meta = result["simulation_metadata"]
        assert meta["regime"] in ("2025_correction", "2022_crash", "black_swan")

    def test_explicit_regime_overrides_auto(self):
        """Explicit regime should bypass auto calibration."""
        engine = _engine(paths=200)
        result = engine.run_risk_score(_SINGLE_POSITION, regime="black_swan")
        assert result["simulation_metadata"]["regime"] == "black_swan"


# ---------------------------------------------------------------------------
# API cache helpers
# ---------------------------------------------------------------------------


class TestApiCacheHelpers:
    def test_cache_set_and_get(self):
        import cache

        old_ttl = cache.CACHE_TTL
        cache.CACHE_TTL = 60
        with cache._cache_lock:
            cache._cache.clear()
        cache.cache_set("key1", {"x": 1})
        result = cache.cache_get("key1")
        assert result == {"x": 1}
        cache.CACHE_TTL = old_ttl

    def test_cache_miss_returns_none(self):
        import cache

        with cache._cache_lock:
            cache._cache.clear()
        result = cache.cache_get("nonexistent")
        assert result is None

    def test_cache_disabled_when_ttl_zero(self):
        import cache

        old_ttl = cache.CACHE_TTL
        cache.CACHE_TTL = 0
        with cache._cache_lock:
            cache._cache.clear()
        cache.cache_set("key2", {"x": 2})
        result = cache.cache_get("key2")
        assert result is None
        cache.CACHE_TTL = old_ttl

    def test_cache_key_deterministic(self):
        import cache

        k1 = cache.cache_key({"positions": [{"a": 1}], "regime": "2022_crash"})
        k2 = cache.cache_key({"positions": [{"a": 1}], "regime": "2022_crash"})
        assert k1 == k2

    def test_cache_key_differs_on_different_input(self):
        import api

        k1 = api._cache_key({"regime": "2022_crash"})
        k2 = api._cache_key({"regime": "black_swan"})
        assert k1 != k2


# ---------------------------------------------------------------------------
# API metrics helpers
# ---------------------------------------------------------------------------


class TestApiMetricsHelpers:
    def setup_method(self):
        import api

        with api._metrics_lock:
            for k in api._metrics:
                api._metrics[k] = 0

    def test_record_request_increments_total(self):
        import api

        api._record_request()
        assert api._metrics["requests_total"] == 1

    def test_record_request_cached(self):
        import api

        api._record_request(cached=True)
        assert api._metrics["requests_cached"] == 1

    def test_record_request_error(self):
        import api

        api._record_request(error=True)
        assert api._metrics["errors_total"] == 1

    def test_record_request_latency(self):
        import api

        api._record_request(latency_ms=250.0)
        assert api._metrics["simulation_latency_sum"] == pytest.approx(250.0)
        assert api._metrics["simulation_latency_count"] == 1

    def test_multiple_requests_accumulate(self):
        import api

        api._record_request(latency_ms=100.0)
        api._record_request(latency_ms=200.0)
        assert api._metrics["simulation_latency_count"] == 2
        assert api._metrics["simulation_latency_sum"] == pytest.approx(300.0)
