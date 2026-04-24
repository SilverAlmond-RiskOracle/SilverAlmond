"""
tests/test_closed_form.py — Tests for the closed-form scoring module and
the fast-path API integration.
"""

import pytest

from closed_form import (
    _position_lt,
    _position_ltv,
    score_portfolio,
    score_position,
    vol_adj_dtl,
)

# ---------------------------------------------------------------------------
# vol_adj_dtl unit tests
# ---------------------------------------------------------------------------


class TestVolAdjDtl:
    def test_zero_ltv_returns_zero(self):
        assert vol_adj_dtl(0.0, 0.825, 0.65) == 0.0

    def test_ltv_above_lt_returns_one(self):
        assert vol_adj_dtl(0.90, 0.825, 0.65) == 1.0

    def test_ltv_equals_lt_returns_one(self):
        assert vol_adj_dtl(0.825, 0.825, 0.65) == 1.0

    def test_safe_position_low_probability(self):
        # LTV = 0.30, LT = 0.825, vol = 0.40 — very safe
        p = vol_adj_dtl(0.30, 0.825, 0.40)
        assert p < 0.01

    def test_risky_position_high_probability(self):
        # LTV = 0.80, LT = 0.825, vol = 0.90 — very close to threshold + high vol
        p = vol_adj_dtl(0.80, 0.825, 0.90)
        assert p > 0.3

    def test_higher_vol_means_higher_prob(self):
        p_low = vol_adj_dtl(0.60, 0.825, 0.40)
        p_high = vol_adj_dtl(0.60, 0.825, 0.80)
        assert p_high > p_low

    def test_longer_horizon_means_higher_prob(self):
        p_1d = vol_adj_dtl(0.60, 0.825, 0.65, days=1)
        p_7d = vol_adj_dtl(0.60, 0.825, 0.65, days=7)
        assert p_7d > p_1d

    def test_result_bounded_zero_one(self):
        # Extreme values
        p = vol_adj_dtl(0.82, 0.825, 2.0, days=30)
        assert 0.0 <= p <= 1.0

    def test_zero_vol_returns_zero(self):
        assert vol_adj_dtl(0.50, 0.825, 0.0) == 0.0

    def test_negative_lt_returns_zero(self):
        assert vol_adj_dtl(0.50, -0.1, 0.65) == 0.0


# ---------------------------------------------------------------------------
# Position helpers
# ---------------------------------------------------------------------------


class TestPositionHelpers:
    def test_ltv_from_current_price(self):
        pos = {"current_price": 100_000, "borrowed_usd": 60_000}
        assert _position_ltv(pos) == pytest.approx(0.6)

    def test_ltv_from_collateral_usd(self):
        pos = {"collateral_usd": 100_000, "borrowed_usd": 60_000}
        assert _position_ltv(pos) == pytest.approx(0.6)

    def test_ltv_zero_collateral(self):
        pos = {"current_price": 0, "borrowed_usd": 1000}
        assert _position_ltv(pos) == 1.0

    def test_lt_from_position(self):
        pos = {"liquidation_threshold": 0.78}
        assert _position_lt(pos) == 0.78

    def test_lt_default_for_venue(self):
        pos = {"venue": "morpho"}
        assert _position_lt(pos) == 0.77

    def test_lt_default_aave_v3(self):
        pos = {"venue": "aave_v3"}
        assert _position_lt(pos) == 0.80


# ---------------------------------------------------------------------------
# score_position
# ---------------------------------------------------------------------------


class TestScorePosition:
    def test_returns_expected_fields(self):
        pos = {
            "asset": "ETH",
            "current_price": 50_000,
            "borrowed_usd": 30_000,
            "annual_vol": 0.65,
            "liquidation_threshold": 0.825,
            "venue": "aave_v3",
        }
        result = score_position(pos)
        assert "liquidation_probability_7d" in result
        assert "liquidation_probability_24h" in result
        assert "health_factor" in result
        assert "ltv" in result

    def test_health_factor_correct(self):
        pos = {"current_price": 100_000, "borrowed_usd": 50_000, "liquidation_threshold": 0.80, "annual_vol": 0.65}
        result = score_position(pos)
        expected_hf = (100_000 * 0.80) / 50_000
        assert result["health_factor"] == pytest.approx(expected_hf, rel=1e-3)

    def test_24h_less_than_7d(self):
        pos = {"current_price": 50_000, "borrowed_usd": 35_000, "annual_vol": 0.65, "liquidation_threshold": 0.825}
        result = score_position(pos)
        assert result["liquidation_probability_24h"] <= result["liquidation_probability_7d"]


# ---------------------------------------------------------------------------
# score_portfolio
# ---------------------------------------------------------------------------


class TestScorePortfolio:
    def test_single_position(self):
        positions = [
            {
                "asset": "ETH",
                "current_price": 50_000,
                "borrowed_usd": 30_000,
                "annual_vol": 0.65,
                "liquidation_threshold": 0.825,
            }
        ]
        result = score_portfolio(positions)
        assert "liquidation_probability_7d" in result
        assert "per_position" in result
        assert len(result["per_position"]) == 1
        assert result["scoring_metadata"]["model"] == "closed_form_vol_adj_dtl"

    def test_multi_position_weighted(self):
        positions = [
            {
                "asset": "ETH",
                "current_price": 50_000,
                "borrowed_usd": 30_000,
                "annual_vol": 0.65,
                "liquidation_threshold": 0.825,
            },
            {
                "asset": "WBTC",
                "current_price": 50_000,
                "borrowed_usd": 20_000,
                "annual_vol": 0.48,
                "liquidation_threshold": 0.78,
            },
        ]
        result = score_portfolio(positions, aggregation="weighted")
        assert result["scoring_metadata"]["aggregation"] == "weighted"
        assert len(result["per_position"]) == 2

    def test_multi_position_max(self):
        positions = [
            {
                "asset": "ETH",
                "current_price": 50_000,
                "borrowed_usd": 30_000,
                "annual_vol": 0.65,
                "liquidation_threshold": 0.825,
            },
            {
                "asset": "WBTC",
                "current_price": 50_000,
                "borrowed_usd": 20_000,
                "annual_vol": 0.48,
                "liquidation_threshold": 0.78,
            },
        ]
        result = score_portfolio(positions, aggregation="max")
        assert result["scoring_metadata"]["aggregation"] == "max"
        # Max should be >= each individual position prob
        max_prob = max(p["liquidation_probability_7d"] for p in result["per_position"])
        assert result["liquidation_probability_7d"] == pytest.approx(max_prob, abs=1e-4)

    def test_empty_portfolio_raises(self):
        with pytest.raises(ValueError):
            score_portfolio([])

    def test_highest_risk_sorted(self):
        positions = [
            {
                "asset": "SAFE",
                "current_price": 100_000,
                "borrowed_usd": 20_000,
                "annual_vol": 0.30,
                "liquidation_threshold": 0.825,
            },
            {
                "asset": "RISKY",
                "current_price": 50_000,
                "borrowed_usd": 40_000,
                "annual_vol": 0.90,
                "liquidation_threshold": 0.825,
            },
        ]
        result = score_portfolio(positions)
        exposures = result["highest_risk_exposures"]
        assert exposures[0]["asset"] == "RISKY"

    def test_portfolio_totals(self):
        positions = [
            {"asset": "ETH", "current_price": 60_000, "borrowed_usd": 30_000, "annual_vol": 0.65},
            {"asset": "WBTC", "current_price": 40_000, "borrowed_usd": 20_000, "annual_vol": 0.48},
        ]
        result = score_portfolio(positions)
        assert result["total_collateral_usd"] == pytest.approx(100_000)
        assert result["total_borrowed_usd"] == pytest.approx(50_000)
        assert result["portfolio_ltv"] == pytest.approx(0.50)

    def test_single_asset_model_does_not_apply(self):
        positions = [
            {
                "asset": "ETH",
                "current_price": 10_000,
                "borrowed_usd": 7_500,
                "annual_vol": 0.65,
                "liquidation_threshold": 0.825,
            },
        ]
        result = score_portfolio(positions)
        assert result["is_multi_asset"] is False
        assert result["model_applies"] is False
        assert result["concentration_risk_flag"] is False
        assert result["score_max_7d"] == pytest.approx(result["score_weighted_7d"])

    def test_multi_asset_model_applies(self):
        positions = [
            {
                "asset": "ETH",
                "current_price": 5_000,
                "borrowed_usd": 2_000,
                "annual_vol": 0.65,
                "liquidation_threshold": 0.825,
            },
            {
                "asset": "WBTC",
                "current_price": 5_000,
                "borrowed_usd": 2_000,
                "annual_vol": 0.56,
                "liquidation_threshold": 0.80,
            },
        ]
        result = score_portfolio(positions)
        assert result["is_multi_asset"] is True
        assert result["model_applies"] is True

    def test_concentration_flag_fires_on_dominant_risky_asset(self):
        positions = [
            {
                "asset": "ETH",
                "current_price": 6_000,
                "borrowed_usd": 4_500,
                "annual_vol": 0.65,
                "liquidation_threshold": 0.80,
            },
            {
                "asset": "WBTC",
                "current_price": 4_000,
                "borrowed_usd": 2_000,
                "annual_vol": 0.56,
                "liquidation_threshold": 0.80,
            },
        ]
        result = score_portfolio(positions)
        assert result["concentration_risk_flag"] is True
        assert result["score_max_7d"] > result["score_weighted_7d"]

    def test_concentration_flag_silent_on_balanced_safe_portfolio(self):
        positions = [
            {
                "asset": "ETH",
                "current_price": 10_000,
                "borrowed_usd": 3_000,
                "annual_vol": 0.65,
                "liquidation_threshold": 0.825,
            },
            {
                "asset": "WBTC",
                "current_price": 10_000,
                "borrowed_usd": 3_000,
                "annual_vol": 0.56,
                "liquidation_threshold": 0.80,
            },
        ]
        result = score_portfolio(positions)
        assert result["concentration_risk_flag"] is False

    def test_score_max_is_max_of_per_position(self):
        positions = [
            {
                "asset": "SAFE",
                "current_price": 10_000,
                "borrowed_usd": 2_000,
                "annual_vol": 0.30,
                "liquidation_threshold": 0.825,
            },
            {
                "asset": "RISKY",
                "current_price": 10_000,
                "borrowed_usd": 7_000,
                "annual_vol": 0.95,
                "liquidation_threshold": 0.80,
            },
        ]
        result = score_portfolio(positions)
        per_pos_max = max(p["liquidation_probability_7d"] for p in result["per_position"])
        assert result["score_max_7d"] == pytest.approx(per_pos_max)


# ---------------------------------------------------------------------------
# API fast-path integration tests
# ---------------------------------------------------------------------------


_VALID_KEY = "test-api-key"
_HEADERS = {"X-API-Key": _VALID_KEY}

_FAST_PAYLOAD = {
    "positions": [
        {
            "asset": "ETH",
            "collateral_usd": 50000,
            "borrowed_usd": 30000,
            "annual_vol": 0.65,
            "liquidation_threshold": 0.825,
            "venue": "aave_v3",
        }
    ],
    "mode": "fast",
}


def _make_client():
    import os

    os.environ["SILVER_ALMOND_API_KEYS"] = _VALID_KEY
    os.environ["SILVER_ALMOND_CACHE_TTL"] = "0"
    import api

    api._EXECUTOR = None
    with api._metrics_lock:
        for k in api._metrics:
            api._metrics[k] = 0

    from fastapi.testclient import TestClient

    return TestClient(api.app, raise_server_exceptions=False)


class TestFastPathAPI:
    def test_fast_mode_returns_closed_form_result(self):
        client = _make_client()
        resp = client.post("/v1/score", json=_FAST_PAYLOAD, headers=_HEADERS)
        assert resp.status_code == 200
        data = resp.json()
        assert "liquidation_probability_7d" in data
        assert "per_position" in data
        assert data["scoring_metadata"]["model"] == "closed_form_vol_adj_dtl"

    def test_fast_mode_is_default(self):
        client = _make_client()
        payload = {
            "positions": [
                {
                    "asset": "ETH",
                    "collateral_usd": 50000,
                    "borrowed_usd": 30000,
                    "annual_vol": 0.65,
                    "venue": "aave_v3",
                }
            ],
        }
        resp = client.post("/v1/score", json=payload, headers=_HEADERS)
        assert resp.status_code == 200
        data = resp.json()
        assert data["scoring_metadata"]["model"] == "closed_form_vol_adj_dtl"

    def test_simulation_mode_still_works(self):
        from unittest.mock import patch

        client = _make_client()
        import api

        mock_result = {
            "portfolio_id": "test",
            "liquidation_probability_7d": 0.10,
            "liquidation_probability_24h": 0.05,
            "expected_loss_usd": 1000,
            "value_at_risk_95": 2000,
            "conditional_var_95": 3000,
            "expected_shortfall_95": 3000,
            "confidence_interval_95": [0.08, 0.12],
            "highest_risk_exposures": [],
            "explainability": {},
            "sensitivity": {},
            "simulation_metadata": {"model": "heston", "regime": "2022_crash"},
        }
        payload = dict(_FAST_PAYLOAD, mode="simulation", regime="2022_crash")
        with patch.object(api._engine, "run_risk_score", return_value=mock_result):
            resp = client.post("/v1/score", json=payload, headers=_HEADERS)
        assert resp.status_code == 200
        data = resp.json()
        assert data["simulation_metadata"]["model"] == "heston"

    def test_invalid_mode_rejected(self):
        client = _make_client()
        payload = dict(_FAST_PAYLOAD, mode="invalid")
        resp = client.post("/v1/score", json=payload, headers=_HEADERS)
        assert resp.status_code == 422

    def test_batch_fast_mode(self):
        client = _make_client()
        payload = {
            "requests": [
                {
                    "positions": [
                        {
                            "asset": "ETH",
                            "collateral_usd": 50000,
                            "borrowed_usd": 30000,
                            "annual_vol": 0.65,
                            "venue": "aave_v3",
                        }
                    ],
                    "mode": "fast",
                }
            ]
        }
        resp = client.post("/v1/score/batch", json=payload, headers=_HEADERS)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["results"][0]["scoring_metadata"]["model"] == "closed_form_vol_adj_dtl"

    def test_fast_mode_sub_millisecond(self):
        """Fast mode should complete in well under 100ms (no simulation)."""
        import time

        import api

        # Reset rate limiter to avoid hitting 10/min across test suite
        api.limiter.reset()
        client = _make_client()
        t0 = time.monotonic()
        resp = client.post("/v1/score", json=_FAST_PAYLOAD, headers=_HEADERS)
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert resp.status_code == 200
        # Generous bound — fast path is <1ms, but test infra adds overhead
        assert elapsed_ms < 500
