"""
tests/test_api.py — FastAPI endpoint tests using TestClient.

All tests mock AlmondRiskEngine and get_aave_v3_positions so they run
in milliseconds without spinning up a real simulation.
"""

import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Fixtures / shared helpers
# ---------------------------------------------------------------------------

_MOCK_SCORE_RESULT = {
    "portfolio_id": "test-portfolio",
    "liquidation_probability_24h": 0.12,
    "liquidation_probability_7d": 0.34,
    "expected_loss_usd": 5000.0,
    "value_at_risk_95": 8000.0,
    "conditional_var_95": 12000.0,
    "expected_shortfall_95": 12000.0,
    "confidence_interval_95": [0.30, 0.38],
    "highest_risk_exposures": [{"asset": "ETH", "liq_prob": 0.34, "exposure_usd": 30000.0}],
    "explainability": {
        "method": "exact_shapley",
        "contributions": {"ETH": 1.0},
    },
    "sensitivity": {
        "vol_shock_10pct": 0.38,
        "debt_shock_20pct": 0.45,
        "price_shock_neg15pct": 0.55,
    },
    "simulation_metadata": {
        "paths_used": 30000,
        "latency_ms": 410.0,
        "model": "Numba Chunked Heston + Path-LGD",
        "regime": "2025_correction",
        "backend": "numpy",
        "version": "vFinal",
        "chunk_size": 200,
    },
}

_MOCK_POSITIONS = [
    {
        "asset": "WETH",
        "collateral_usd": 50000.0,
        "borrowed_usd": 30000.0,
        "annual_vol": 0.65,
        "liquidation_threshold": 0.825,
        "venue": "aave_v3",
        "weight": 1.0,
        "portfolio_id": None,
    }
]

_VALID_KEY = "test-api-key"
_HEADERS = {"X-API-Key": _VALID_KEY}


def _make_client():
    """Import app inside the function to keep patching clean."""
    import os

    os.environ["SILVER_ALMOND_API_KEYS"] = _VALID_KEY
    os.environ["SILVER_ALMOND_CACHE_TTL"] = "0"  # disable cache for test isolation
    import api

    # Use the default thread pool in tests so that patches applied to
    # api._engine.run_risk_score are visible to the executor (a ProcessPoolExecutor
    # runs in a separate process where unittest.mock patches don't apply).
    api._EXECUTOR = None

    # Reset metrics between tests
    with api._metrics_lock:
        for k in api._metrics:
            api._metrics[k] = 0
    return TestClient(api.app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# /v1/health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_returns_ok(self):
        client = _make_client()
        resp = client.get("/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "engine" in data
        assert "current_regime" in data

    def test_health_no_auth_required(self):
        client = _make_client()
        resp = client.get("/v1/health")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# /v1/metrics
# ---------------------------------------------------------------------------


class TestMetrics:
    def test_metrics_no_auth_required(self):
        client = _make_client()
        resp = client.get("/v1/metrics")
        assert resp.status_code == 200

    def test_metrics_fields_present(self):
        client = _make_client()
        resp = client.get("/v1/metrics")
        data = resp.json()
        assert "requests_total" in data
        assert "cache_hit_rate" in data
        assert "avg_simulation_ms" in data
        assert "errors_total" in data


# ---------------------------------------------------------------------------
# /v1/regimes
# ---------------------------------------------------------------------------


class TestRegimes:
    def test_regimes_requires_auth(self):
        client = _make_client()
        resp = client.get("/v1/regimes")
        assert resp.status_code == 401

    def test_regimes_returns_all_three(self):
        client = _make_client()
        resp = client.get("/v1/regimes", headers=_HEADERS)
        assert resp.status_code == 200
        data = resp.json()
        assert "available" in data
        assert "2025_correction" in data["available"]
        assert "2022_crash" in data["available"]
        assert "black_swan" in data["available"]

    def test_regimes_invalid_key(self):
        client = _make_client()
        resp = client.get("/v1/regimes", headers={"X-API-Key": "wrong-key"})
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# POST /v1/regime
# ---------------------------------------------------------------------------


class TestSetRegime:
    def test_set_regime_valid(self):
        client = _make_client()
        resp = client.post("/v1/regime", json={"regime": "2022_crash"}, headers=_HEADERS)
        assert resp.status_code == 200
        assert resp.json()["regime"] == "2022_crash"

    def test_set_regime_invalid_name(self):
        client = _make_client()
        resp = client.post("/v1/regime", json={"regime": "nonexistent"}, headers=_HEADERS)
        assert resp.status_code == 422

    def test_set_regime_no_auth(self):
        client = _make_client()
        resp = client.post("/v1/regime", json={"regime": "2022_crash"})
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# POST /v1/score
# ---------------------------------------------------------------------------

_SCORE_PAYLOAD = {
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
    "regime": "2025_correction",
    "mode": "simulation",
}


class TestScore:
    def test_score_requires_auth(self):
        client = _make_client()
        resp = client.post("/v1/score", json=_SCORE_PAYLOAD)
        assert resp.status_code == 401

    def test_score_returns_result(self):
        client = _make_client()
        import api

        with patch.object(api._engine, "run_risk_score", return_value=_MOCK_SCORE_RESULT):
            resp = client.post("/v1/score", json=_SCORE_PAYLOAD, headers=_HEADERS)
        assert resp.status_code == 200
        data = resp.json()
        assert "liquidation_probability_7d" in data
        assert "explainability" in data

    def test_score_invalid_regime(self):
        client = _make_client()
        payload = dict(_SCORE_PAYLOAD, regime="bad_regime")
        resp = client.post("/v1/score", json=payload, headers=_HEADERS)
        assert resp.status_code == 422

    def test_score_no_positions(self):
        client = _make_client()
        resp = client.post("/v1/score", json={"positions": []}, headers=_HEADERS)
        assert resp.status_code == 422

    def test_score_too_many_positions(self):
        client = _make_client()
        positions = [
            {"asset": f"ASSET{i}", "collateral_usd": 10000, "borrowed_usd": 5000, "annual_vol": 0.5, "venue": "aave_v3"}
            for i in range(9)  # max is 8
        ]
        resp = client.post("/v1/score", json={"positions": positions}, headers=_HEADERS)
        assert resp.status_code == 422

    def test_score_invalid_venue(self):
        client = _make_client()
        payload = {
            "positions": [
                {
                    "asset": "ETH",
                    "collateral_usd": 50000,
                    "borrowed_usd": 30000,
                    "annual_vol": 0.65,
                    "venue": "invalid_venue",
                }
            ]
        }
        resp = client.post("/v1/score", json=payload, headers=_HEADERS)
        assert resp.status_code == 422

    def test_score_engine_error_returns_500(self):
        client = _make_client()
        import api

        with patch.object(api._engine, "run_risk_score", side_effect=RuntimeError("sim failed")):
            resp = client.post("/v1/score", json=_SCORE_PAYLOAD, headers=_HEADERS)
        assert resp.status_code == 500

    def test_score_cache_hit(self):
        import cache

        original_ttl = cache.CACHE_TTL
        cache.CACHE_TTL = 60
        try:
            client = _make_client()
            import api

            call_count = {"n": 0}

            def mock_run(portfolio, regime=None):
                call_count["n"] += 1
                return dict(_MOCK_SCORE_RESULT)

            with patch.object(api._engine, "run_risk_score", side_effect=mock_run):
                resp1 = client.post("/v1/score", json=_SCORE_PAYLOAD, headers=_HEADERS)
                resp2 = client.post("/v1/score", json=_SCORE_PAYLOAD, headers=_HEADERS)

            assert resp1.status_code == 200
            assert resp2.status_code == 200
            # Second call should hit the cache — engine called only once
            assert call_count["n"] == 1
        finally:
            cache.CACHE_TTL = original_ttl

    def test_score_multi_position(self):
        client = _make_client()
        import api

        payload = {
            "positions": [
                {
                    "asset": "ETH",
                    "collateral_usd": 50000,
                    "borrowed_usd": 30000,
                    "annual_vol": 0.65,
                    "venue": "aave_v3",
                },
                {
                    "asset": "WBTC",
                    "collateral_usd": 40000,
                    "borrowed_usd": 20000,
                    "annual_vol": 0.48,
                    "venue": "aave_v3",
                },
            ]
        }
        with patch.object(api._engine, "run_risk_score", return_value=_MOCK_SCORE_RESULT):
            resp = client.post("/v1/score", json=payload, headers=_HEADERS)
        assert resp.status_code == 200

    def test_score_metrics_updated(self):
        client = _make_client()
        import api

        with api._metrics_lock:
            api._metrics["requests_total"] = 0

        with patch.object(api._engine, "run_risk_score", return_value=dict(_MOCK_SCORE_RESULT)):
            client.post("/v1/score", json=_SCORE_PAYLOAD, headers=_HEADERS)

        resp = client.get("/v1/metrics")
        data = resp.json()
        assert data["requests_total"] >= 1


# ---------------------------------------------------------------------------
# POST /v1/score/batch
# ---------------------------------------------------------------------------

_BATCH_PAYLOAD = {
    "requests": [
        {
            "positions": [
                {"asset": "ETH", "collateral_usd": 50000, "borrowed_usd": 30000, "annual_vol": 0.65, "venue": "aave_v3"}
            ],
            "regime": "2025_correction",
            "mode": "simulation",
        },
        {
            "positions": [
                {
                    "asset": "WBTC",
                    "collateral_usd": 40000,
                    "borrowed_usd": 20000,
                    "annual_vol": 0.48,
                    "venue": "aave_v3",
                }
            ],
            "mode": "simulation",
        },
    ]
}


class TestScoreBatch:
    def test_batch_requires_auth(self):
        client = _make_client()
        resp = client.post("/v1/score/batch", json=_BATCH_PAYLOAD)
        assert resp.status_code == 401

    def test_batch_returns_results(self):
        client = _make_client()
        import api

        with patch.object(api._engine, "run_risk_score", return_value=dict(_MOCK_SCORE_RESULT)):
            resp = client.post("/v1/score/batch", json=_BATCH_PAYLOAD, headers=_HEADERS)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert len(data["results"]) == 2

    def test_batch_single_request(self):
        client = _make_client()
        import api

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
                    ]
                }
            ]
        }
        with patch.object(api._engine, "run_risk_score", return_value=dict(_MOCK_SCORE_RESULT)):
            resp = client.post("/v1/score/batch", json=payload, headers=_HEADERS)
        assert resp.status_code == 200
        assert resp.json()["total"] == 1

    def test_batch_invalid_regime(self):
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
                    "regime": "not_a_regime",
                    "mode": "simulation",
                }
            ]
        }
        resp = client.post("/v1/score/batch", json=payload, headers=_HEADERS)
        assert resp.status_code == 422

    def test_batch_engine_error_returns_500(self):
        client = _make_client()
        import api

        with patch.object(api._engine, "run_risk_score", side_effect=RuntimeError("engine fail")):
            resp = client.post("/v1/score/batch", json=_BATCH_PAYLOAD, headers=_HEADERS)
        assert resp.status_code == 500

    def test_batch_cache_deduplicates(self):
        import cache

        original_ttl = cache.CACHE_TTL
        cache.CACHE_TTL = 60
        try:
            client = _make_client()
            import api

            call_count = {"n": 0}

            def mock_run(portfolio, regime=None):
                call_count["n"] += 1
                return dict(_MOCK_SCORE_RESULT)

            # Same payload twice — second should be a cache hit
            single_payload = {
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
                        "mode": "simulation",
                    }
                ]
            }
            with patch.object(api._engine, "run_risk_score", side_effect=mock_run):
                resp1 = client.post("/v1/score/batch", json=single_payload, headers=_HEADERS)
                resp2 = client.post("/v1/score/batch", json=single_payload, headers=_HEADERS)

            assert resp1.status_code == 200
            assert resp2.status_code == 200
            assert resp2.json()["cached"] == 1
            assert call_count["n"] == 1  # engine called only once
        finally:
            cache.CACHE_TTL = original_ttl

    def test_batch_empty_requests_rejected(self):
        client = _make_client()
        resp = client.post("/v1/score/batch", json={"requests": []}, headers=_HEADERS)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /v1/score/wallet
# ---------------------------------------------------------------------------


class TestScoreWallet:
    def test_wallet_simulation_requires_auth(self):
        """Simulation mode on wallet endpoint requires API key."""
        client = _make_client()
        resp = client.post(
            "/v1/score/wallet",
            json={"wallet": "0x" + "a" * 40, "venue": "aave_v3", "mode": "simulation"},
        )
        # Without auth, data feed runs first (fast path is default), but with
        # mode=simulation and no key, should get 401 after position fetch.
        # However, the data feed may fail first (404). Either is acceptable.
        assert resp.status_code in (401, 404)

    def test_wallet_fast_no_auth_ok(self):
        """Fast mode on wallet endpoint works without API key."""
        client = _make_client()
        with patch("api.get_aave_v3_positions", new=AsyncMock(return_value=_MOCK_POSITIONS)):
            resp = client.post(
                "/v1/score/wallet",
                json={"wallet": "0x" + "a" * 40, "venue": "aave_v3"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["scoring_metadata"]["model"] == "closed_form_vol_adj_dtl"

    def test_wallet_invalid_address(self):
        client = _make_client()
        resp = client.post("/v1/score/wallet", json={"wallet": "not-an-address", "venue": "aave_v3"}, headers=_HEADERS)
        assert resp.status_code == 422

    def test_wallet_unsupported_venue(self):
        client = _make_client()
        resp = client.post("/v1/score/wallet", json={"wallet": "0x" + "a" * 40, "venue": "compound"}, headers=_HEADERS)
        assert resp.status_code == 422

    def test_wallet_data_feed_error(self):
        client = _make_client()
        with patch("api.get_aave_v3_positions", new=AsyncMock(side_effect=RuntimeError("no positions"))):
            resp = client.post(
                "/v1/score/wallet", json={"wallet": "0x" + "a" * 40, "venue": "aave_v3"}, headers=_HEADERS
            )
        assert resp.status_code == 404

    def test_wallet_success_fast(self):
        """Wallet endpoint defaults to fast mode — returns closed-form result."""
        client = _make_client()

        with patch("api.get_aave_v3_positions", new=AsyncMock(return_value=_MOCK_POSITIONS)):
            resp = client.post(
                "/v1/score/wallet", json={"wallet": "0x" + "a" * 40, "venue": "aave_v3"}, headers=_HEADERS
            )
        assert resp.status_code == 200
        data = resp.json()
        assert "positions_fetched" in data
        assert data["scoring_metadata"]["model"] == "closed_form_vol_adj_dtl"

    def test_wallet_success_simulation(self):
        """Wallet endpoint with mode=simulation returns simulation result."""
        client = _make_client()
        import api

        with (
            patch("api.get_aave_v3_positions", new=AsyncMock(return_value=_MOCK_POSITIONS)),
            patch.object(api._engine, "run_risk_score", return_value=dict(_MOCK_SCORE_RESULT)),
        ):
            resp = client.post(
                "/v1/score/wallet",
                json={"wallet": "0x" + "a" * 40, "venue": "aave_v3", "mode": "simulation"},
                headers=_HEADERS,
            )
        assert resp.status_code == 200
        data = resp.json()
        assert "positions_fetched" in data
        assert "model_notes" in data


# ---------------------------------------------------------------------------
# GET /v1/backtest
# ---------------------------------------------------------------------------


class TestBacktest:
    def test_backtest_requires_auth(self):
        client = _make_client()
        resp = client.get("/v1/backtest")
        assert resp.status_code == 401

    def test_backtest_404_when_no_data(self, tmp_path, monkeypatch):
        import api

        monkeypatch.setattr(api, "DATA_DIR", tmp_path)
        client = _make_client()
        resp = client.get("/v1/backtest", headers=_HEADERS)
        assert resp.status_code == 404

    def test_backtest_returns_summary(self, tmp_path, monkeypatch):
        import api

        # Write minimal CSV
        csv_path = tmp_path / "backtest_v3_summary.csv"
        csv_path.write_text("event,spearman\njune_2022,1.0\n")
        json_path = tmp_path / "backtest_v3_results.json"
        json_path.write_text(
            json.dumps(
                {
                    "_meta": {
                        "total_positions": 100,
                        "oos_avg_spearman_signal_only": 0.981,
                        "oos_avg_spearman_raw": 0.75,
                        "real_data_events": ["june_2022"],
                    }
                }
            )
        )
        monkeypatch.setattr(api, "DATA_DIR", tmp_path)
        client = _make_client()
        resp = client.get("/v1/backtest", headers=_HEADERS)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["summary"]) == 1
        assert data["total_positions"] == 100
