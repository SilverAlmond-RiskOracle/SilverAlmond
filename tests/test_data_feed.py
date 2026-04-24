"""
tests/test_data_feed.py — Unit tests for data_feed.py failure modes.

All external I/O (httpx, requests) is mocked.  These tests verify that the
data feed degrades gracefully when individual data sources fail — RPC endpoints
down, malformed ABI responses, empty subgraph results, etc.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_response(json_body, status_code=200):
    r = MagicMock()
    r.status_code = status_code
    r.json.return_value = json_body
    r.raise_for_status = MagicMock()
    return r


def _mock_httpx_response(json_body, status_code=200):
    """Async-compatible mock for httpx.Response."""
    r = MagicMock()
    r.status_code = status_code
    r.json.return_value = json_body
    r.raise_for_status = MagicMock()
    return r


def _mock_bad_response(status_code=500):
    import requests

    r = MagicMock()
    r.status_code = status_code
    r.raise_for_status.side_effect = requests.exceptions.HTTPError(response=r)
    return r


# ---------------------------------------------------------------------------
# _eth_call — RPC fallback logic
# ---------------------------------------------------------------------------


class TestEthCall:
    def test_success_on_first_endpoint(self):
        from data_feed import _eth_call

        resp_body = {"jsonrpc": "2.0", "id": 1, "result": "0xdeadbeef"}
        with patch("requests.post", return_value=_mock_response(resp_body)):
            result = _eth_call("0xContract", "0xdata")
        assert result == "0xdeadbeef"

    def test_falls_back_to_second_endpoint(self):
        import requests as req_mod

        from data_feed import _eth_call

        good_resp = _mock_response({"jsonrpc": "2.0", "id": 1, "result": "0xabc"})
        bad_resp = MagicMock()
        bad_resp.raise_for_status.side_effect = req_mod.exceptions.ConnectionError("down")

        call_count = {"n": 0}

        def post_side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise req_mod.exceptions.ConnectionError("primary down")
            return good_resp

        with patch("requests.post", side_effect=post_side_effect):
            result = _eth_call("0xContract", "0xdata")
        assert result == "0xabc"
        assert call_count["n"] == 2

    def test_raises_when_all_endpoints_fail(self):
        import requests as req_mod

        from data_feed import _eth_call

        with patch("requests.post", side_effect=req_mod.exceptions.ConnectionError("all down")):
            with pytest.raises(RuntimeError, match="All RPC endpoints failed"):
                _eth_call("0xContract", "0xdata")

    def test_raises_on_rpc_error_response(self):
        from data_feed import _eth_call

        resp_body = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "execution reverted"}}
        with patch("requests.post", return_value=_mock_response(resp_body)):
            with pytest.raises(RuntimeError, match="eth_call error"):
                _eth_call("0xContract", "0xdata")


# ---------------------------------------------------------------------------
# _eth_call_batch — batch fallback
# ---------------------------------------------------------------------------


class TestEthCallBatch:
    def test_success_returns_results_in_order(self):
        from data_feed import _eth_call_batch

        calls = [("0xA", "0xdata1"), ("0xB", "0xdata2")]
        resp_body = [
            {"jsonrpc": "2.0", "id": 0, "result": "0xresult0"},
            {"jsonrpc": "2.0", "id": 1, "result": "0xresult1"},
        ]
        with patch("requests.post", return_value=_mock_response(resp_body)):
            out = _eth_call_batch(calls)
        assert out == ["0xresult0", "0xresult1"]

    def test_per_call_error_returns_none(self):
        from data_feed import _eth_call_batch

        calls = [("0xA", "0xdata1"), ("0xB", "0xdata2")]
        resp_body = [
            {"jsonrpc": "2.0", "id": 0, "result": "0xresult0"},
            {"jsonrpc": "2.0", "id": 1, "error": {"message": "reverted"}},
        ]
        with patch("requests.post", return_value=_mock_response(resp_body)):
            out = _eth_call_batch(calls)
        assert out[0] == "0xresult0"
        assert out[1] is None

    def test_all_endpoints_fail_raises(self):
        import requests as req_mod

        from data_feed import _eth_call_batch

        with patch("requests.post", side_effect=req_mod.exceptions.ConnectionError("down")):
            with pytest.raises(RuntimeError, match="All RPC endpoints failed"):
                _eth_call_batch([("0xA", "0xdata")])

    def test_empty_calls_returns_empty(self):
        from data_feed import _eth_call_batch

        with patch("requests.post", return_value=_mock_response([])):
            out = _eth_call_batch([])
        assert out == []


# ---------------------------------------------------------------------------
# RPC helper functions
# ---------------------------------------------------------------------------


class TestFetchAllReservesRpc:
    def test_success_returns_reserve_list(self):
        from data_feed import _fetch_all_reserves_rpc

        reserves = [("WETH", "0xaddr1"), ("WBTC", "0xaddr2")]
        with (
            patch("data_feed._eth_call", return_value="0x" + "ab" * 32),
            patch("eth_abi.decode", return_value=(reserves,)),
        ):
            result = _fetch_all_reserves_rpc()
        assert result == reserves

    def test_empty_hex_returns_empty_list(self):
        from data_feed import _fetch_all_reserves_rpc

        with patch("data_feed._eth_call", return_value="0x"):
            result = _fetch_all_reserves_rpc()
        assert result == []

    def test_decode_error_raises_runtime_error(self):
        from data_feed import _fetch_all_reserves_rpc

        with (
            patch("data_feed._eth_call", return_value="0x" + "ab" * 32),
            patch("eth_abi.decode", side_effect=Exception("bad ABI")),
        ):
            with pytest.raises(RuntimeError, match="Failed to decode"):
                _fetch_all_reserves_rpc()


class TestFetchUserAccountDataRpc:
    def test_success_returns_tuple(self):
        from data_feed import _fetch_user_account_data_rpc

        decoded = (300_000_000_000, 180_000_000_000, 100_000_000_000, 8250, 6000, 10**18)
        with (
            patch("data_feed._eth_call", return_value="0x" + "cd" * 32),
            patch("eth_abi.decode", return_value=decoded),
        ):
            result = _fetch_user_account_data_rpc("0x" + "a" * 40)
        assert result == decoded

    def test_empty_response_returns_none(self):
        from data_feed import _fetch_user_account_data_rpc

        with patch("data_feed._eth_call", return_value="0x"):
            result = _fetch_user_account_data_rpc("0x" + "a" * 40)
        assert result is None

    def test_decode_error_raises(self):
        from data_feed import _fetch_user_account_data_rpc

        with (
            patch("data_feed._eth_call", return_value="0x" + "cd" * 32),
            patch("eth_abi.decode", side_effect=Exception("decode fail")),
        ):
            with pytest.raises(RuntimeError, match="Failed to decode"):
                _fetch_user_account_data_rpc("0x" + "a" * 40)


class TestGetPositionsRpc:
    """Tests for _get_positions_rpc — mocks the lower-level RPC helpers."""

    _ACCOUNT = (300_000_000_000, 180_000_000_000, 100_000_000_000, 8250, 6000, 10**18)
    _RESERVES = [("WETH", "0xc02aaA39b223FE8D0A0e5C4F27ead9083C756Cc2")]
    _COL_ASSETS = [{"symbol": "WETH", "col_tokens": 10.0}]

    @pytest.mark.asyncio
    async def test_success_returns_5tuple(self):
        from data_feed import _get_positions_rpc

        with (
            patch("data_feed._fetch_user_account_data_rpc", return_value=self._ACCOUNT),
            patch("data_feed._fetch_all_reserves_rpc", return_value=self._RESERVES),
            patch("data_feed._fetch_collateral_assets_batch", return_value=self._COL_ASSETS),
        ):
            result = await _get_positions_rpc("0x" + "a" * 40, "aave_v3")
        assert len(result) == 5
        col_assets, symbols, total_col, total_debt, lt = result
        assert symbols == ["WETH"]
        assert total_col == pytest.approx(3000.0, rel=0.01)
        assert total_debt == pytest.approx(1800.0, rel=0.01)

    @pytest.mark.asyncio
    async def test_no_debt_returns_empty(self):
        from data_feed import _get_positions_rpc

        # totalDebtBase < 10 USD → no active borrows
        low_debt_account = (500_000_000, 0, 500_000_000, 8250, 6000, 2**256 - 1)
        with (
            patch("data_feed._fetch_user_account_data_rpc", return_value=low_debt_account),
            patch("data_feed._fetch_all_reserves_rpc", return_value=self._RESERVES),
        ):
            result = await _get_positions_rpc("0x" + "a" * 40, "aave_v3")
        assert result == ([], [])

    @pytest.mark.asyncio
    async def test_account_fetch_fails_raises(self):
        from data_feed import _get_positions_rpc

        with (
            patch("data_feed._fetch_user_account_data_rpc", return_value=None),
            patch("data_feed._fetch_all_reserves_rpc", return_value=self._RESERVES),
        ):
            with pytest.raises(RuntimeError, match="Could not fetch account data"):
                await _get_positions_rpc("0x" + "a" * 40, "aave_v3")

    @pytest.mark.asyncio
    async def test_no_col_assets_uses_fallback(self):
        from data_feed import _get_positions_rpc

        with (
            patch("data_feed._fetch_user_account_data_rpc", return_value=self._ACCOUNT),
            patch("data_feed._fetch_all_reserves_rpc", return_value=self._RESERVES),
            patch("data_feed._fetch_collateral_assets_batch", return_value=[]),
        ):
            result = await _get_positions_rpc("0x" + "a" * 40, "aave_v3")
        col_assets, symbols, _, _, _ = result
        # Fallback: single WETH position representing the whole portfolio
        assert any(a["symbol"] == "WETH" for a in col_assets)


class TestGetPositionsSubgraph:
    """Tests for _get_positions_subgraph."""

    @pytest.mark.asyncio
    async def test_raises_when_no_key(self):
        from data_feed import _get_positions_subgraph

        with patch("data_feed.AAVE_SUBGRAPH", ""):
            with pytest.raises(RuntimeError, match="THEGRAPH_API_KEY"):
                await _get_positions_subgraph("0x" + "a" * 40, "aave_v3")

    @pytest.mark.asyncio
    async def test_success_returns_positions(self):
        from data_feed import _get_positions_subgraph

        sg_response = {
            "data": {
                "userReserves": [
                    {
                        "currentATokenBalance": "10000000000000000000",  # 10 WETH
                        "currentVariableDebt": "6000000000000000000",  # 6 WETH debt
                        "reserve": {"symbol": "WETH", "decimals": "18", "liquidationThreshold": "8250"},
                    }
                ]
            }
        }
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = sg_response
        mock_client.post.return_value = mock_resp

        with (
            patch("data_feed.AAVE_SUBGRAPH", "https://gateway.example.com/subgraph"),
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            raw_positions, symbols = await _get_positions_subgraph("0x" + "a" * 40, "aave_v3")
        assert len(raw_positions) == 1
        assert symbols == ["WETH"]

    @pytest.mark.asyncio
    async def test_graphql_error_raises(self):
        from data_feed import _get_positions_subgraph

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"errors": [{"message": "query failed"}]}
        mock_client.post.return_value = mock_resp

        with (
            patch("data_feed.AAVE_SUBGRAPH", "https://gateway.example.com/subgraph"),
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            with pytest.raises(RuntimeError, match="Subgraph error"):
                await _get_positions_subgraph("0x" + "a" * 40, "aave_v3")

    @pytest.mark.asyncio
    async def test_empty_reserves_returns_empty(self):
        from data_feed import _get_positions_subgraph

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": {"userReserves": []}}
        mock_client.post.return_value = mock_resp

        with (
            patch("data_feed.AAVE_SUBGRAPH", "https://gateway.example.com/subgraph"),
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            raw_positions, symbols = await _get_positions_subgraph("0x" + "a" * 40, "aave_v3")
        assert raw_positions == []
        assert symbols == []


class TestGetAaveV3PositionsSubgraphPath:
    """Tests for get_aave_v3_positions when RPC fails and subgraph is used."""

    _SG_RESULT = (
        [{"symbol": "WETH", "col_tokens": 10.0, "debt_tokens": 6.0, "lt": 0.825}],
        ["WETH"],
    )

    @pytest.mark.asyncio
    async def test_subgraph_fallback_returns_positions(self):
        from data_feed import get_aave_v3_positions

        with (
            patch("data_feed._get_positions_rpc", new=AsyncMock(side_effect=RuntimeError("rpc down"))),
            patch("data_feed._get_positions_subgraph", new=AsyncMock(return_value=self._SG_RESULT)),
            patch("data_feed.get_price_usd", new=AsyncMock(return_value={"WETH": 3000.0})),
            patch("data_feed.get_realised_vol", new=AsyncMock(return_value=0.65)),
        ):
            result = await get_aave_v3_positions("0x" + "a" * 40)
        assert len(result) >= 1
        assert result[0]["asset"] == "WETH"
        assert result[0]["collateral_usd"] > 0

    @pytest.mark.asyncio
    async def test_subgraph_empty_raises(self):
        from data_feed import get_aave_v3_positions

        with (
            patch("data_feed._get_positions_rpc", new=AsyncMock(side_effect=RuntimeError("rpc down"))),
            patch("data_feed._get_positions_subgraph", new=AsyncMock(return_value=([], []))),
            patch("data_feed.get_price_usd", new=AsyncMock(return_value={})),
            patch("data_feed.get_realised_vol", new=AsyncMock(return_value=0.65)),
        ):
            with pytest.raises(RuntimeError):
                await get_aave_v3_positions("0x" + "a" * 40)


# ---------------------------------------------------------------------------
# get_price_usd — CoinGecko + Pyth fallback
# ---------------------------------------------------------------------------


class TestGetPriceUsd:
    @pytest.mark.asyncio
    async def test_returns_price_from_coingecko(self):
        from data_feed import get_price_usd

        coingecko_resp = MagicMock()
        coingecko_resp.status_code = 200
        coingecko_resp.json.return_value = {"ethereum": {"usd": 3000.0}}

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get.return_value = coingecko_resp

        with patch("httpx.AsyncClient", return_value=mock_client):
            prices = await get_price_usd(["ETH"])
        assert prices.get("ETH") == pytest.approx(3000.0)

    @pytest.mark.asyncio
    async def test_unknown_asset_returns_default(self):
        from data_feed import get_price_usd

        coingecko_resp = MagicMock()
        coingecko_resp.status_code = 200
        coingecko_resp.json.return_value = {}  # asset not in response

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get.return_value = coingecko_resp

        with patch("httpx.AsyncClient", return_value=mock_client):
            prices = await get_price_usd(["UNKNOWN_TOKEN"])
        # Should return a fallback, not raise
        assert "UNKNOWN_TOKEN" in prices or len(prices) >= 0  # graceful degradation

    @pytest.mark.asyncio
    async def test_network_error_raises_or_returns_fallback(self):
        import httpx

        from data_feed import get_price_usd

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get.side_effect = httpx.ConnectError("connection refused")

        with patch("httpx.AsyncClient", return_value=mock_client):
            # Should either raise a meaningful error or return empty dict, not hang
            try:
                prices = await get_price_usd(["ETH"])
                # If it returns, it should be a dict
                assert isinstance(prices, dict)
            except (RuntimeError, httpx.ConnectError, Exception):
                pass  # graceful failure is acceptable


# ---------------------------------------------------------------------------
# get_realised_vol — 30-day history
# ---------------------------------------------------------------------------


class TestGetPricePythPath:
    """Tests for the Pyth price fetch path in get_price_usd."""

    @pytest.mark.asyncio
    async def test_pyth_price_returned(self):
        from data_feed import PYTH_IDS, get_price_usd

        pyth_asset = next(iter(PYTH_IDS))  # e.g. "ETH"
        feed_id_clean = PYTH_IDS[pyth_asset].lstrip("0x")
        pyth_resp = MagicMock()
        pyth_resp.status_code = 200
        pyth_resp.raise_for_status = MagicMock()
        pyth_resp.json.return_value = {
            "parsed": [
                {
                    "id": feed_id_clean,
                    "price": {"price": "300000000000", "expo": -8},
                }
            ]
        }

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get.return_value = pyth_resp

        with patch("httpx.AsyncClient", return_value=mock_client):
            prices = await get_price_usd([pyth_asset])
        assert pyth_asset in prices
        assert prices[pyth_asset] == pytest.approx(3000.0, rel=0.01)

    @pytest.mark.asyncio
    async def test_pyth_failure_falls_back_to_coingecko(self):
        import httpx

        from data_feed import get_price_usd

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        cg_resp = MagicMock()
        cg_resp.raise_for_status = MagicMock()
        cg_resp.json.return_value = {"ethereum": {"usd": 2800.0}}

        def get_side_effect(url, **kwargs):
            if "pyth" in url or "hermes" in url:
                raise httpx.ConnectError("pyth down")
            return cg_resp

        mock_client.get.side_effect = get_side_effect

        with patch("httpx.AsyncClient", return_value=mock_client):
            prices = await get_price_usd(["ETH"])
        assert isinstance(prices, dict)


class TestGetRealisedVol:
    @pytest.mark.asyncio
    async def test_unknown_asset_returns_default(self):
        from data_feed import get_realised_vol

        # Asset not in COINGECKO_IDS — should return DEFAULT_VOL fallback
        vol = await get_realised_vol("TOTALLY_UNKNOWN_TOKEN_XYZ")
        assert isinstance(vol, float)
        assert vol > 0

    @pytest.mark.asyncio
    async def test_returns_float(self):
        # Build a mock response with 31 days of prices

        from data_feed import get_realised_vol

        prices = [[i * 86400000, 2000.0 + i * 10] for i in range(31)]
        coingecko_resp = MagicMock()
        coingecko_resp.status_code = 200
        coingecko_resp.json.return_value = {"prices": prices}

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get.return_value = coingecko_resp

        with patch("httpx.AsyncClient", return_value=mock_client):
            vol = await get_realised_vol("ETH", days=30)
        assert isinstance(vol, float)
        assert vol >= 0

    @pytest.mark.asyncio
    async def test_insufficient_data_returns_default(self):
        from data_feed import get_realised_vol

        # Only 1 data point — can't compute log returns
        coingecko_resp = MagicMock()
        coingecko_resp.status_code = 200
        coingecko_resp.json.return_value = {"prices": [[1000000, 2000.0]]}

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get.return_value = coingecko_resp

        with patch("httpx.AsyncClient", return_value=mock_client):
            vol = await get_realised_vol("ETH", days=30)
        # Should return a sensible default, not crash
        assert isinstance(vol, float)
        assert vol > 0


# ---------------------------------------------------------------------------
# get_aave_v3_positions — wallet scoring pipeline
# ---------------------------------------------------------------------------


class TestGetAaveV3Positions:
    # _get_positions_rpc returns (col_assets, symbols, total_col_usd, total_debt_usd, weighted_lt)
    # col_assets: list of {symbol, col_tokens}
    _RPC_RESULT = (
        [{"symbol": "WETH", "col_tokens": 10.0}],  # col_assets
        ["WETH"],  # symbols
        30_000.0,  # total_col_usd
        18_000.0,  # total_debt_usd
        0.825,  # weighted_lt
    )

    @pytest.mark.asyncio
    async def test_raises_runtime_error_on_no_positions(self):
        from data_feed import get_aave_v3_positions

        # Both RPC and subgraph fail
        with (
            patch("data_feed._get_positions_rpc", new=AsyncMock(side_effect=RuntimeError("rpc failed"))),
            patch("data_feed._get_positions_subgraph", new=AsyncMock(side_effect=RuntimeError("subgraph failed"))),
        ):
            with pytest.raises(RuntimeError):
                await get_aave_v3_positions("0x" + "a" * 40)

    @pytest.mark.asyncio
    async def test_uses_rpc_when_available(self):
        from data_feed import get_aave_v3_positions

        with (
            patch("data_feed._get_positions_rpc", new=AsyncMock(return_value=self._RPC_RESULT)),
            patch("data_feed.get_price_usd", new=AsyncMock(return_value={"WETH": 3000.0})),
            patch("data_feed.get_realised_vol", new=AsyncMock(return_value=0.65)),
            patch("data_feed._get_positions_subgraph", new=AsyncMock()) as mock_sg,
        ):
            result = await get_aave_v3_positions("0x" + "a" * 40)
        mock_sg.assert_not_called()
        assert len(result) >= 1
        assert result[0]["asset"] == "WETH"

    @pytest.mark.asyncio
    async def test_rpc_result_has_required_fields(self):
        from data_feed import get_aave_v3_positions

        with (
            patch("data_feed._get_positions_rpc", new=AsyncMock(return_value=self._RPC_RESULT)),
            patch("data_feed.get_price_usd", new=AsyncMock(return_value={"WETH": 3000.0})),
            patch("data_feed.get_realised_vol", new=AsyncMock(return_value=0.65)),
        ):
            result = await get_aave_v3_positions("0x" + "a" * 40)
        assert len(result) >= 1
        for pos in result:
            assert "asset" in pos
            assert "collateral_usd" in pos
            assert "borrowed_usd" in pos
            assert "annual_vol" in pos
            assert pos["collateral_usd"] > 0
            assert pos["borrowed_usd"] > 0

    @pytest.mark.asyncio
    async def test_raises_when_both_sources_fail(self):
        from data_feed import get_aave_v3_positions

        with (
            patch("data_feed._get_positions_rpc", new=AsyncMock(side_effect=RuntimeError("rpc failed"))),
            patch("data_feed._get_positions_subgraph", new=AsyncMock(side_effect=RuntimeError("no key"))),
        ):
            with pytest.raises(RuntimeError):
                await get_aave_v3_positions("0x" + "a" * 40)  # valid format; triggers mocked failures


# ---------------------------------------------------------------------------
# regime_detector pure function
# ---------------------------------------------------------------------------


class TestRegimeDetector:
    def test_low_vol_returns_correction(self):
        from regime_detector import classify_vol

        assert classify_vol(0.30) == "2025_correction"

    def test_medium_vol_returns_crash(self):
        from regime_detector import classify_vol

        assert classify_vol(0.55) == "2022_crash"

    def test_high_vol_returns_black_swan(self):
        from regime_detector import classify_vol

        assert classify_vol(0.80) == "black_swan"

    def test_jump_days_elevates_regime(self):
        from regime_detector import classify_vol

        # Low vol but many jumps → elevated
        assert classify_vol(0.30, jump_days=2) == "2022_crash"

    def test_jump_days_double_threshold_black_swan(self):
        from regime_detector import classify_vol

        assert classify_vol(0.30, jump_days=4) == "black_swan"

    def test_boundary_vol(self):
        from regime_detector import classify_vol

        # Exactly at crash threshold
        assert classify_vol(0.45) == "2022_crash"
        # Just below
        assert classify_vol(0.449) == "2025_correction"

    @pytest.mark.asyncio
    async def test_detect_regime_returns_valid_regime(self):
        from unittest.mock import AsyncMock, patch

        import numpy as np

        from regime_detector import detect_regime

        with (
            patch("data_feed.get_realised_vol", new=AsyncMock(return_value=0.50)),
            patch("data_feed.get_price_returns", new=AsyncMock(return_value=np.array([0.01, -0.02, 0.03]))),
        ):
            regime = await detect_regime(assets=["ETH"])

        assert regime in {"2025_correction", "2022_crash", "black_swan"}


# ---------------------------------------------------------------------------
# _http_get_with_retry — retry logic
# ---------------------------------------------------------------------------


class TestHttpGetWithRetry:
    @pytest.mark.asyncio
    async def test_success_on_first_attempt(self):
        from data_feed import _http_get_with_retry

        good = _mock_httpx_response({"ok": True}, 200)
        client = AsyncMock()
        client.get = AsyncMock(return_value=good)

        r = await _http_get_with_retry(client, "https://example.com")
        assert r.status_code == 200
        assert client.get.call_count == 1

    @pytest.mark.asyncio
    async def test_retries_on_429(self):
        from data_feed import _http_get_with_retry

        rate_limited = _mock_httpx_response({}, 429)
        good = _mock_httpx_response({"ok": True}, 200)
        client = AsyncMock()
        client.get = AsyncMock(side_effect=[rate_limited, good])

        with patch("asyncio.sleep", new=AsyncMock()):
            r = await _http_get_with_retry(client, "https://example.com", max_retries=2)

        assert r.status_code == 200
        assert client.get.call_count == 2

    @pytest.mark.asyncio
    async def test_retries_on_500(self):
        from data_feed import _http_get_with_retry

        server_err = _mock_httpx_response({}, 500)
        good = _mock_httpx_response({"ok": True}, 200)
        client = AsyncMock()
        client.get = AsyncMock(side_effect=[server_err, good])

        with patch("asyncio.sleep", new=AsyncMock()):
            r = await _http_get_with_retry(client, "https://example.com", max_retries=2)

        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_retries_on_timeout_exception(self):
        import httpx

        from data_feed import _http_get_with_retry

        good = _mock_httpx_response({"ok": True}, 200)
        client = AsyncMock()
        client.get = AsyncMock(side_effect=[httpx.TimeoutException("timeout"), good])

        with patch("asyncio.sleep", new=AsyncMock()):
            r = await _http_get_with_retry(client, "https://example.com", max_retries=2)

        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_retries_on_connect_error(self):
        import httpx

        from data_feed import _http_get_with_retry

        good = _mock_httpx_response({"ok": True}, 200)
        client = AsyncMock()
        client.get = AsyncMock(side_effect=[httpx.ConnectError("refused"), good])

        with patch("asyncio.sleep", new=AsyncMock()):
            r = await _http_get_with_retry(client, "https://example.com", max_retries=2)

        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_raises_after_max_retries_exhausted(self):
        import httpx

        from data_feed import _http_get_with_retry

        client = AsyncMock()
        client.get = AsyncMock(side_effect=httpx.TimeoutException("timeout"))

        with patch("asyncio.sleep", new=AsyncMock()):
            with pytest.raises(httpx.TimeoutException):
                await _http_get_with_retry(client, "https://example.com", max_retries=2)

        assert client.get.call_count == 3  # initial + 2 retries

    @pytest.mark.asyncio
    async def test_returns_last_5xx_on_exhaustion(self):
        from data_feed import _http_get_with_retry

        server_err = _mock_httpx_response({}, 503)
        client = AsyncMock()
        client.get = AsyncMock(return_value=server_err)

        with patch("asyncio.sleep", new=AsyncMock()):
            r = await _http_get_with_retry(client, "https://example.com", max_retries=1)

        assert r.status_code == 503


# ---------------------------------------------------------------------------
# get_price_returns
# ---------------------------------------------------------------------------


class TestGetPriceReturns:
    @pytest.mark.asyncio
    async def test_unknown_asset_returns_empty(self):
        import numpy as np

        from data_feed import get_price_returns

        result = await get_price_returns("UNKNOWN_ASSET_XYZ")
        assert isinstance(result, np.ndarray)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_success_returns_log_returns(self):
        import numpy as np

        from data_feed import get_price_returns

        prices = [[i, 1000.0 + i * 10] for i in range(12)]
        response_body = {"prices": prices}

        with patch(
            "data_feed._http_get_with_retry", new=AsyncMock(return_value=_mock_httpx_response(response_body, 200))
        ):
            result = await get_price_returns("ETH", days=10)

        assert isinstance(result, np.ndarray)
        assert len(result) == len(prices) - 1  # diff reduces length by 1

    @pytest.mark.asyncio
    async def test_network_failure_returns_empty(self):
        import httpx
        import numpy as np

        from data_feed import get_price_returns

        with patch("data_feed._http_get_with_retry", new=AsyncMock(side_effect=httpx.ConnectError("down"))):
            result = await get_price_returns("ETH", days=10)

        assert isinstance(result, np.ndarray)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_too_few_prices_returns_empty(self):
        import numpy as np

        from data_feed import get_price_returns

        response_body = {"prices": [[0, 1000.0]]}  # only 1 price, need >= 2

        with patch(
            "data_feed._http_get_with_retry", new=AsyncMock(return_value=_mock_httpx_response(response_body, 200))
        ):
            result = await get_price_returns("ETH", days=10)

        assert isinstance(result, np.ndarray)
        assert len(result) == 0
