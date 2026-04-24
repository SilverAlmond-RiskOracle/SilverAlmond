"""
client.py — Python SDK for the Silver Almond Risk Oracle API.

Provides a typed, minimal client so callers don't have to construct
raw HTTP requests.

Quick start
-----------
    from client import SilverAlmondClient, Position

    client = SilverAlmondClient(api_key="your-key", base_url="https://your-host")

    # Score a single position
    result = client.score([
        Position(
            asset="ETH",
            collateral_usd=50_000,
            borrowed_usd=30_000,
            annual_vol=0.65,
            liquidation_threshold=0.825,
            venue="aave_v3",
        )
    ], regime="2022_crash")

    print(result.liquidation_probability_7d)
    print(result.explainability)

    # Score a wallet automatically
    result = client.score_wallet("0xYourWallet", venue="aave_v3")

Async usage
-----------
    import asyncio
    from client import AsyncSilverAlmondClient, Position

    async def main():
        async with AsyncSilverAlmondClient(api_key="your-key") as client:
            result = await client.score([Position(...)])

    asyncio.run(main())
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    import httpx

    _HTTPX = True
except ImportError:
    _HTTPX = False


# ---------------------------------------------------------------------------
# Request / response types
# ---------------------------------------------------------------------------


@dataclass
class Position:
    """A single DeFi lending position to score."""

    asset: str
    collateral_usd: float
    borrowed_usd: float
    annual_vol: float = 0.65
    liquidation_threshold: Optional[float] = None
    weight: float = 1.0
    venue: str = "aave_v3"
    portfolio_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "asset": self.asset,
            "collateral_usd": self.collateral_usd,
            "borrowed_usd": self.borrowed_usd,
            "annual_vol": self.annual_vol,
            "weight": self.weight,
            "venue": self.venue,
        }
        if self.liquidation_threshold is not None:
            d["liquidation_threshold"] = self.liquidation_threshold
        if self.portfolio_id is not None:
            d["portfolio_id"] = self.portfolio_id
        return d


@dataclass
class ScoreResult:
    """Typed wrapper around the /v1/score response."""

    portfolio_id: str
    liquidation_probability_24h: float
    liquidation_probability_7d: float
    expected_loss_usd: float
    value_at_risk_95: float
    conditional_var_95: float
    expected_shortfall_95: float
    confidence_interval_95: List[float]
    highest_risk_exposures: List[Dict[str, Any]]
    explainability: Dict[str, Any]
    sensitivity: Dict[str, Any]
    simulation_metadata: Dict[str, Any]
    # wallet endpoint extras
    positions_fetched: Optional[List[Dict[str, Any]]] = None
    model_notes: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScoreResult":
        """
        Build a ScoreResult from a raw API response dict.

        Uses ``.get()`` with safe defaults for every field so that partial
        responses (e.g. during API version transitions) do not raise KeyError.
        """
        return cls(
            portfolio_id=d.get("portfolio_id", "unknown"),
            liquidation_probability_24h=float(d.get("liquidation_probability_24h", 0.0)),
            liquidation_probability_7d=float(d.get("liquidation_probability_7d", 0.0)),
            expected_loss_usd=float(d.get("expected_loss_usd", 0.0)),
            value_at_risk_95=float(d.get("value_at_risk_95", 0.0)),
            conditional_var_95=float(d.get("conditional_var_95", 0.0)),
            expected_shortfall_95=float(d.get("expected_shortfall_95", 0.0)),
            confidence_interval_95=list(d.get("confidence_interval_95", [0.0, 0.0])),
            highest_risk_exposures=list(d.get("highest_risk_exposures", [])),
            explainability=dict(d.get("explainability", {})),
            sensitivity=dict(d.get("sensitivity", {})),
            simulation_metadata=dict(d.get("simulation_metadata", {})),
            positions_fetched=d.get("positions_fetched"),
            model_notes=d.get("model_notes"),
        )


# ---------------------------------------------------------------------------
# Synchronous client
# ---------------------------------------------------------------------------


class SilverAlmondClient:
    """
    Synchronous client for the Silver Almond Risk Oracle.

    Parameters
    ----------
    api_key:
        Your API key. Falls back to the SILVER_ALMOND_API_KEY environment variable.
    base_url:
        Base URL of the API server. Defaults to http://localhost:8000.
    timeout:
        Request timeout in seconds (default 30s — simulations can take 4–6s).
    """

    DEFAULT_BASE_URL = "http://localhost:8000"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        if not _HTTPX:
            raise ImportError("httpx is required: pip install httpx")
        self._api_key = api_key or os.environ.get("SILVER_ALMOND_API_KEY", "")
        self._base_url = (base_url or os.environ.get("SILVER_ALMOND_BASE_URL", self.DEFAULT_BASE_URL)).rstrip("/")
        self._headers = {"X-API-Key": self._api_key, "Content-Type": "application/json"}
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "SilverAlmondClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        resp = self._client.request(
            method,
            f"{self._base_url}{path}",
            headers=self._headers,
            **kwargs,
        )
        if resp.status_code >= 400:
            raise ValueError(f"API error {resp.status_code}: {resp.text}")
        return resp.json()

    def health(self) -> Dict[str, Any]:
        """GET /v1/health — liveness check (no auth required)."""
        return self._client.get(f"{self._base_url}/v1/health").json()

    def metrics(self) -> Dict[str, Any]:
        """GET /v1/metrics — runtime metrics (no auth required)."""
        return self._client.get(f"{self._base_url}/v1/metrics").json()

    def regimes(self) -> Dict[str, Any]:
        """GET /v1/regimes — list available regimes."""
        return self._request("GET", "/v1/regimes")

    def set_regime(self, regime: str) -> Dict[str, Any]:
        """POST /v1/regime — set server-wide default regime."""
        return self._request("POST", "/v1/regime", json={"regime": regime})

    def score(
        self,
        positions: List[Position],
        regime: Optional[str] = None,
    ) -> ScoreResult:
        """
        POST /v1/score — run a full risk score for a portfolio.

        Parameters
        ----------
        positions:
            1–8 positions to score.
        regime:
            Optional regime override. One of: "2025_correction", "2022_crash",
            "black_swan". Uses server default if omitted.

        Returns
        -------
        ScoreResult
        """
        payload: Dict[str, Any] = {"positions": [p.to_dict() for p in positions]}
        if regime:
            payload["regime"] = regime
        return ScoreResult.from_dict(self._request("POST", "/v1/score", json=payload))

    def score_wallet(
        self,
        wallet: str,
        venue: str = "aave_v3",
        regime: Optional[str] = None,
    ) -> ScoreResult:
        """
        POST /v1/score/wallet — score a wallet address (auto-fetches positions).

        Parameters
        ----------
        wallet:
            Ethereum wallet address (0x..., 42 chars).
        venue:
            Lending venue. Currently only "aave_v3" is supported.
        regime:
            Optional regime override.

        Returns
        -------
        ScoreResult (includes positions_fetched and model_notes)
        """
        payload: Dict[str, Any] = {"wallet": wallet, "venue": venue}
        if regime:
            payload["regime"] = regime
        return ScoreResult.from_dict(self._request("POST", "/v1/score/wallet", json=payload))

    def backtest(self) -> Dict[str, Any]:
        """GET /v1/backtest — latest backtest validation results."""
        return self._request("GET", "/v1/backtest")


# ---------------------------------------------------------------------------
# Async client
# ---------------------------------------------------------------------------


class AsyncSilverAlmondClient:
    """
    Async client for the Silver Almond Risk Oracle (httpx.AsyncClient).

    Usage::

        async with AsyncSilverAlmondClient(api_key="...") as client:
            result = await client.score([Position(...)])
    """

    DEFAULT_BASE_URL = "http://localhost:8000"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        if not _HTTPX:
            raise ImportError("httpx is required: pip install httpx")
        self._api_key = api_key or os.environ.get("SILVER_ALMOND_API_KEY", "")
        self._base_url = (base_url or os.environ.get("SILVER_ALMOND_BASE_URL", self.DEFAULT_BASE_URL)).rstrip("/")
        self._headers = {"X-API-Key": self._api_key, "Content-Type": "application/json"}
        self._client = httpx.AsyncClient(timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "AsyncSilverAlmondClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def _request(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        resp = await self._client.request(
            method,
            f"{self._base_url}{path}",
            headers=self._headers,
            **kwargs,
        )
        if resp.status_code >= 400:
            raise ValueError(f"API error {resp.status_code}: {resp.text}")
        return resp.json()

    async def score(
        self,
        positions: List[Position],
        regime: Optional[str] = None,
    ) -> ScoreResult:
        """Async POST /v1/score."""
        payload: Dict[str, Any] = {"positions": [p.to_dict() for p in positions]}
        if regime:
            payload["regime"] = regime
        return ScoreResult.from_dict(await self._request("POST", "/v1/score", json=payload))

    async def score_wallet(
        self,
        wallet: str,
        venue: str = "aave_v3",
        regime: Optional[str] = None,
    ) -> ScoreResult:
        """Async POST /v1/score/wallet."""
        payload: Dict[str, Any] = {"wallet": wallet, "venue": venue}
        if regime:
            payload["regime"] = regime
        return ScoreResult.from_dict(await self._request("POST", "/v1/score/wallet", json=payload))
