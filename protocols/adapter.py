"""
protocols/adapter.py — Abstract base class for lending protocol adapters.

A ProtocolAdapter converts protocol-specific position data into the
normalized portfolio dict that AlmondRiskEngine.run_risk_score() expects.

Adding a new protocol takes < 50 lines: subclass ProtocolAdapter,
implement fetch_positions() and normalize(), and register the class
in PROTOCOL_REGISTRY.

Example
-------
    from protocols.adapter import PROTOCOL_REGISTRY

    adapter = PROTOCOL_REGISTRY["morpho_blue"](rpc_url="https://...")
    positions = await adapter.fetch_positions("0xWalletAddress")
    # positions is ready to pass directly to run_risk_score()

"""

from __future__ import annotations

import abc
import logging
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Morpho Blue GraphQL constants
# ---------------------------------------------------------------------------

_MORPHO_GRAPHQL_URL = "https://blue-api.morpho.org/graphql"

_MORPHO_POSITIONS_QUERY = """
query UserPositions($address: String!) {
  marketPositions(
    where: { userAddress_in: [$address], borrowShares_gt: "0" }
    first: 50
  ) {
    items {
      market {
        lltv
        collateralAsset {
          symbol
          decimals
        }
        loanAsset {
          symbol
          decimals
        }
      }
      state {
        collateralUsd
        borrowAssetsUsd
      }
    }
  }
}
"""

# ---------------------------------------------------------------------------
# Normalised position schema (what the engine consumes)
# ---------------------------------------------------------------------------


class NormalisedPosition(dict):
    """
    A dict with the guaranteed keys AlmondRiskEngine expects:

      asset               str    — ticker / identifier
      current_price       float  — total collateral value in USD
      borrowed_usd        float  — outstanding borrow in USD
      annual_vol          float  — annualised volatility (e.g. 0.65)
      liquidation_threshold float — LT at which protocol liquidates (e.g. 0.825)
      venue               str    — protocol identifier
      weight              float  — portfolio weight for aggregation (default 1.0)
    """


# ---------------------------------------------------------------------------
# Abstract adapter
# ---------------------------------------------------------------------------


class ProtocolAdapter(abc.ABC):
    """
    Base class for all lending-protocol data adapters.

    Subclasses must implement:
      - fetch_positions(wallet: str) -> list[dict]
          Fetch raw position data from the protocol (on-chain RPC, subgraph, etc.)
      - normalize(raw: dict) -> NormalisedPosition
          Convert a single raw position dict to the engine's expected schema.

    The default implementation of get_positions() calls fetch_positions() and
    maps normalize() over the results.
    """

    #: Human-readable protocol name (e.g. "Aave V3")
    name: str = "Unknown Protocol"

    #: Venue string used in NormalisedPosition["venue"] (e.g. "aave_v3")
    venue_id: str = "unknown"

    def __init__(self, rpc_url: Optional[str] = None, **kwargs: Any) -> None:
        self.rpc_url = rpc_url

    @abc.abstractmethod
    async def fetch_positions(self, wallet: str) -> List[Dict[str, Any]]:
        """
        Fetch raw positions for *wallet* from the protocol.

        Returns a list of protocol-specific dicts — one per open position.
        The format is protocol-dependent; normalize() will convert each to
        NormalisedPosition.
        """

    @abc.abstractmethod
    def normalize(self, raw: Dict[str, Any]) -> NormalisedPosition:
        """Convert a single raw protocol position to a NormalisedPosition."""

    async def get_positions(self, wallet: str) -> List[NormalisedPosition]:
        """
        High-level method: fetch + normalize.

        Override this if you need to do cross-position calculations
        (e.g. debt allocation across multiple collateral assets).
        """
        raw_list = await self.fetch_positions(wallet)
        return [self.normalize(r) for r in raw_list]


# ---------------------------------------------------------------------------
# Aave V3 adapter (reference implementation)
# ---------------------------------------------------------------------------


class AaveV3Adapter(ProtocolAdapter):
    """
    Aave V3 adapter backed by data_feed.get_aave_v3_positions().

    This adapter wraps the existing data_feed implementation so all
    protocol adapters share a uniform interface.
    """

    name = "Aave V3"
    venue_id = "aave_v3"

    async def fetch_positions(self, wallet: str) -> List[Dict[str, Any]]:
        from data_feed import get_aave_v3_positions  # late import to avoid circular deps

        return await get_aave_v3_positions(wallet, venue=self.venue_id)

    def normalize(self, raw: Dict[str, Any]) -> NormalisedPosition:
        # data_feed already returns the engine's schema; just wrap it.
        pos = NormalisedPosition(raw)
        pos.setdefault("weight", 1.0)
        pos.setdefault("venue", self.venue_id)
        return pos


# ---------------------------------------------------------------------------
# Stub adapters — implement fetch_positions / normalize to activate
# ---------------------------------------------------------------------------


class MorphoBlueAdapter(ProtocolAdapter):
    """
    Morpho Blue adapter backed by the Morpho Blue GraphQL API.

    Fetches open borrow positions for a wallet via the public API at
    https://blue-api.morpho.org/graphql and returns them in the engine's
    normalised position schema.

    USD values come directly from the API response; annual_vol is fetched
    from data_feed.get_realised_vol() for the collateral asset.
    """

    name = "Morpho Blue"
    venue_id = "morpho_blue"

    async def fetch_positions(self, wallet: str) -> List[Dict[str, Any]]:
        from data_feed import AAVE_V3_LT, DEFAULT_VOL, get_realised_vol

        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.post(
                _MORPHO_GRAPHQL_URL,
                json={"query": _MORPHO_POSITIONS_QUERY, "variables": {"address": wallet.lower()}},
                headers={"Content-Type": "application/json"},
            )
            r.raise_for_status()
            data = r.json()

        if "errors" in data:
            raise RuntimeError(f"Morpho Blue API error: {data['errors']}")

        items = data.get("data", {}).get("marketPositions", {}).get("items", [])
        if not items:
            raise RuntimeError(
                f"No active Morpho Blue borrows found for {wallet}. "
                "Wallet may have no debt or may not be on Ethereum mainnet."
            )

        positions = []
        for item in items:
            market = item.get("market") or {}
            state = item.get("state") or {}

            col_asset = market.get("collateralAsset") or {}
            symbol = col_asset.get("symbol") or "WETH"
            lltv_raw = market.get("lltv")
            lt = int(lltv_raw) / 10**18 if lltv_raw else 0.80  # WAD → float

            col_usd = float(state.get("collateralUsd") or 0.0)
            debt_usd = float(state.get("borrowAssetsUsd") or 0.0)

            if col_usd < 10 or debt_usd < 1:
                continue

            try:
                annual_vol = await get_realised_vol(symbol)
            except Exception as exc:
                logger.warning("get_realised_vol(%s) failed in MorphoBlueAdapter: %s", symbol, exc)
                annual_vol = DEFAULT_VOL.get(symbol, 0.70)

            # Prefer on-chain LT from Morpho lltv; fall back to AAVE_V3_LT table
            liquidation_threshold = AAVE_V3_LT.get(symbol, lt)

            positions.append(
                {
                    "asset": symbol,
                    "collateral_usd": round(col_usd, 2),
                    "borrowed_usd": round(debt_usd, 2),
                    "annual_vol": round(annual_vol, 4),
                    "liquidation_threshold": liquidation_threshold,
                    "venue": self.venue_id,
                    "portfolio_id": wallet,
                }
            )

        return positions

    def normalize(self, raw: Dict[str, Any]) -> NormalisedPosition:
        # fetch_positions already returns the engine's schema; just wrap it.
        pos = NormalisedPosition(raw)
        pos.setdefault("weight", 1.0)
        pos.setdefault("venue", self.venue_id)
        return pos

    async def get_positions(self, wallet: str) -> List[NormalisedPosition]:
        raw_list = await self.fetch_positions(wallet)
        return [self.normalize(r) for r in raw_list]


class CompoundV3Adapter(ProtocolAdapter):
    """
    Compound V3 (Comet) adapter stub.

    To implement: call the Comet contract's userBasic() + collateralBalanceOf()
    methods to get supply/borrow state per market.
    See https://docs.compound.finance/v3/
    """

    name = "Compound V3"
    venue_id = "compound_v3"

    async def fetch_positions(self, wallet: str) -> List[Dict[str, Any]]:
        raise NotImplementedError("CompoundV3Adapter.fetch_positions() is not yet implemented.")

    def normalize(self, raw: Dict[str, Any]) -> NormalisedPosition:
        raise NotImplementedError("CompoundV3Adapter.normalize() is not yet implemented.")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

PROTOCOL_REGISTRY: Dict[str, type[ProtocolAdapter]] = {
    "aave_v3": AaveV3Adapter,
    "morpho_blue": MorphoBlueAdapter,
    # compound_v3 not registered — CompoundV3Adapter is a stub pending implementation
}

__all__ = [
    "ProtocolAdapter",
    "NormalisedPosition",
    "AaveV3Adapter",
    "MorphoBlueAdapter",
    "CompoundV3Adapter",
    "PROTOCOL_REGISTRY",
]
