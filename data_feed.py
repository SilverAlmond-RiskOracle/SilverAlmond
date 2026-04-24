"""
Silver Almond Risk Systems — Real-time data feed

Three sources, all free and keyless by default:
  1. CoinGecko    — current price + 30-day daily history (realised vol)
  2. Pyth Network — sub-second price updates as a faster price fallback
  3. Aave V3 TheGraph subgraph — on-chain positions by wallet address

Usage:
  prices = await get_price_usd(["ETH", "WBTC"])
  vol    = await get_realised_vol("ETH", days=30)
  pos    = await get_aave_v3_positions("0xABC...")
"""

import asyncio
import logging
import math
import os
import time
from typing import Dict, List, Optional

import httpx
import numpy as np

# ── Asset registries ──────────────────────────────────────────────────────────

# CoinGecko coin IDs
COINGECKO_IDS: Dict[str, str] = {
    "ETH": "ethereum",
    "WETH": "ethereum",
    "BTC": "bitcoin",
    "WBTC": "wrapped-bitcoin",
    "stETH": "staked-ether",
    "wstETH": "wrapped-steth",
    "rETH": "rocket-pool-eth",
    "cbETH": "coinbase-wrapped-staked-eth",
    "CRV": "curve-dao-token",
    "UNI": "uniswap",
    "LINK": "chainlink",
    "AAVE": "aave",
    "SNX": "havven",
    "MKR": "maker",
    "USDC": "usd-coin",
    "USDT": "tether",
    "DAI": "dai",
    "sDAI": "savings-dai",
    "LUSD": "liquity-usd",
}

# Pyth price feed IDs (hex)
PYTH_IDS: Dict[str, str] = {
    "ETH": "0xff61491a931112ddf1bd8147cd1b641375f79f5825126d665480874634fd0ace",
    "WETH": "0xff61491a931112ddf1bd8147cd1b641375f79f5825126d665480874634fd0ace",
    "BTC": "0xe62df6c8b4a85fe1a67db44dc12de5db330f7ac66b72dc658afedf0f4a415b43",
    "WBTC": "0xe62df6c8b4a85fe1a67db44dc12de5db330f7ac66b72dc658afedf0f4a415b43",
    "stETH": "0x846ae1bdb6300b817cee5fdee2a6da192775030db5615b94a465f53bd40850b5",
    "CRV": "0xa19d04ac696c7a6616d291c7e5d1377cc8be437c327b75adb5dc1bad745fcae8",
    "UNI": "0x78d185a741d07edb3412b09008b7c5cfb9bbbd7d568bf00ba737b456ba171501",
    "LINK": "0x8ac0c70fff57e9aefdf5edf44b51d62c2d433653cbb2cf5cc06bb115af04d221",
    "AAVE": "0x2b9ab1e972a281585084148ba1389800799bd4be63b957507db1349314e47445",
}

# Aave V3 Ethereum liquidation thresholds (basis points → float)
AAVE_V3_LT: Dict[str, float] = {
    "WETH": 0.825,
    "ETH": 0.825,
    "wstETH": 0.825,
    "stETH": 0.825,
    "rETH": 0.825,
    "cbETH": 0.825,
    "WBTC": 0.780,
    "USDC": 0.760,
    "USDT": 0.760,
    "DAI": 0.770,
    "sDAI": 0.770,
    "LINK": 0.770,
    "AAVE": 0.700,
    "CRV": 0.620,
    "UNI": 0.770,
    "MKR": 0.650,
    "SNX": 0.490,
}

# Reasonable annual vol estimates as fallback when price history unavailable
DEFAULT_VOL: Dict[str, float] = {
    "ETH": 0.65,
    "WETH": 0.65,
    "stETH": 0.67,
    "wstETH": 0.67,
    "rETH": 0.66,
    "cbETH": 0.66,
    "BTC": 0.55,
    "WBTC": 0.56,
    "CRV": 1.10,
    "UNI": 0.90,
    "LINK": 0.85,
    "AAVE": 0.95,
    "SNX": 1.20,
    "MKR": 0.80,
    "USDC": 0.005,
    "USDT": 0.005,
    "DAI": 0.005,
    "sDAI": 0.005,
    "LUSD": 0.01,
    "MATIC": 0.95,
    "WMATIC": 0.95,
    "stMATIC": 0.97,
    "MaticX": 0.97,
    "EURS": 0.05,
    "agEUR": 0.05,
    "miMATIC": 0.05,
    "SUSHI": 1.10,
    "BAL": 0.85,
    "GHST": 1.20,
    "DPI": 0.85,
}

COINGECKO_BASE = "https://api.coingecko.com/api/v3"
PYTH_BASE = "https://hermes.pyth.network/v2"

logger = logging.getLogger(__name__)

# TheGraph decentralized network — requires free API key from thegraph.com/studio
# Set THEGRAPH_API_KEY in .env to enable subgraph fallback
_THEGRAPH_KEY = os.getenv("THEGRAPH_API_KEY", "")
AAVE_SUBGRAPH = (
    f"https://gateway.thegraph.com/api/{_THEGRAPH_KEY}/subgraphs/id/JCNWRypm7FYwV8fx5HhzZPSFaMxgkPuw4TnKzXwBFuoV"
    if _THEGRAPH_KEY
    else ""
)

# ── Aave V3 on-chain RPC constants ────────────────────────────────────────────
# Primary data source — direct eth_call, no API key required

# Primary RPC endpoint — configurable via env var for production deployments.
# Set SILVER_ALMOND_ETH_RPC to a private/authenticated endpoint (Alchemy, Infura,
# QuickNode) to improve reliability and avoid public rate limits.
ETH_RPC = os.getenv("SILVER_ALMOND_ETH_RPC", "https://1rpc.io/eth")
_ETH_RPC_FALLBACKS = [
    "https://eth.llamarpc.com",  # LlamaRPC — no key, high rate limit
    "https://rpc.ankr.com/eth",  # Ankr public endpoint
    "https://cloudflare-eth.com",  # Cloudflare — rate-limited but reliable
]
DATA_PROVIDER = "0x7B4EB56E7CD4b454BA8ff71E4518426369a138a3"  # Aave V3 ProtocolDataProvider
AAVE_V3_POOL = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"  # Aave V3 Pool

# Function selectors (keccak256(sig)[:4]) — verified
_SEL_GET_ALL_RESERVES = "0xb316ff89"  # getAllReservesTokens()
_SEL_GET_USER_RESERVE = "0x28dd2d01"  # getUserReserveData(address,address)
_SEL_GET_RESERVE_CONFIG = "0x3e150141"  # getReserveConfigurationData(address)
_SEL_GET_USER_ACCOUNT = "0xbf92857c"  # getUserAccountData(address)

# Aave V3 aToken → underlying symbol map (Ethereum mainnet)
ATOKEN_SYMBOL: Dict[str, str] = {
    "aEthWETH": "WETH",
    "aWETH": "WETH",
    "aEthWBTC": "WBTC",
    "aWBTC": "WBTC",
    "aEthUSDC": "USDC",
    "aUSDC": "USDC",
    "aEthUSDT": "USDT",
    "aUSDT": "USDT",
    "aEthDAI": "DAI",
    "aDAI": "DAI",
    "aEthLINK": "LINK",
    "aLINK": "LINK",
    "aEthAAVE": "AAVE",
    "aAAVE": "AAVE",
    "aEthCRV": "CRV",
    "aCRV": "CRV",
    "aEthUNI": "UNI",
    "aUNI": "UNI",
    "aEthMKR": "MKR",
    "aMKR": "MKR",
    "aEthSNX": "SNX",
    "aSNX": "SNX",
    "awstETH": "wstETH",
    "aEthwstETH": "wstETH",
    "arETH": "rETH",
    "aEthrETH": "rETH",
    "acbETH": "cbETH",
    "aEthcbETH": "cbETH",
    "asDAI": "sDAI",
}

# Simple in-process cache — avoids hammering CoinGecko rate limits
_price_cache: Dict[str, tuple] = {}  # asset -> (price, timestamp)
_vol_cache: Dict[str, tuple] = {}  # asset -> (vol, timestamp)
PRICE_TTL = 60  # seconds — refresh prices every minute
VOL_TTL = 3600  # seconds — refresh vol every hour

# ── HTTP helpers ──────────────────────────────────────────────────────────────

_RETRYABLE_EXCEPTIONS = (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError)


async def _http_get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: Optional[dict] = None,
    max_retries: int = 2,
    base_delay: float = 0.25,
) -> httpx.Response:
    """
    GET *url* with exponential-backoff retry for transient failures.

    Retries on: TimeoutException, ConnectError, RemoteProtocolError,
    HTTP 429 (rate-limit), and HTTP 5xx (server errors).
    On the final attempt the response is returned as-is so callers can
    inspect the status code via raise_for_status().
    """
    for attempt in range(max_retries + 1):
        try:
            r = await client.get(url, params=params)
            if (r.status_code == 429 or r.status_code >= 500) and attempt < max_retries:
                await asyncio.sleep(base_delay * (2**attempt))
                continue
            return r
        except _RETRYABLE_EXCEPTIONS as exc:
            if attempt < max_retries:
                logger.debug("HTTP GET transient error (attempt %d/%d): %s", attempt + 1, max_retries, exc)
                await asyncio.sleep(base_delay * (2**attempt))
            else:
                raise
    raise RuntimeError("Unexpected retry loop exit")  # unreachable


# ── Price ─────────────────────────────────────────────────────────────────────


async def get_price_usd(assets: List[str]) -> Dict[str, float]:
    """
    Fetch current USD price for a list of asset tickers.
    Uses Pyth first (sub-second), falls back to CoinGecko.
    Results are cached for PRICE_TTL seconds.
    """
    now = time.time()
    result = {}
    needed = []

    for asset in assets:
        cached = _price_cache.get(asset)
        if cached and now - cached[1] < PRICE_TTL:
            result[asset] = cached[0]
        else:
            needed.append(asset)

    if not needed:
        return result

    # Try Pyth first for assets that have a feed ID
    pyth_assets = [a for a in needed if a in PYTH_IDS]
    other_assets = [a for a in needed if a not in PYTH_IDS]

    async with httpx.AsyncClient(timeout=10.0) as client:
        if pyth_assets:
            try:
                ids_params = "&".join(f"ids[]={PYTH_IDS[a]}" for a in pyth_assets)
                r = await _http_get_with_retry(client, f"{PYTH_BASE}/updates/price/latest?{ids_params}")
                r.raise_for_status()
                parsed = r.json().get("parsed", [])
                id_to_price = {entry["id"]: entry["price"]["price"] * 10 ** entry["price"]["expo"] for entry in parsed}
                for asset in pyth_assets:
                    feed_id = PYTH_IDS[asset].lstrip("0x")
                    if feed_id in id_to_price:
                        price = id_to_price[feed_id]
                        result[asset] = price
                        _price_cache[asset] = (price, now)
                    else:
                        other_assets.append(asset)
            except Exception as exc:
                logger.warning("Pyth price fetch failed for %s: %s", pyth_assets, exc)
                other_assets.extend(pyth_assets)

        # CoinGecko fallback for remaining assets
        if other_assets:
            cg_ids = {a: COINGECKO_IDS[a] for a in other_assets if a in COINGECKO_IDS}
            if cg_ids:
                try:
                    ids_str = ",".join(set(cg_ids.values()))
                    r = await _http_get_with_retry(
                        client,
                        f"{COINGECKO_BASE}/simple/price",
                        params={"ids": ids_str, "vs_currencies": "usd"},
                    )
                    r.raise_for_status()
                    data = r.json()
                    for asset, cg_id in cg_ids.items():
                        price = data.get(cg_id, {}).get("usd")
                        if price:
                            result[asset] = float(price)
                            _price_cache[asset] = (float(price), now)
                except Exception as exc:
                    logger.warning("CoinGecko price fetch failed for %s: %s", list(cg_ids), exc)

    return result


# ── Realised vol ──────────────────────────────────────────────────────────────


async def get_realised_vol(asset: str, days: int = 30) -> float:
    """
    Compute annualised realised volatility from daily close prices.
    Uses CoinGecko 30-day history.
    Falls back to DEFAULT_VOL if unavailable.
    """
    now = time.time()
    cached = _vol_cache.get(asset)
    if cached and now - cached[1] < VOL_TTL:
        return cached[0]

    cg_id = COINGECKO_IDS.get(asset)
    if not cg_id:
        return DEFAULT_VOL.get(asset, 0.70)

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await _http_get_with_retry(
                client,
                f"{COINGECKO_BASE}/coins/{cg_id}/market_chart",
                params={"vs_currency": "usd", "days": days, "interval": "daily"},
            )
            r.raise_for_status()
            prices_raw = r.json().get("prices", [])
            if len(prices_raw) < 5:
                raise ValueError("insufficient data")

            closes = np.array([p[1] for p in prices_raw], dtype=np.float64)
            log_ret = np.diff(np.log(closes))
            daily_vol = float(np.std(log_ret, ddof=1))
            annual_vol = daily_vol * math.sqrt(365)

    except Exception as exc:
        logger.warning("get_realised_vol(%s, %d) failed, using default: %s", asset, days, exc)
        annual_vol = DEFAULT_VOL.get(asset, 0.70)

    _vol_cache[asset] = (annual_vol, now)
    return annual_vol


async def get_price_returns(asset: str, days: int = 10) -> np.ndarray:
    """
    Fetch daily log-returns for *asset* over the past *days* calendar days.

    Returns an np.ndarray of log-returns (length ≈ days − 1).
    Falls back to an empty array if the asset is unknown or the request fails.
    Used by regime_detector.detect_regime() for jump detection.
    """
    cg_id = COINGECKO_IDS.get(asset)
    if not cg_id:
        return np.array([], dtype=np.float64)

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await _http_get_with_retry(
                client,
                f"{COINGECKO_BASE}/coins/{cg_id}/market_chart",
                params={"vs_currency": "usd", "days": days, "interval": "daily"},
            )
            r.raise_for_status()
            prices_raw = r.json().get("prices", [])
            if len(prices_raw) < 2:
                return np.array([], dtype=np.float64)
            closes = np.array([p[1] for p in prices_raw], dtype=np.float64)
            return np.diff(np.log(closes))
    except Exception as exc:
        logger.warning("get_price_returns(%s, %d) failed: %s", asset, days, exc)
        return np.array([], dtype=np.float64)


# ── Aave V3 position fetching (RPC-first, TheGraph fallback) ──────────────────


def _eth_call(to: str, data: str) -> str:
    """
    Synchronous eth_call via JSON-RPC with automatic fallback.
    Tries the primary RPC first; on connection error or 5xx, rotates through
    _ETH_RPC_FALLBACKS before raising.
    """
    import requests as _req

    endpoints = [ETH_RPC] + _ETH_RPC_FALLBACKS
    last_exc: Exception = RuntimeError("No RPC endpoints configured")
    for endpoint in endpoints:
        try:
            resp = _req.post(
                endpoint,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "eth_call",
                    "params": [{"to": to, "data": data}, "latest"],
                },
                timeout=10,
            )
            resp.raise_for_status()
            result = resp.json()
            if "error" in result:
                raise RuntimeError(f"eth_call error: {result['error']}")
            return result["result"]
        except (RuntimeError, _req.exceptions.RequestException) as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"All RPC endpoints failed. Last error: {last_exc}") from last_exc


def _eth_call_batch(calls: list) -> list:
    """
    Execute multiple eth_calls in a single JSON-RPC batch request with fallback.
    calls: list of (to, data) tuples.
    Returns list of result strings (or None on per-call error).
    """
    import requests as _req

    batch = [
        {"jsonrpc": "2.0", "id": i, "method": "eth_call", "params": [{"to": to, "data": data}, "latest"]}
        for i, (to, data) in enumerate(calls)
    ]
    endpoints = [ETH_RPC] + _ETH_RPC_FALLBACKS
    last_exc: Exception = RuntimeError("No RPC endpoints configured")
    for endpoint in endpoints:
        try:
            resp = _req.post(endpoint, json=batch, timeout=30)
            resp.raise_for_status()
            results_by_id = {r["id"]: r for r in resp.json()}
            out: list = []
            for i in range(len(calls)):
                r = results_by_id.get(i)
                if r is None or "error" in r:
                    out.append(None)
                else:
                    out.append(r["result"])
            return out
        except _req.exceptions.RequestException as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"All RPC endpoints failed for batch call. Last error: {last_exc}") from last_exc


def _addr_to_param(addr: str) -> str:
    """Pad an Ethereum address to 32-byte ABI parameter."""
    return addr.lower().replace("0x", "").zfill(64)


def _fetch_all_reserves_rpc() -> List[tuple]:
    """
    Call getAllReservesTokens() on the Aave V3 ProtocolDataProvider.
    Returns list of (symbol, token_address).
    """
    from eth_abi import decode as abi_decode

    raw = _eth_call(DATA_PROVIDER, _SEL_GET_ALL_RESERVES)
    if not raw or raw == "0x":
        return []
    try:
        raw_bytes = bytes.fromhex(raw[2:])
        # Return type: (string symbol, address tokenAddress)[] — ABI-encoded dynamic array
        decoded = abi_decode(["(string,address)[]"], raw_bytes)
        return list(decoded[0])  # [(symbol, addr), ...]
    except Exception as exc:
        raise RuntimeError(f"Failed to decode getAllReservesTokens response: {exc}") from exc


def _fetch_user_reserve_rpc(asset_addr: str, wallet: str) -> tuple:
    """
    Call getUserReserveData(address asset, address user).
    Returns (currentATokenBalance, currentStableDebt, currentVariableDebt,
             principalStableDebt, scaledVariableDebt, stableBorrowRate,
             liquidityRate, stableRateLastUpdated, usageAsCollateralEnabled)
    """
    from eth_abi import decode as abi_decode

    calldata = _SEL_GET_USER_RESERVE + _addr_to_param(asset_addr) + _addr_to_param(wallet)
    raw = _eth_call(DATA_PROVIDER, calldata)
    if not raw or raw == "0x":
        return None
    try:
        raw_bytes = bytes.fromhex(raw[2:])
        decoded = abi_decode(
            ["uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint40", "bool"],
            raw_bytes,
        )
        return decoded
    except Exception as exc:
        raise RuntimeError(f"Failed to decode getUserReserveData response: {exc}") from exc


def _fetch_reserve_config_rpc(asset_addr: str) -> tuple:
    """
    Call getReserveConfigurationData(address asset).
    Returns (decimals, ltv, liquidationThreshold, liquidationBonus,
             reserveFactor, usageAsCollateralEnabled, borrowingEnabled,
             stableBorrowRateEnabled, isActive, isFrozen)
    """
    from eth_abi import decode as abi_decode

    calldata = _SEL_GET_RESERVE_CONFIG + _addr_to_param(asset_addr)
    raw = _eth_call(DATA_PROVIDER, calldata)
    if not raw or raw == "0x":
        return None
    try:
        raw_bytes = bytes.fromhex(raw[2:])
        decoded = abi_decode(
            ["uint256", "uint256", "uint256", "uint256", "uint256", "bool", "bool", "bool", "bool", "bool"],
            raw_bytes,
        )
        return decoded
    except Exception as exc:
        raise RuntimeError(f"Failed to decode getReserveConfigurationData response: {exc}") from exc


def _fetch_user_account_data_rpc(wallet: str) -> tuple:
    """
    Call getUserAccountData(address user) on Aave V3 Pool.
    Returns (totalCollateralBase, totalDebtBase, availableBorrowsBase,
             currentLiquidationThreshold, ltv, healthFactor)
    All base values are in USD * 10^8.
    healthFactor is in WAD (10^18). MAX_UINT256 means no borrows.
    """
    from eth_abi import decode as abi_decode

    calldata = _SEL_GET_USER_ACCOUNT + _addr_to_param(wallet)
    raw = _eth_call(AAVE_V3_POOL, calldata)
    if not raw or raw == "0x":
        return None
    try:
        raw_bytes = bytes.fromhex(raw[2:])
        decoded = abi_decode(
            ["uint256", "uint256", "uint256", "uint256", "uint256", "uint256"],
            raw_bytes,
        )
        return decoded  # (totalCollateralBase, totalDebtBase, availableBorrows, currentLT, ltv, hf)
    except Exception as exc:
        raise RuntimeError(f"Failed to decode getUserAccountData response: {exc}") from exc


def _fetch_collateral_assets_batch(wallet: str, reserves: list) -> List[Dict]:
    """
    Fetch aToken balances and reserve configs for all reserves in two batch calls.
    Returns a list of {symbol, col_tokens, decimals} for reserves where aToken > 0.
    """
    from eth_abi import decode as abi_decode

    # Batch 1: getUserReserveData for all reserves
    user_calls = [
        (DATA_PROVIDER, _SEL_GET_USER_RESERVE + _addr_to_param(addr) + _addr_to_param(wallet)) for _, addr in reserves
    ]
    user_results = _eth_call_batch(user_calls)

    # Identify which reserves have non-zero aToken balances
    active_idx = []
    active_atokens = []
    for i, raw in enumerate(user_results):
        if not raw or raw == "0x":
            continue
        try:
            decoded = abi_decode(
                ["uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint256", "uint40", "bool"],
                bytes.fromhex(raw[2:]),
            )
            atoken_bal = decoded[0]
            if atoken_bal > 0:
                active_idx.append(i)
                active_atokens.append(atoken_bal)
        except Exception as exc:
            logger.warning("Failed to decode getUserReserveData for reserve index %d: %s", i, exc)
            continue

    if not active_idx:
        return []

    # Batch 2: getReserveConfigurationData only for active reserves
    config_calls = [(DATA_PROVIDER, _SEL_GET_RESERVE_CONFIG + _addr_to_param(reserves[i][1])) for i in active_idx]
    config_results = _eth_call_batch(config_calls)

    col_assets = []
    for j, i in enumerate(active_idx):
        sym = reserves[i][0]
        raw_cfg = config_results[j]
        if not raw_cfg or raw_cfg == "0x":
            continue
        try:
            cfg = abi_decode(
                ["uint256", "uint256", "uint256", "uint256", "uint256", "bool", "bool", "bool", "bool", "bool"],
                bytes.fromhex(raw_cfg[2:]),
            )
        except Exception as exc:
            logger.warning("Failed to decode getReserveConfigurationData for %s: %s", reserves[i][0], exc)
            continue
        decimals = int(cfg[0])
        col_tokens = active_atokens[j] / (10**decimals)
        clean_sym = ATOKEN_SYMBOL.get(sym, sym)
        col_assets.append({"symbol": clean_sym, "col_tokens": col_tokens})

    return col_assets


async def _get_positions_rpc(wallet: str, venue: str) -> tuple:
    """
    Fetch Aave V3 positions via direct eth_call — no API key required.

    Uses getUserAccountData (Pool) for correct aggregate LT (Aave's own risk-weighting),
    then fetches per-asset collateral breakdown via batch RPC calls (2 HTTP requests
    for all 65 reserves — no per-call timeout issues).

    Returns (col_assets, symbols, total_col_usd, total_debt_usd, weighted_lt)
    """
    import concurrent.futures

    loop = asyncio.get_event_loop()

    # Step 1: aggregate account data + reserve list (2 requests in parallel)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        acct_future = loop.run_in_executor(pool, _fetch_user_account_data_rpc, wallet)
        rsrv_future = loop.run_in_executor(pool, _fetch_all_reserves_rpc)
        account, reserves = await asyncio.gather(acct_future, rsrv_future)

    if not account:
        raise RuntimeError(f"Could not fetch account data for {wallet}")
    if not reserves:
        raise RuntimeError("Could not fetch Aave V3 reserve list from RPC")

    total_col_base, total_debt_base, _, lt_bps, _, hf_raw = account
    _PRICE_BASE = 10**8
    _WAD = 10**18

    total_col_usd = total_col_base / _PRICE_BASE
    total_debt_usd = total_debt_base / _PRICE_BASE
    weighted_lt = lt_bps / 10_000

    if total_debt_usd < 10 or total_col_usd < 10:
        return [], []

    if hf_raw >= (2**256 - 1) // _WAD:  # no active borrows (health factor = infinity)
        return [], []

    # Step 2: fetch collateral assets via batch RPC (2 HTTP requests total)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        col_assets = await loop.run_in_executor(pool, _fetch_collateral_assets_batch, wallet, reserves)

    if not col_assets:
        # Fallback: represent entire portfolio as a single position
        col_assets = [{"symbol": "WETH", "col_tokens": total_col_usd}]

    return col_assets, [a["symbol"] for a in col_assets], total_col_usd, total_debt_usd, weighted_lt


_AAVE_V3_SUBGRAPH_QUERY = """
query UserPositions($user: String!) {
  userReserves(
    where: { user: $user, currentVariableDebt_gt: "0" }
    first: 50
  ) {
    currentVariableDebt
    currentATokenBalance
    reserve { symbol decimals liquidationThreshold }
  }
}
"""


async def _get_positions_subgraph(wallet: str, venue: str) -> tuple:
    """Fetch Aave V3 positions via TheGraph subgraph — requires THEGRAPH_API_KEY in .env."""
    if not AAVE_SUBGRAPH:
        raise RuntimeError("THEGRAPH_API_KEY not set in .env")

    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            AAVE_SUBGRAPH,
            json={"query": _AAVE_V3_SUBGRAPH_QUERY, "variables": {"user": wallet.lower()}},
        )
        r.raise_for_status()
        data = r.json()

    if "errors" in data:
        raise RuntimeError(f"Subgraph error: {data['errors']}")

    entries = data.get("data", {}).get("userReserves", [])
    if not entries:
        return [], []

    raw_positions = []
    for entry in entries:
        res = entry["reserve"]
        symbol = res["symbol"]
        dec = int(res["decimals"])
        lt_bp = int(res["liquidationThreshold"])
        col_tok = int(entry["currentATokenBalance"]) / (10**dec)
        debt_tok = int(entry["currentVariableDebt"]) / (10**dec)
        if debt_tok == 0:
            continue
        clean_sym = ATOKEN_SYMBOL.get(symbol, symbol)
        raw_positions.append(
            {
                "symbol": clean_sym,
                "col_tokens": col_tok,
                "debt_tokens": debt_tok,
                "lt": AAVE_V3_LT.get(clean_sym) or (lt_bp / 10_000),
            }
        )

    return raw_positions, [p["symbol"] for p in raw_positions]


async def get_aave_v3_positions(wallet: str, venue: str = "aave_v3") -> List[Dict]:
    """
    Fetch all active Aave V3 Ethereum positions for a wallet address.

    Tries direct RPC first (no API key), falls back to TheGraph if
    THEGRAPH_API_KEY is set in .env.

    Returns a list of position dicts ready to pass to run_risk_score, one per
    collateral asset. Debt is allocated proportionally by collateral USD share.
    Aave V3's own risk-weighted LT (from getUserAccountData) is used for each
    position since debt is not tied to specific collateral assets.

    Example return:
      [
        {
          "asset":                 "WETH",
          "collateral_usd":        45230.0,
          "borrowed_usd":          27100.0,
          "annual_vol":            0.65,
          "liquidation_threshold": 0.825,
          "venue":                 "aave_v3",
          "portfolio_id":          "0xWALLET...",
        },
        ...
      ]
    """
    if not isinstance(wallet, str) or not wallet.startswith("0x") or len(wallet) != 42:
        raise ValueError(
            f"Invalid Ethereum address: {wallet!r}. "
            "Expected a 42-character 0x-prefixed hex string (e.g. '0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045')."
        )

    # Try RPC first
    rpc_result = None
    try:
        rpc_result = await _get_positions_rpc(wallet, venue)
    except Exception as exc:
        logger.warning("RPC position fetch failed for %s: %s", wallet, exc)

    if rpc_result and len(rpc_result) == 5:
        col_assets, symbols, total_col_usd, total_debt_usd, weighted_lt = rpc_result
        use_rpc = True
    else:
        # Fall back to TheGraph if key is available
        try:
            raw_positions, symbols = await _get_positions_subgraph(wallet, venue)
        except Exception as exc:
            logger.warning("Subgraph fallback failed for %s: %s", wallet, exc)
            raise RuntimeError(
                "Could not fetch positions via RPC and THEGRAPH_API_KEY is not set. "
                "Get a free key at thegraph.com/studio and add it to .env."
            ) from exc
        use_rpc = False

    if use_rpc:
        if not col_assets or total_debt_usd < 10:
            raise RuntimeError(
                f"No active Aave V3 borrows found for {wallet}. "
                "Wallet may have no debt or may not be on Ethereum mainnet."
            )

        # Fetch prices and vols for collateral assets in parallel
        prices = await get_price_usd(symbols)
        vols = await asyncio.gather(*[get_realised_vol(s) for s in symbols])
        vol_map = dict(zip(symbols, vols))

        # Compute collateral USD per asset using current prices
        col_usd_by_asset = {}
        for ca in col_assets:
            sym = ca["symbol"]
            price_usd = prices.get(sym)
            if not price_usd:
                continue
            col_usd_by_asset[sym] = ca["col_tokens"] * price_usd

        total_col_priced = sum(col_usd_by_asset.values()) or total_col_usd

        positions = []
        for sym, col_usd in col_usd_by_asset.items():
            if col_usd < 10:
                continue
            # Allocate debt proportionally by collateral share
            debt_share = col_usd / total_col_priced
            debt_usd = total_debt_usd * debt_share

            positions.append(
                {
                    "asset": sym,
                    "collateral_usd": round(col_usd, 2),
                    "borrowed_usd": round(max(debt_usd, 1.0), 2),
                    "annual_vol": round(vol_map.get(sym, DEFAULT_VOL.get(sym, 0.70)), 4),
                    "liquidation_threshold": AAVE_V3_LT.get(sym) or weighted_lt,
                    "venue": venue,
                    "portfolio_id": wallet,
                }
            )

    else:
        # TheGraph path — raw_positions already has per-asset col/debt
        if not raw_positions:
            raise RuntimeError(
                f"No active Aave V3 borrows found for {wallet}. "
                "Wallet may have no debt or may not be on Ethereum mainnet."
            )

        prices = await get_price_usd(symbols)
        vols = await asyncio.gather(*[get_realised_vol(s) for s in symbols])
        vol_map = dict(zip(symbols, vols))

        positions = []
        for rp in raw_positions:
            sym = rp["symbol"]
            price_usd = prices.get(sym)
            if not price_usd:
                continue
            col_usd = rp["col_tokens"] * price_usd
            debt_usd = rp["debt_tokens"] * price_usd
            if col_usd < 10:
                continue
            positions.append(
                {
                    "asset": sym,
                    "collateral_usd": round(col_usd, 2),
                    "borrowed_usd": round(max(debt_usd, 1.0), 2),
                    "annual_vol": round(vol_map.get(sym, DEFAULT_VOL.get(sym, 0.70)), 4),
                    "liquidation_threshold": rp["lt"],
                    "venue": venue,
                    "portfolio_id": wallet,
                }
            )

    if not positions:
        raise RuntimeError(f"Positions found for {wallet} but all had zero price or negligible size.")

    return positions
