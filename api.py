"""
Silver Almond Risk Systems — FastAPI layer
Run with: uv run uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Authentication:
  All endpoints except /v1/health require an API key passed as:
    Header:  X-API-Key: <key>
  Keys are managed via key_manager.py (SQLite backend):
    uv run python key_manager.py create --owner acme-corp --tier standard
  Legacy fallback: set SILVER_ALMOND_API_KEYS=key1,key2,... in .env

Rate limits (per IP):
  POST /v1/score  — 10/minute  (simulation is expensive)
  All others      — 60/minute

Endpoints:
  GET  /v1/health          — liveness check (no auth required)
  GET  /v1/metrics         — runtime metrics: requests, cache hit rate, avg latency (no auth)
  GET  /v1/regimes         — list available regimes and calibration params
  POST /v1/regime          — set active regime
  POST /v1/score           — score a portfolio (async, CPU work offloaded to thread pool)
  POST /v1/score/batch     — batch score 1–500 portfolios; TTL cache deduplicates repeated inputs
  POST /v1/score/wallet    — score by wallet address (async, live on-chain data)
  GET  /v1/backtest        — latest backtest validation summary

Caching:
  Completed simulation results are cached for CACHE_TTL seconds (default: 60).
  Cache key: SHA-256 of (sorted positions JSON + regime).
  Set SILVER_ALMOND_CACHE_TTL=0 to disable.  Cache size is capped at 1000 live entries.
"""

import asyncio
import concurrent.futures
import json
import os
import pathlib
import threading
import time
from typing import List, Optional

import structlog
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import logging_config as _  # noqa: F401 — auto-configures structured logging on import
from closed_form import score_portfolio as cf_score_portfolio
from data_feed import get_aave_v3_positions
from protocols.adapter import PROTOCOL_REGISTRY
from simulation_engine import AlmondRiskEngine

logger = structlog.get_logger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

load_dotenv()

from key_manager import validate_key as _validate_api_key  # noqa: E402

DATA_DIR = pathlib.Path("data")

# ── Result cache (Redis with in-memory fallback) ─────────────────────────────
# See cache.py for full documentation. Redis is used when REDIS_URL is set;
# otherwise falls back to per-process in-memory dict.

from cache import CACHE_TTL, cache_entries_live, cache_get, cache_key, cache_set  # noqa: E402

# Aliases for backward compat with existing code paths
_cache_key = cache_key
_cache_get = cache_get
_cache_set = cache_set


# ── Prometheus metrics ────────────────────────────────────────────────────────
from prometheus_client import Counter, Histogram, generate_latest  # noqa: E402

PROM_REQUESTS = Counter("sa_requests_total", "Total scoring requests", ["endpoint", "status"])
PROM_CACHED = Counter("sa_cache_hits_total", "Cache hit count")
PROM_ERRORS = Counter("sa_errors_total", "Scoring error count")
PROM_LATENCY = Histogram(
    "sa_simulation_duration_seconds",
    "Simulation latency in seconds",
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
)

# Legacy in-memory metrics (kept for /v1/metrics JSON endpoint)
_metrics: dict = {
    "requests_total": 0,
    "requests_cached": 0,
    "errors_total": 0,
    "simulation_latency_sum": 0.0,
    "simulation_latency_count": 0,
    "fast_requests": 0,
    "simulation_requests": 0,
}
_metrics_lock = threading.Lock()

# ── Wallet analytics ─────────────────────────────────────────────────────────
# Tracks unique wallets and repeat queries for retention measurement.
_wallet_analytics: dict = {
    "wallets_seen": set(),  # unique wallet addresses
    "wallet_query_count": {},  # wallet -> query count
}
_wallet_lock = threading.Lock()

PROM_WALLETS = Counter("sa_wallets_queried_total", "Total wallet queries")
PROM_WALLETS_UNIQUE = Counter("sa_wallets_unique_total", "Unique wallets queried")


def _record_wallet(wallet: str) -> None:
    """Track a wallet query for analytics."""
    addr = wallet.lower()
    PROM_WALLETS.inc()
    with _wallet_lock:
        if addr not in _wallet_analytics["wallets_seen"]:
            _wallet_analytics["wallets_seen"].add(addr)
            PROM_WALLETS_UNIQUE.inc()
        _wallet_analytics["wallet_query_count"][addr] = _wallet_analytics["wallet_query_count"].get(addr, 0) + 1


def _record_request(cached: bool = False, error: bool = False, latency_ms: float = 0.0, mode: str = "") -> None:
    with _metrics_lock:
        _metrics["requests_total"] += 1
        if mode == "fast":
            _metrics["fast_requests"] += 1
        elif mode == "simulation":
            _metrics["simulation_requests"] += 1
        if cached:
            _metrics["requests_cached"] += 1
            PROM_CACHED.inc()
        if error:
            _metrics["errors_total"] += 1
            PROM_ERRORS.inc()
        if latency_ms:
            _metrics["simulation_latency_sum"] += latency_ms
            _metrics["simulation_latency_count"] += 1
            PROM_LATENCY.observe(latency_ms / 1000.0)


# ── Rate limiter — keyed on API key, falls back to IP for unauthenticated ────


def _rate_limit_key(request: Request) -> str:
    """Use the API key as rate-limit identity so limits are per-client, not per-IP."""
    key = request.headers.get("X-API-Key", "")
    return key if key else get_remote_address(request)


limiter = Limiter(key_func=_rate_limit_key)

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Silver Almond Risk Oracle",
    description="""
Forward-looking liquidation probability for DeFi lending positions.

**Two scoring modes**

- **Fast** (default): Closed-form vol-adjusted distance-to-liquidation.
  Sub-millisecond response. Validated on 2,238 real Aave positions —
  identical ranking to Monte Carlo, better calibration.
- **Simulation**: Full Monte Carlo (Heston + jumps + regime switching).
  Shapley CVaR attribution, sensitivity analysis, path-dependent LGD.
  ~1-5s latency. Use for deep portfolio analysis.

**Validation**

2,238 real Aave V2 + V3 positions across 4 historical crash events.
Closed-form DTL matches full simulation on AUC-ROC (0.503) and
outperforms on Brier score (0.236 vs 0.243).

**Authentication**

Pass your API key as `X-API-Key` header. Contact Silver Almond for a key.
""",
    version="2.0.0",
    contact={"name": "Silver Almond Risk Systems", "url": "https://github.com/SilverAlmondRiskSyS/silver-almond"},
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

# ── Engine (module-level singleton — loaded once at startup) ──────────────────

_engine = AlmondRiskEngine(num_paths=30_000, chunk_size=200)

# ── Process pool for CPU-bound simulation ─────────────────────────────────────
# Numba's prange parallelism spawns threads internally.  Running multiple
# simulations concurrently in a thread pool causes thread oversubscription
# (N workers × prange threads >> CPU cores).  A ProcessPoolExecutor gives each
# simulation its own OS process with its own Numba thread pool, eliminating
# contention.  On Linux the pool is forked from the parent, so each worker
# inherits the already-JIT-compiled _engine at zero extra warmup cost.
#
# Tests that patch api._engine.run_risk_score set api._EXECUTOR = None to
# bypass the process pool and run in-process (thread pool), where patches apply.

_NUM_WORKERS = max(1, (os.cpu_count() or 4) // 2)
_NUM_WORKERS = int(os.getenv("SILVER_ALMOND_WORKERS", str(_NUM_WORKERS)))


def _score_in_process(positions: list, regime: Optional[str]) -> dict:
    """
    Top-level worker function for ProcessPoolExecutor.

    Must be a module-level (picklable) function.  Uses the module-level
    ``_engine`` singleton — on Linux the forked worker inherits the parent's
    already-initialised engine, so there is no JIT cold-start overhead.
    """
    return _engine.run_risk_score(positions, regime=regime)


# Created AFTER _engine so forked workers inherit the initialised singleton.
# Set to None to fall back to the default ThreadPoolExecutor (used in tests).
_EXECUTOR: Optional[concurrent.futures.ProcessPoolExecutor]
try:
    _EXECUTOR = concurrent.futures.ProcessPoolExecutor(max_workers=_NUM_WORKERS) if _NUM_WORKERS > 0 else None
except Exception as _exc:
    import warnings

    warnings.warn(
        f"ProcessPoolExecutor creation failed ({_exc}); falling back to default ThreadPoolExecutor. "
        "Numba thread oversubscription may occur under concurrent load.",
        stacklevel=1,
    )
    _EXECUTOR = None

# ── Auth ──────────────────────────────────────────────────────────────────────

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str = Security(_api_key_header)) -> str:
    if not api_key or not _validate_api_key(api_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Pass X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return api_key


def optional_api_key(api_key: str = Security(_api_key_header)) -> Optional[str]:
    """Return the API key if valid, or None if missing/invalid.

    Used on endpoints where auth is optional for fast-path scoring
    but required for simulation mode.
    """
    if api_key and _validate_api_key(api_key):
        return api_key
    return None


# ── Request / response models ─────────────────────────────────────────────────


class Position(BaseModel):
    asset: str = Field(..., description="Ticker or identifier, e.g. 'ETH'")
    collateral_usd: float = Field(..., gt=0, description="Total collateral value in USD")
    borrowed_usd: float = Field(..., gt=0, description="Outstanding borrow in USD")
    annual_vol: float = Field(
        0.65, gt=0, le=5.0, description="Annualised volatility of the collateral asset (e.g. 0.65 = 65%)"
    )
    liquidation_threshold: Optional[float] = Field(
        None,
        gt=0,
        le=1.0,
        description=(
            "Aave/Morpho liquidation threshold for this collateral asset — the LT at which "
            "the protocol will liquidate the position (health factor = collateral × LT / debt). "
            "Example values: ETH=0.825, wstETH=0.825, WBTC=0.780, CRV=0.620, UNI=0.770. "
            "Defaults to the venue-level threshold if omitted."
        ),
    )
    weight: float = Field(1.0, gt=0, description="Portfolio weight used in aggregation")
    venue: str = Field("aave_v3", description="Lending venue: aave_v2, aave_v3, morpho, compound")
    portfolio_id: Optional[str] = Field(None, description="Optional ID echoed in the response")

    @field_validator("venue")
    @classmethod
    def validate_venue(cls, v: str) -> str:
        allowed = {"aave_v2", "aave_v3", "morpho", "compound"}
        if v not in allowed:
            raise ValueError(f"venue must be one of {sorted(allowed)}")
        return v


class ScoreRequest(BaseModel):
    positions: List[Position] = Field(
        ...,
        min_length=1,
        max_length=8,
        description="1–8 positions. For >4 positions Shapley uses fast approximation.",
    )
    regime: Optional[str] = Field(
        None,
        description=(
            "Regime for this request only — does not change the server's active regime. "
            "Options: 2025_correction, 2022_crash, black_swan. "
            "Defaults to the server's current regime if omitted. "
            "Only used when mode='simulation'."
        ),
    )
    mode: str = Field(
        "fast",
        description=(
            "Scoring mode. 'fast' (default): closed-form vol-adjusted DTL — sub-millisecond, "
            "validated on 2,238 real Aave positions. 'simulation': full Monte Carlo with "
            "Shapley attribution, sensitivity analysis, and path-dependent LGD."
        ),
    )

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        if v not in {"fast", "simulation"}:
            raise ValueError("mode must be 'fast' or 'simulation'")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "positions": [
                    {
                        "asset": "ETH",
                        "collateral_usd": 50000,
                        "borrowed_usd": 30000,
                        "annual_vol": 0.65,
                        "liquidation_threshold": 0.825,
                        "venue": "aave_v3",
                        "portfolio_id": "borrower-0x1a2b",
                    },
                    {
                        "asset": "wstETH",
                        "collateral_usd": 25000,
                        "borrowed_usd": 12000,
                        "annual_vol": 0.68,
                        "liquidation_threshold": 0.825,
                        "venue": "aave_v3",
                        "portfolio_id": "borrower-0x1a2b",
                    },
                ],
                "regime": "2022_crash",
            }
        }
    }


class RegimeRequest(BaseModel):
    regime: str = Field(
        ...,
        description="Regime to activate. One of: 2025_correction, 2022_crash, black_swan.",
        examples=["2022_crash"],
    )


class BatchScoreRequest(BaseModel):
    requests: List[ScoreRequest] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="1–500 independent score requests. Each is processed with TTL caching, "
        "so repeated identical portfolios within CACHE_TTL seconds cost only one simulation.",
    )


class BatchScoreResponse(BaseModel):
    results: List[dict]
    total: int
    cached: int


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get(
    "/v1/health",
    tags=["System"],
    summary="Liveness check",
    description="Returns engine status. Does not require authentication.",
)
def health():
    return {
        "status": "ok",
        "engine": "AlmondRiskEngine",
        "current_regime": _engine.current_regime,
        "num_paths": _engine.num_paths,
        "version": "1.0.0",
    }


@app.get(
    "/v1/regimes",
    tags=["System"],
    summary="List available regimes",
    description="Returns all regimes and their Heston calibration parameters.",
)
def list_regimes(api_key: str = Security(require_api_key)):
    return {
        "current": _engine.current_regime,
        "available": _engine.calibration,
        "descriptions": {
            "2025_correction": "Normal correction — moderate vol, lower jump intensity",
            "2022_crash": "Major crash — elevated vol, higher cascade amplification",
            "black_swan": "Tail event — extreme vol, maximum jump intensity",
        },
    }


@app.post(
    "/v1/regime",
    tags=["System"],
    summary="Set active regime",
    description=(
        "Persistently sets the server's default regime — used by `/v1/score` calls "
        "that do not include a per-request `regime` override. "
        "Note: per-request `regime` overrides are always preferred and do not call this endpoint."
    ),
)
def set_regime(body: RegimeRequest, api_key: str = Security(require_api_key)):
    if body.regime not in _engine.calibration:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown regime '{body.regime}'. Available: {sorted(_engine.calibration.keys())}",
        )
    _engine.set_regime(body.regime)
    return {
        "regime": _engine.current_regime,
        "calibration": _engine.current_cal,
    }


@app.post(
    "/v1/score",
    tags=["Risk"],
    summary="Score a portfolio",
    description="""
Score a portfolio of 1–8 DeFi lending positions.

**Modes**
- `mode=fast` (default): Closed-form vol-adjusted distance-to-liquidation.
  Sub-millisecond response. Returns liquidation probabilities, health factors,
  and per-position risk breakdown.
- `mode=simulation`: Full Monte Carlo (Heston + jumps + regime switching).
  Returns Shapley CVaR attribution, sensitivity analysis, VaR/CVaR/ES,
  and path-dependent LGD estimates. ~1-5s latency.

**Rate limit:** 10 requests/minute per IP (fast mode); 10/minute (simulation).
""",
)
@limiter.limit("10/minute")
async def score(request: Request, body: ScoreRequest, api_key: Optional[str] = Security(optional_api_key)):
    # The API uses "collateral_usd"; internal models use "current_price"
    portfolio = []
    for p in body.positions:
        d = p.model_dump()
        d["current_price"] = d.pop("collateral_usd")
        portfolio.append(d)

    # ── Fast path: closed-form scoring (no auth required) ───────────────
    if body.mode == "fast":
        t0 = time.monotonic()
        cache_payload = {"positions": portfolio, "mode": "fast"}
        ck = _cache_key(cache_payload)
        cached = _cache_get(ck)
        if cached:
            _record_request(cached=True, mode="fast")
            PROM_REQUESTS.labels(endpoint="/v1/score", status="cached").inc()
            return cached

        result = cf_score_portfolio(portfolio)
        _record_request(latency_ms=(time.monotonic() - t0) * 1000, mode="fast")
        PROM_REQUESTS.labels(endpoint="/v1/score", status="ok").inc()
        _cache_set(ck, result)
        return result

    # ── Simulation path (auth required) ─────────────────────────────────
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="API key required for mode='simulation'. Pass X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if body.regime and body.regime != "auto" and body.regime not in _engine.calibration:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown regime '{body.regime}'. Available: {sorted(_engine.calibration.keys()) + ['auto']}",
        )

    effective_regime: str = body.regime if body.regime and body.regime in _engine.calibration else "auto"

    cache_payload = {"positions": portfolio, "regime": effective_regime, "mode": "simulation"}
    ck = _cache_key(cache_payload)
    cached = _cache_get(ck)
    if cached:
        _record_request(cached=True)
        return cached

    t0 = time.monotonic()
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(_EXECUTOR, _score_in_process, portfolio, effective_regime)
    except Exception as e:
        _record_request(error=True)
        raise HTTPException(status_code=500, detail=str(e))

    _record_request(latency_ms=(time.monotonic() - t0) * 1000)
    _cache_set(ck, result)
    return result


@app.post(
    "/v1/score/batch",
    tags=["Risk"],
    summary="Batch score multiple portfolios",
    description="""
Score up to 500 portfolios in a single request.

Each entry in `requests` is an independent `ScoreRequest` (same schema as `/v1/score`).
Results are returned in the same order.  Identical portfolios within the TTL window
are served from cache — only distinct portfolios consume simulation budget.

**Rate limit:** 10 requests/minute per IP (same as `/v1/score`).
""",
    response_model=BatchScoreResponse,
)
@limiter.limit("10/minute")
async def score_batch(
    request: Request,
    body: BatchScoreRequest,
    api_key: Optional[str] = Security(optional_api_key),
):
    results = []
    cached_count = 0

    for req in body.requests:
        portfolio = []
        for p in req.positions:
            d = p.model_dump()
            d["current_price"] = d.pop("collateral_usd")
            portfolio.append(d)

        # ── Fast path ───────────────────────────────────────────────────
        if req.mode == "fast":
            cache_payload = {"positions": portfolio, "mode": "fast"}
            ck = _cache_key(cache_payload)
            cached_result = _cache_get(ck)
            if cached_result:
                results.append(cached_result)
                cached_count += 1
                _record_request(cached=True)
                continue

            t0 = time.monotonic()
            result = cf_score_portfolio(portfolio)
            _record_request(latency_ms=(time.monotonic() - t0) * 1000)
            _cache_set(ck, result)
            results.append(result)
            continue

        # ── Simulation path (auth required) ────────────────────────────
        if not api_key:
            raise HTTPException(
                status_code=401,
                detail="API key required for mode='simulation'. Pass X-API-Key header.",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        if req.regime and req.regime != "auto" and req.regime not in _engine.calibration:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown regime '{req.regime}'. Available: {sorted(_engine.calibration.keys()) + ['auto']}",
            )

        _reg: str = req.regime if req.regime and req.regime in _engine.calibration else "auto"
        cache_payload = {"positions": portfolio, "regime": _reg, "mode": "simulation"}
        ck = _cache_key(cache_payload)
        cached_result = _cache_get(ck)
        if cached_result:
            results.append(cached_result)
            cached_count += 1
            _record_request(cached=True)
            continue

        t0 = time.monotonic()
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(_EXECUTOR, _score_in_process, portfolio, _reg)
        except Exception as e:
            _record_request(error=True)
            raise HTTPException(status_code=500, detail=str(e))

        _record_request(latency_ms=(time.monotonic() - t0) * 1000)
        _cache_set(ck, result)
        results.append(result)

    return BatchScoreResponse(results=results, total=len(results), cached=cached_count)


@app.get(
    "/v1/backtest",
    tags=["Validation"],
    summary="Latest backtest results",
    description=(
        "Returns the most recent backtest validation summary across all 5 historical "
        "crash events. Data sourced from real Aave V2 + V3 on-chain positions via Dune Analytics."
    ),
)
def backtest_summary(api_key: str = Security(require_api_key)):
    summary_path = DATA_DIR / "backtest_v3_summary.csv"
    results_path = DATA_DIR / "backtest_v3_results.json"

    if not summary_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Backtest results not found. Run backtest_v3.py to generate them.",
        )

    import csv

    rows = []
    with open(summary_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    meta = {}
    if results_path.exists():
        with open(results_path) as f:
            data = json.load(f)
            meta = data.get("_meta", {})

    return {
        "summary": rows,
        "total_positions": meta.get("total_positions"),
        "oos_spearman_signal_events": meta.get("oos_avg_spearman_signal_only"),
        "oos_spearman_all": meta.get("oos_avg_spearman_raw"),
        "data_source": "Dune Analytics — Aave V2 + V3 Ethereum on-chain events",
        "events": meta.get("real_data_events", []),
    }


@app.get(
    "/v1/metrics",
    tags=["System"],
    summary="Runtime metrics",
    description=(
        "Returns request counts, cache hit rate, and average simulation latency. "
        "Suitable for Prometheus scraping or dashboard monitoring. No auth required."
    ),
)
def metrics():
    with _metrics_lock:
        m = dict(_metrics)
    with _wallet_lock:
        unique_wallets = len(_wallet_analytics["wallets_seen"])
        total_wallet_queries = sum(_wallet_analytics["wallet_query_count"].values())
        repeat_wallets = sum(1 for c in _wallet_analytics["wallet_query_count"].values() if c > 1)
    total = max(m["requests_total"], 1)
    cached = m["requests_cached"]
    lcount = max(m["simulation_latency_count"], 1)
    return {
        "requests_total": m["requests_total"],
        "requests_cached": cached,
        "cache_hit_rate": round(cached / total, 4),
        "errors_total": m["errors_total"],
        "fast_requests": m["fast_requests"],
        "simulation_requests": m["simulation_requests"],
        "avg_simulation_ms": round(m["simulation_latency_sum"] / lcount, 1),
        "cache_ttl_seconds": CACHE_TTL,
        "cache_entries_live": cache_entries_live(),
        "engine_regime": _engine.current_regime,
        "engine_paths": _engine.num_paths,
        "wallets_queried_unique": unique_wallets,
        "wallets_queried_total": total_wallet_queries,
        "wallets_repeat": repeat_wallets,
    }


@app.get(
    "/metrics",
    tags=["System"],
    summary="Prometheus metrics",
    description="Prometheus-compatible metrics endpoint. Scrape this with your Prometheus instance.",
    include_in_schema=False,
)
def prometheus_metrics():
    from starlette.responses import Response

    return Response(content=generate_latest(), media_type="text/plain; version=0.0.4; charset=utf-8")


# ── Wallet score endpoint ─────────────────────────────────────────────────────


class WalletScoreRequest(BaseModel):
    wallet: str = Field(..., description="Ethereum wallet address (0x...)")
    venue: str = Field("aave_v3", description="Lending venue to query: aave_v3, morpho_blue")
    regime: Optional[str] = Field(None, description="Regime override (simulation mode only)")
    mode: str = Field(
        "fast",
        description="'fast' (default): closed-form DTL. 'simulation': full Monte Carlo.",
    )

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        if v not in {"fast", "simulation"}:
            raise ValueError("mode must be 'fast' or 'simulation'")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "wallet": "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
                "venue": "aave_v3",
                "mode": "fast",
            }
        }
    }


@app.post(
    "/v1/score/wallet",
    tags=["Risk"],
    summary="Score a wallet address",
    description="""
Fetch all active Aave V3 positions for a wallet address and run a full risk score.

Inputs are populated automatically:
- **Collateral and debt** — from the Aave V3 TheGraph subgraph (live on-chain state)
- **Current prices** — from Pyth Network, with CoinGecko fallback
- **Realised volatility** — computed from 30-day daily price history (CoinGecko)
- **Liquidation thresholds** — from Aave V3 reserve configuration

The response is identical to `/v1/score` plus a `positions_fetched` field showing
the inputs that were used.

**Rate limit:** 10 requests/minute per IP.
""",
)
@limiter.limit("10/minute")
async def score_wallet(
    request: Request,
    body: WalletScoreRequest,
    api_key: Optional[str] = Security(optional_api_key),
):
    if not body.wallet.startswith("0x") or len(body.wallet) != 42:
        raise HTTPException(status_code=422, detail="wallet must be a valid 42-character Ethereum address")

    _record_wallet(body.wallet)

    supported_venues = list(PROTOCOL_REGISTRY.keys())
    if body.venue not in PROTOCOL_REGISTRY:
        raise HTTPException(
            status_code=422,
            detail=f"venue '{body.venue}' not supported. Available: {supported_venues}",
        )

    try:
        if body.venue == "aave_v3":
            # Direct path for Aave V3 — uses the optimised data_feed implementation
            positions = await get_aave_v3_positions(body.wallet, venue=body.venue)
        else:
            # Generic adapter path for other protocols (Morpho Blue, etc.)
            adapter = PROTOCOL_REGISTRY[body.venue]()
            raw_positions = await adapter.get_positions(body.wallet)
            # Adapter returns NormalisedPosition dicts — convert to engine format
            positions = [dict(p) for p in raw_positions]
    except RuntimeError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Data feed error: {e}")

    # Map collateral_usd -> current_price for scoring
    engine_portfolio = []
    for p in positions:
        d = dict(p)
        d["current_price"] = d.pop("collateral_usd")
        engine_portfolio.append(d)

    # ── Fast path ───────────────────────────────────────────────────────
    if body.mode == "fast":
        result = cf_score_portfolio(engine_portfolio)
        result["positions_fetched"] = positions
        return result

    # ── Simulation path (auth required) ───────────────────────────────
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="API key required for mode='simulation'. Pass X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if body.regime and body.regime != "auto" and body.regime not in _engine.calibration:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown regime '{body.regime}'. Available: {sorted(_engine.calibration.keys()) + ['auto']}",
        )

    effective_regime: str = body.regime if body.regime and body.regime in _engine.calibration else "auto"

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(_EXECUTOR, _score_in_process, engine_portfolio, effective_regime)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    result["positions_fetched"] = positions
    result["model_notes"] = (
        "Debt allocated proportionally by collateral USD share — "
        "Aave V3 debt is fungible (not tied to specific collateral). "
        "Per-asset LTV may diverge if collateral prices move significantly post-fetch."
    )
    return result


# ── Static frontend ──────────────────────────────────────────────────────────
# Serve the wallet risk checker UI at /. Must be mounted AFTER all API routes
# so that /v1/* paths are matched first.

from starlette.responses import FileResponse  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402

_STATIC_DIR = pathlib.Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def frontend_index():
    return FileResponse(_STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
