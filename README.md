# Silver Almond Risk Oracle

**HF works in crashes. It fails in complex portfolios. We cover that gap.**

A portfolio-structure risk engine for DeFi lending. Silver Almond identifies multi-asset concentration risk that Health Factor-based ranking misses — the category of liquidations where single-metric keeper bots consistently under-perform.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## The thesis, in one chart

![HF ranking misses multi-asset concentration risk — we cover the gap](docs/images/thesis_chart.png)

Both panels show the same universe (Polygon Aave V3 wallets with HF ∈ [1.0, 1.4] at snapshot). Dots are liquidated (top) vs survived (bottom), red = multi-asset, blue = single-asset. Orange band = HF-inverse top-50, green ticks = our top-50.

- **Aug 2024 (yen-carry unwind):** HF-inverse top-50 caught 0 liquidations. Our top-50 caught 23 — all multi-asset. This is our niche.
- **Nov 2022 (FTX collapse):** Both methods converge — flash crashes hit everything near HF=1.0 regardless of portfolio structure. HF is good enough here.

Our edge is conditional, not universal. We lean into it explicitly.

---

## What we actually do

We score a portfolio's liquidation risk using a volatility-adjusted distance-to-liquidation formula:

```
P(liq, T) = min(2 * Phi(-d), 1)
where d = ln(LT / LTV) / (sigma * sqrt(T))
```

Per-asset DTL values are aggregated two ways:
- **`score_max`** — max over per-asset DTLs (primary ranking signal)
- **`score_weighted`** — collateral-weighted blend (portfolio-level interpretation)

For multi-asset portfolios, `score_max` captures the concentration risk HF-based ranking misses. For single-asset portfolios, the score is mathematically equivalent to a vol-adjusted HF — no edge claimed, and we flag that explicitly via `model_applies: false`.

## Who this is for

| Target | Fit |
|---|---|
| Protocol risk teams (Aave, Morpho, Spark) | Multi-asset per-wallet monitoring that complements HF-based tooling |
| Governance / parameter tuning | Identify wallets whose composition exceeds safe concentration at current LTs |
| Analytics dashboards | Surface `concentration_risk_flag` as a first-class signal alongside HF |

Not for: retail users looking for "will I be liquidated?" one-off checks, or keeper bots in single-asset-dominant protocols.

---

## Try it

Open `http://localhost:8000` after starting the server. Paste a wallet address and get a risk breakdown — no API key needed.

---

## Validation — Phase 1.5 Polygon pilot

Decision-layer validation on two full Polygon Aave V3 windows: reconstructed state at snapshot (t₀−7d) for every candidate, scored against actual liquidations in the following 7 days.

### Precision@K (top-K by score vs by HF-inverse)

Real-world universe: **single + multi-asset wallets, HF ∈ [1.0, 1.4]**, no positive augmentation.

| Window | Universe | Pos | score_max P@50 | HF-inv P@50 |
|---|---|---|---|---|
| Aug 2024 (yen-carry) | 3,126 | 776 | **0.20** | 0.00 |
| Nov 2022 (FTX) | 771 | 167 | **0.18** | 0.12 |

HF-inv literally found zero liquidations in its top-500 picks during Aug 2024 — its top wallets were small-debt near-HF=1.0 positions that never actually got liquidated.

### PnL proxy ($0.025 × debt revenue per hit, $5 watch cost)

| K | Aug 2024 score_max | Aug 2024 HF-inv | Nov 2022 score_max | Nov 2022 HF-inv |
|---|---|---|---|---|
| 50 | **+$22,466** | −$250 | −$45 | +$148 |
| 100 | **+$30,852** | −$500 | +$46 | +$111 |
| 500 | **+$52,541** | −$2,500 | +$12,150 | +$10,561 |

Combined K=100: score_max **$30,898** vs HF-inv −$389. ~99% of the edge comes from Aug 2024 (slow-burn multi-asset stress); FTX is a tie because flash crashes collapse cross-asset structure to correlation ≈ 1.

### Timing lead (DTL > 0.30 vs HF < 1.05, daily snapshots)

| Window | Median lead | Both crossed in window |
|---|---|---|
| Aug 2024 | **+1.0 day** | 666 / 776 |
| Nov 2022 | 0 days | 140 / 167 |

Slow-burn regimes give DTL a measurable head start. Flash crashes produce simultaneous alerts.

### Where the edge applies

- ✅ Slow-burn correlation shocks, multi-asset collateral (yen-carry unwind, 2022 correction)
- ✅ Per-wallet protocol analytics (governance, risk parameter calibration)
- ❌ Flash broad crashes with correlation→1 (FTX, Luna) — HF is good enough
- ❌ Single-asset dominant protocols — our score reduces to vol-adjusted HF

---

## API

Two scoring modes:

| Mode | Auth required | Latency | Output |
|---|---|---|---|
| `fast` (default) | No | <1ms/position | Liquidation probability, health factor, LTV |
| `simulation` | Yes (API key) | ~3-5s | Above + Shapley attribution, VaR/CVaR, sensitivity, path viz |

Start the server:

```bash
uv run uvicorn api:app --host 0.0.0.0 --port 8000
```

### Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/` | No | Web UI -- paste a wallet, get a risk score |
| GET | `/v1/health` | No | Liveness check |
| GET | `/v1/metrics` | No | Request counts, cache stats, wallet analytics |
| POST | `/v1/score` | Fast: No, Sim: Yes | Score a portfolio |
| POST | `/v1/score/batch` | Fast: No, Sim: Yes | Score 1-500 portfolios in one call |
| POST | `/v1/score/wallet` | Fast: No, Sim: Yes | Score a wallet address (live on-chain data) |
| GET | `/v1/regimes` | Yes | List regimes and calibration params |
| POST | `/v1/regime` | Yes | Set active regime |
| GET | `/v1/backtest` | Yes | Latest backtest validation summary |

**Interactive API docs:** Swagger UI at `/docs`, ReDoc at `/redoc`.

### Score a wallet (no API key needed)

```bash
curl -X POST http://localhost:8000/v1/score/wallet \
  -H "Content-Type: application/json" \
  -d '{"wallet": "0xYourWallet", "venue": "aave_v3"}'
```

This uses fast mode by default. On-chain data is fetched automatically:
- Collateral and debt from Aave V3 ProtocolDataProvider (direct RPC)
- Prices from Pyth Network (CoinGecko fallback)
- 30-day realised volatility from CoinGecko
- Liquidation thresholds from Aave V3 reserve config

### Score a portfolio (full example with response)

```bash
curl -s -X POST http://localhost:8000/v1/score \
  -H "Content-Type: application/json" \
  -d '{
    "positions": [{
      "asset": "WETH",
      "collateral_usd": 50000,
      "borrowed_usd": 38000,
      "annual_vol": 0.65,
      "liquidation_threshold": 0.825,
      "venue": "aave_v3"
    }]
  }'
```

Response (multi-asset example — the concentration flag is what matters):

```json
{
  "liquidation_probability_7d": 0.2840,
  "liquidation_probability_24h": 0.0072,
  "score_max_7d": 0.4734,
  "score_max_24h": 0.0198,
  "score_weighted_7d": 0.2840,
  "score_weighted_24h": 0.0072,
  "risk_level": "critical",
  "is_multi_asset": true,
  "concentration_risk_flag": true,
  "model_applies": true,
  "portfolio_ltv": 0.65,
  "total_collateral_usd": 10000.0,
  "total_borrowed_usd": 6500.0,
  "per_position": [ ... ]
}
```

Key fields:
- **`score_max_7d`** — primary ranking signal. Use this when comparing across wallets.
- **`concentration_risk_flag`** — true when one asset (≥30% of collateral) has ≥10% 7-day DTL. This is the category HF-based ranking under-identifies.
- **`model_applies`** — false for single-asset wallets. In those cases our score equals vol-adjusted HF, so any downstream system should prefer HF-based ranking.
- **`score_weighted_7d`** — collateral-weighted blend, kept for portfolio-level interpretation.

### Deep analysis (simulation mode)

```bash
curl -X POST http://localhost:8000/v1/score \
  -H "X-API-Key: your-key" \
  -H "Content-Type: application/json" \
  -d '{
    "positions": [{
      "asset": "WETH",
      "collateral_usd": 50000,
      "borrowed_usd": 30000,
      "annual_vol": 0.65,
      "liquidation_threshold": 0.825,
      "venue": "aave_v3"
    }],
    "mode": "simulation",
    "regime": "2022_crash"
  }'
```

Simulation mode returns Shapley CVaR attribution, VaR/CVaR estimates, sensitivity analysis, and path visualisation data. Requires an API key.

### Authentication

Fast mode (default) requires no API key.

Simulation mode and admin endpoints require an `X-API-Key` header. Keys managed via `key_manager.py` (SQLite backend with hashing, tiers, revocation). Legacy fallback: `SILVER_ALMOND_API_KEYS=key1,key2` in `.env`.

### Rate limits

10 req/min on scoring endpoints; 60 req/min elsewhere. If rate limited (HTTP 429), retry after 60 seconds.

### Caching

Completed scores are cached for 60s (configurable via `SILVER_ALMOND_CACHE_TTL`). Redis for cross-worker sharing in production; per-process in-memory fallback.

---

## Trust and data sources

**Deterministic scoring.** Fast mode is a closed-form formula -- same inputs always produce the same output. No randomness, no sampling variance.

**Data sources:**
- Prices: Pyth Network (primary), CoinGecko (fallback)
- Volatility: 30-day realised vol from CoinGecko daily prices
- Positions: Aave V3 ProtocolDataProvider (direct RPC)
- Liquidation thresholds: Aave V3 reserve configuration

**When results might be wrong:**
- Price feeds can lag during high-volatility events
- Liquidation thresholds may change via Aave governance at any time
- Volatility is backward-looking -- pre-crash low-vol periods will understate risk
- RPC data reflects the state at query time, not real-time block-by-block

**Expected latency:** <1ms scoring + 1-2s data fetch for wallet endpoints.

Risk scores are informational estimates, not financial advice.

---

## Architecture

```
api.py               -- FastAPI (auth, rate limiting, two-mode scoring, frontend)
closed_form.py       -- Vol-adjusted DTL scoring (sub-ms, default path)
simulation_engine.py -- Regime-switching Heston Monte Carlo (30k paths, Shapley)
data_feed.py         -- Live price/vol/position data (Pyth, CoinGecko, Aave V3 RPC)
static/index.html    -- Wallet risk checker frontend
cache.py             -- Redis + in-memory fallback cache
key_manager.py       -- SQLite API key management (hash, revoke, tiers)
logging_config.py    -- structlog JSON logging
regime_detector.py   -- Auto-regime detection from realised vol + jump metrics
protocols/adapter.py -- Abstract ProtocolAdapter; Aave V3 + Morpho Blue adapters
backtest_v3.py       -- 5-event validation against real Dune data
nginx.conf           -- Nginx reverse proxy (security headers, rate limiting)
docker-compose.yml   -- Production stack: Nginx -> API -> Redis
```

### Scoring: fast path (default)

The `closed_form.py` module implements the DTL formula. For a portfolio, per-position probabilities are aggregated via collateral-weighted sum (default) or max. Returns liquidation probability, health factor, and LTV per position plus portfolio summary.

### Scoring: simulation path

The `simulation_engine.py` module runs a regime-switching Heston model with correlated jumps and cascade LGD. Three calibrated regimes (correction, crash, black swan). Includes exact Shapley CVaR attribution for portfolios up to 4 assets, permutation approximation for 5-8. Numba JIT-compiled with `prange` parallelism.

### Performance

| Operation | Time |
|---|---|
| Fast score (single position) | <1ms |
| Fast score (8-position portfolio) | <1ms |
| Simulation (30k paths, single asset) | ~410ms |
| Simulation + Shapley + sensitivity | ~3.5s |
| Wallet endpoint (RPC fetch + fast score) | ~1-2s |

### Adding a new lending venue

The `protocols/adapter.py` module defines an abstract `ProtocolAdapter`. To add Compound V3:

```python
class CompoundV3Adapter(ProtocolAdapter):
    name     = "Compound V3"
    venue_id = "compound_v3"

    async def fetch_positions(self, wallet: str) -> list[dict]:
        ...

    def normalize(self, raw: dict) -> NormalisedPosition:
        return NormalisedPosition({
            "asset": raw["symbol"],
            "current_price": raw["collateral_usd"],
            "borrowed_usd": raw["borrow_usd"],
            "annual_vol": raw.get("vol", 0.65),
            "liquidation_threshold": raw["lt"],
            "venue": "compound_v3",
        })

PROTOCOL_REGISTRY["compound_v3"] = CompoundV3Adapter
```

---

## Testing

226 tests, CI enforces 85% coverage minimum.

```bash
uv run pytest tests/ -v                           # Full suite
uv run pytest tests/test_closed_form.py -v         # Closed-form scoring + niche flags
uv run pytest tests/test_api.py -v                 # API endpoints
uv run pytest tests/test_engine_properties.py -v   # Property-based (Hypothesis)
uv run pytest tests/test_data_feed.py -v           # Data feed failure modes
```

| File | Tests | Focus |
|---|---|---|
| `tests/test_closed_form.py` | 36 | DTL formula, portfolio scoring, niche flags, fast-path API |
| `tests/test_api.py` | 37 | Auth, cache, error paths, batch, wallet, both modes |
| `tests/test_engine.py` | 35 | Simulation output ranges, monotonicity, Shapley |
| `tests/test_engine_properties.py` | 19 | Property-based: MC convergence, Shapley error bounds |
| `tests/test_coverage_boost.py` | 27 | Path viz, numpy chunking, cache/metrics helpers |
| `tests/test_data_feed.py` | 54 | RPC fallback, ABI handling, retry logic, regime detection |

---

## Running locally

```bash
git clone <your-fork-url>
cd silver-almond
uv sync

# Run tests
uv run pytest tests/ -v

# Start the server (frontend at /, API at /v1/*)
uv run uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# Optional: set API keys for simulation mode
cp .env.example .env
```

## Docker deployment

```bash
docker compose up --build

# API + frontend on :80 (via Nginx)
# Fast mode works immediately, no keys needed
# For simulation mode: echo "SILVER_ALMOND_API_KEYS=your-key" >> .env
```

The Dockerfile pre-warms the Numba JIT cache at build time so simulation requests don't hit cold-start latency.

---

## Model assumptions and limitations

- **Gaussian price paths** -- the closed-form DTL assumes log-normal price movement. Fat tails and jumps are not captured in fast mode. For tail risk analysis, use simulation mode.
- **Volatility from 30-day history** -- realised vol is backward-looking. In low-vol regimes preceding a crash, vol may be understated.
- **Single-asset collateral per position** -- cross-collateral interactions beyond weighted aggregation are not modelled in fast mode.
- **Liquidation threshold assumed constant** -- Aave governance can change LTs mid-crisis. The engine uses the LT at scoring time.
- **RPC data latency** -- wallet scoring fetches live on-chain data. Positions opened or closed in the same block may not be reflected.
- **Simulation-specific**: borrow-side dynamics are deterministic (fixed rate per regime, not stochastic utilisation curve). Liquidation logic is idealised (per-step not per-block, no oracle lag modelling).

---

## Roadmap

- Third validation window (Mar 2023 USDC depeg) + Arbitrum replication for regime / chain breadth
- Exposing `concentration_risk_flag` and `rank_within_multi_asset` in the hosted dashboard
- Protocol-native integrations for Aave and Morpho risk teams (our target customer)
- Morpho Blue and Compound V3 position fetching

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Security

See [SECURITY.md](SECURITY.md).

## License

MIT -- see [LICENSE](LICENSE).

---

*Silver Almond Risk Systems -- portfolio-structure risk engine for DeFi lending.*
