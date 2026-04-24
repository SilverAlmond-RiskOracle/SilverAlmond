# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 2.x     | Yes       |
| 1.x     | No        |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

To report a vulnerability, email **security@silver-almond.io** with:

1. A description of the vulnerability and its potential impact
2. Steps to reproduce or proof-of-concept code
3. Any suggested mitigations

You will receive an acknowledgement within 48 hours and a detailed response within 7 days indicating the next steps. We ask that you give us a reasonable time to address the issue before any public disclosure.

## Scope

This policy covers:

- The Silver Almond REST API (`api.py`) -- authentication, rate limiting, input validation
- The closed-form scoring module (`closed_form.py`) -- numerical correctness
- The simulation engine (`simulation_engine.py`) -- numerical correctness, RNG safety
- The data feed (`data_feed.py`) -- RPC call safety, ABI decoding
- The frontend (`static/index.html`) -- input handling, XSS prevention

Out of scope: the Streamlit dashboard (`dashboard.py`) running in a local environment, historical backtest scripts.

## Auth model

The API has two access tiers:

- **Fast mode (default)**: No API key required. Returns liquidation probability, health factor, and LTV. Rate limited to 10 req/min per IP.
- **Simulation mode**: Requires `X-API-Key` header. Returns extended analytics (Shapley attribution, VaR/CVaR, sensitivity). Same rate limits apply.

Admin endpoints (`/v1/regime`, `/v1/regimes`, `/v1/backtest`) always require authentication.

## Security Practices

- **API keys**: Never commit keys to the repository. Use `.env` (git-ignored) for local development. In production, inject via environment variables or a secrets manager.
- **RPC calls**: All `eth_call` results go through `eth_abi.decode` in a `try/except` block. Malformed responses raise `RuntimeError` before any data is used.
- **Input validation**: All API request bodies are validated by Pydantic models with explicit `gt`, `le`, and enum constraints before reaching the scoring engine.
- **Dependency pinning**: Production dependencies are pinned in `uv.lock`. Run `uv lock --upgrade` to update and review diffs before merging.
- **Nginx hardening**: Security headers (X-Content-Type-Options, X-Frame-Options, X-XSS-Protection), rate limiting at the proxy layer, `/metrics` restricted to internal networks.

## Data Integrity

Risk scores depend on external data sources that may be stale, unavailable, or incorrect:

- **Price feeds** may lag during high-volatility events or fail entirely. Pyth is primary; CoinGecko is fallback.
- **Liquidation thresholds** may change via Aave governance at any time, including mid-crisis. Scores use the threshold at query time.
- **On-chain position data** reflects the state at the block the RPC returns. Positions opened or closed in the same block may not be captured.

**Risk scores are informational estimates, not financial advice.** They should not be the sole input to liquidation, trading, or risk management decisions.
