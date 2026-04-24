# Contributing to Silver Almond Risk Systems

Thanks for your interest. This is an early-stage project -- contributions, bug reports, and feature requests are all welcome.

## Getting started

```bash
git clone https://github.com/SilverAlmondRiskSyS/silver-almond.git
cd silver-almond
uv sync
cp .env.example .env   # optional: fill in API keys for simulation mode

# Run the server (frontend at /, API at /v1/*)
uv run uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# Run tests
uv run pytest tests/ -v
```

## Philosophy

We prioritise simplicity and alignment with protocol mechanics over model complexity. The closed-form scoring formula is the core product. Contributions that make the tool faster, more accessible, or more accurate on real positions are valued over contributions that add theoretical sophistication.

## Areas where help is welcome

- **Protocol coverage** -- Morpho Blue position fetching (adapter exists but incomplete), Compound V3, Euler, Silo
- **Multi-chain** -- Arbitrum, Base, Optimism Aave V3 deployments
- **Alerting** -- webhook/Telegram notifications when wallet risk exceeds a threshold
- **Frontend** -- improvements to the wallet risk checker UI (`static/index.html`)
- **Tests** -- edge cases in closed-form scoring, data feed failure modes

## Submitting changes

1. Open an issue first for anything non-trivial so we can align on approach
2. Fork the repo, make your changes on a feature branch
3. Run `ruff check .` before committing -- CI enforces this
4. Run `uv run pytest tests/ -v` to confirm all 221 tests pass
5. Keep commits focused -- one logical change per commit

## Reporting bugs

Open a GitHub issue with:
- What you expected
- What happened instead
- Python version and OS

## Code style

- Ruff-compatible formatting (120 char line limit)
- Type annotations on new public functions
- No external API keys in code -- use `.env` and `python-dotenv`

## Questions

Open an issue or reach out via the contact in the README.
