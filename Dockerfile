FROM python:3.12-slim

# Build args
ARG UV_VERSION=0.5.0

# System deps for Numba + numpy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ make curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:/root/.local/bin:${PATH}"

WORKDIR /app

# Copy dependency spec first for layer caching
COPY pyproject.toml uv.lock* ./
RUN uv sync --no-dev

# Copy application code
COPY simulation_engine.py api.py closed_form.py data_feed.py backtest_v3.py ./
COPY logging_config.py cache.py key_manager.py regime_detector.py dashboard.py ./
COPY protocols/ ./protocols/
COPY data/ ./data/
COPY static/ ./static/

# Pre-warm Numba JIT cache at build time — avoids cold-start latency on first request
RUN uv run python -c "
from simulation_engine import AlmondRiskEngine
e = AlmondRiskEngine(num_paths=100, chunk_size=50)
e.run_risk_score([{
    'asset': 'WETH', 'current_price': 100000, 'borrowed_usd': 60000,
    'annual_vol': 0.65, 'liquidation_threshold': 0.825,
    'venue': 'aave_v3', 'portfolio_id': 'warmup',
}])
print('Numba JIT cache warmed')
"

EXPOSE 8000

ENV PYTHONUNBUFFERED=1

CMD ["uv", "run", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
