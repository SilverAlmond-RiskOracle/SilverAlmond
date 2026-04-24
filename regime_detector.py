"""
regime_detector.py — Automated regime detection from market microstructure.

STATUS: Stub / work-in-progress.

This module will eventually provide a real-time signal that switches the
AlmondRiskEngine regime based on observed market volatility and jump activity,
removing the need for manual regime selection.

Planned approach
----------------
1. **Realised volatility clustering** — compute 5-day rolling realised vol from
   CoinGecko daily OHLCV.  Thresholds:
     vol < 0.45  → 2025_correction
     vol < 0.75  → 2022_crash
     vol ≥ 0.75  → black_swan

2. **Jump detection** — count days where |log-return| > 3σ in the past 10 days.
   Two or more jump days elevates the regime by one step (correction→crash,
   crash→black_swan).

3. **HMM smoothing** (future) — fit a 3-state Hidden Markov Model on the
   vol + jump features to reduce spurious regime switches.

Usage (once implemented)
------------------------
    from regime_detector import detect_regime
    regime = await detect_regime(assets=["ETH", "WBTC"])
    engine.set_regime(regime)

"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regime thresholds (calibrated to Aave crash events)
# ---------------------------------------------------------------------------

_VOL_THRESHOLD_CRASH = 0.45  # annualised — above this → 2022_crash
_VOL_THRESHOLD_BLACK_SWAN = 0.75  # annualised — above this → black_swan
_JUMP_DAYS_THRESHOLD = 2  # n days with |return| > 3σ in trailing 10d


def _classify_vol(realised_vol_ann: float, jump_days: int) -> str:
    """Map (vol, jump_days) → regime label."""
    if realised_vol_ann >= _VOL_THRESHOLD_BLACK_SWAN or jump_days >= _JUMP_DAYS_THRESHOLD * 2:
        return "black_swan"
    if realised_vol_ann >= _VOL_THRESHOLD_CRASH or jump_days >= _JUMP_DAYS_THRESHOLD:
        return "2022_crash"
    return "2025_correction"


# ---------------------------------------------------------------------------
# Public interface (stub — not yet wired to live data)
# ---------------------------------------------------------------------------


def detect_regime_from_positions(positions: list) -> str:
    """
    Detect regime from the realized vols of the positions being scored.

    Uses the maximum annualised vol across all positions as a proxy for current
    market stress.  This is a synchronous, zero-latency alternative to the
    async detect_regime() — appropriate for the API scoring path where position
    vols are already known.

    Parameters
    ----------
    positions:
        List of position dicts, each with an 'annual_vol' key.

    Returns
    -------
    str: one of "2025_correction", "2022_crash", "black_swan"
    """
    if not positions:
        return "2025_correction"
    max_vol = max((p.get("annual_vol", 0.65) for p in positions), default=0.65)
    return classify_vol(max_vol)


async def detect_regime(
    assets: Optional[List[str]] = None,
    lookback_days: int = 10,
) -> str:
    """
    Detect the current market regime from realised volatility and jump activity.

    Fetches recent daily prices from CoinGecko for each asset, computes
    annualised realised vol and counts jump days (|log-return| > 3σ), then
    maps to a regime label via classify_vol().

    Parameters
    ----------
    assets:
        Asset tickers to include.  Defaults to ["ETH", "WBTC"].
    lookback_days:
        Trailing calendar days of daily returns used for vol and jump detection.

    Returns
    -------
    str
        One of: "2025_correction", "2022_crash", "black_swan".
    """
    import asyncio as _aio

    from data_feed import get_price_returns
    from data_feed import get_realised_vol as _get_vol

    if assets is None:
        assets = ["ETH", "WBTC"]

    # Fetch vols and returns concurrently — tolerate individual failures
    vol_coros = [_get_vol(a, days=lookback_days) for a in assets]
    ret_coros = [get_price_returns(a, days=lookback_days) for a in assets]
    all_results = await _aio.gather(*vol_coros, *ret_coros, return_exceptions=True)

    vols = all_results[: len(assets)]
    returns = all_results[len(assets) :]

    # Max vol across assets (skip exceptions / non-float results)
    valid_vols = [v for v in vols if isinstance(v, float)]
    max_vol = max(valid_vols) if valid_vols else 0.65

    # Jump detection: count days where |log-return| > 3σ across all assets
    jump_days = 0
    for ret_arr in returns:
        if not isinstance(ret_arr, np.ndarray) or len(ret_arr) < 3:
            continue
        sigma = float(np.std(ret_arr, ddof=1))
        if sigma == 0:
            continue
        jump_days += int(np.sum(np.abs(ret_arr) > 3 * sigma))

    regime = classify_vol(max_vol, jump_days)
    logger.info("detect_regime: max_vol=%.3f jump_days=%d → %s", max_vol, jump_days, regime)
    return regime


# ---------------------------------------------------------------------------
# Utilities (pure functions — usable now)
# ---------------------------------------------------------------------------


def classify_vol(realised_vol_ann: float, jump_days: int = 0) -> str:
    """
    Map a (vol, jump_days) pair to a regime label.

    This pure function is usable without any I/O — useful for backtesting
    regime detection accuracy against historical crash events.

    Parameters
    ----------
    realised_vol_ann : float
        Annualised realised volatility (e.g. 0.65 = 65%).
    jump_days : int
        Number of days in the trailing window where |log-return| exceeded 3σ.

    Returns
    -------
    str
        Regime label: "2025_correction", "2022_crash", or "black_swan".

    Examples
    --------
    >>> classify_vol(0.30)
    '2025_correction'
    >>> classify_vol(0.55)
    '2022_crash'
    >>> classify_vol(0.80)
    'black_swan'
    >>> classify_vol(0.40, jump_days=2)
    '2022_crash'
    """
    return _classify_vol(realised_vol_ann, jump_days)
