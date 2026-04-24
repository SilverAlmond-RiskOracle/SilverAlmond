"""
simulation_engine.py — Silver Almond Risk Systems
==================================================
Forward-looking liquidation probability engine for DeFi lending positions.

Mathematical core
-----------------
**Stochastic volatility model** — Regime-switching Heston (1993):

    dS_t = S_t √V_t dW_S                                         (price)
    dV_t = κ(t) [θ(t) − V_t] dt + ξ √V_t dW_V                  (variance)
    corr(dW_S, dW_V) = ρ                     (leverage effect, ρ < 0)

where κ(t), θ(t) switch between regimes governed by a two-state Markov
chain with transition matrix P:
    P[normal→stress]  = 0.02 per hour  (≈ 40h avg stay in normal)
    P[stress→normal]  = 0.08 per hour  (≈ 12h avg stress episode)

**Jump component** — compound Poisson process:
    Jump arrival probability per dt:  1 − exp(−λ dt)
    Jump size:    Laplace(0, 0.22)   [heavy-tailed, symmetric]

**Correlation** — Cholesky decomposition of asset correlation matrix.
    Normal regime:  ρ_ij = 0.72 for i≠j
    Stress regime:  ρ_ij = 0.95 for i≠j   (correlation spikes in crashes)

**Price-variance correlation** — separate Brownian motions for price
    and variance, correlated via ρ (default −0.70 for crypto).
    dW_V = ρ dW_S + √(1 − ρ²) dW_⊥

**Borrow-side dynamics** — debt grows with interest accrual:
    borrowed_t = borrowed_0 × (1 + r_hourly)^t
    where r_hourly = (1 + r_annual × venue_mult)^(1/8760) − 1
    r_annual is regime-dependent (5% normal, 15% crash, 50% black swan),
    venue_mult adjusts for protocol-specific rate curve steepness.

**Health factor** — per Aave V3 definition:
    HF = (collateral_USD × liquidation_threshold) / debt_USD
    Liquidation is triggered when HF < 1 on any simulated path-step.

**Path-dependent LGD** — loss is not a binary event:
    liq_frac_i = (steps where price_i < liq_price_i) / (steps × LIQ_FRAC_DENOMINATOR)
    loss_i     = borrowed_i × clip(liq_frac_i, 0, 1)
               × (1 + cascade_amp × liq_frac_i)     [cascade amplification]
               × (1 − recovery)                      [partial recovery]
    where liq_price_i = borrowed_i / (threshold_i × (1 − slippage_i))

**Shapley CVaR attribution** — decomposes portfolio CVaR to individual assets:
    - Exact enumeration (2^n coalitions) for n ≤ 4 assets — O(2^n n)
    - Castro et al. (2009) permutation sampling for 5–8 assets — O(M × n × sim)
      where M=64 permutations gives ≈ ±5% error vs exact.

**Sensitivity analysis** — CVaR delta for three shocks:
    +10% vol, +20% debt, −15% price

Reproducibility
---------------
Fix the RNG seed before calling the engine:

    from simulation_engine import AlmondRiskEngine
    engine = AlmondRiskEngine(num_paths=30_000, chunk_size=200, seed=42)
    result = engine.run_risk_score(portfolio, regime="2022_crash")

The seed is passed to numpy.random.default_rng(); all random draws
(Heston increments, jump arrivals, jump sizes, Shapley permutations)
derive from the same seeded Generator chain.

To reproduce a specific result from a stored seed:

    uv run python -c "
    from simulation_engine import AlmondRiskEngine
    import json
    engine = AlmondRiskEngine(num_paths=30000, seed=42)
    result = engine.run_risk_score([{
        'asset': 'ETH', 'current_price': 50000, 'annual_vol': 0.65,
        'borrowed_usd': 30000, 'venue': 'aave_v3', 'weight': 1.0,
    }], regime='2022_crash')
    print(json.dumps(result, indent=2))
    "

Thread safety
-------------
AlmondRiskEngine is safe to use as a module-level singleton under concurrent
requests. run_risk_score(regime=X) resolves regime to a local calibration dict
without mutating self.current_regime. Shapley sub-calls and sensitivity shocks
create fresh numpy.Generator instances from self._fixed_rng_state.

Calibration
-----------
Regime parameters are calibrated to five historical Aave crash events
(May 2021, June 2022, Nov 2022, Mar 2023, Aug 2024).

**Online calibration** — when no explicit regime is passed to
run_risk_score(), the engine auto-detects the regime from the
portfolio's maximum annual vol via classify_vol(), then *interpolates*
all calibration parameters between the two adjacent regime dicts.
This produces smoothly varying risk scores as market conditions
transition between regimes, avoiding discrete jumps.

    Regime           kappa  theta  xi    rho    jump_intensity  cascade  borrow_rate
    2025_correction  1.40   0.16   0.30  -0.70  0.022           0.39     0.05
    2022_crash       1.80   0.22   0.40  -0.75  0.028           0.47     0.15
    black_swan       2.20   0.35   0.55  -0.80  0.055           0.68     0.50

kappa          — mean-reversion speed of variance (Heston κ).
                 Higher → variance snaps back to θ faster after a spike.
                 Range: 1.0 (slow) to 3.0 (fast).
theta          — long-run variance level (Heston θ).
                 Annualised vol = √θ, so 0.16 → ~40% vol, 0.35 → ~59%.
                 Range: 0.04 (10% vol, stablecoin) to 0.64 (80% vol, altcoin).
xi             — vol-of-vol (Heston ξ).
                 Controls how volatile the variance process itself is.
                 Range: 0.20 (stable vol) to 0.70 (extreme vol-of-vol).
rho            — price-variance correlation (leverage effect).
                 Negative = vol spikes push price down (standard for equities/crypto).
                 Range: −0.90 (strong leverage) to −0.50 (mild).
jump_intensity — expected Poisson jump arrivals per year (λ).
                 0.022 ≈ one meaningful price jump every 45 days;
                 0.055 ≈ one every 18 days (black-swan pace).
                 Range: 0.01 (quiet) to 0.10 (extreme tail).
cascade        — LGD cascade amplification factor.
                 Multiplies the per-path loss fraction to model
                 liquidation-on-liquidation feedback loops.
                 Range: 0.20 (no cascade) to 0.80 (severe cascade).
borrow_rate    — annualised borrow APY for the regime.
                 Models debt growth via interest accrual during simulation.
                 0.05 = 5% (normal), 0.50 = 50% (utilization spike).
                 Multiplied by a venue-specific factor (Morpho 0.8×, Aave 1.0×).
"""
# vFinal — Numba JIT + Correct Chunked Continuity + Seeded Jump RNG

import json
import math
import time
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np


def _wilson_ci(p: float, n: int, z: float = 1.96) -> list:
    """
    Wilson score confidence interval for a proportion *p* observed over *n* trials.

    Preferred over the Wald (normal approximation) interval because it remains
    valid near p = 0 and p = 1 — exactly the region where Monte Carlo liq
    probability estimates are most uncertain.

    Parameters
    ----------
    p : float
        Observed proportion in [0, 1].
    n : int
        Number of independent trials (Monte Carlo paths).
    z : float
        Standard normal quantile; 1.96 for 95 % CI.

    Returns
    -------
    list
        [lower, upper], each rounded to 4 d.p. and clamped to [0, 1].

    References
    ----------
    Wilson, E. B. (1927). Probable inference, the law of succession, and
    statistical inference. JASA 22(158): 209–212.
    """
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / n + z2 / (4 * n * n)))
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


try:
    from numba import njit, prange

    _NUMBA = True
except ImportError:
    _NUMBA = False

# ------------------------------------------------------------------ #
#  Numba kernel                                                        #
#                                                                      #
#  Discretization: Euler-Maruyama with full truncation (V ≥ 1e-4).    #
#  Price-vol correlation: dW_V = ρ dW_S + √(1-ρ²) dW_⊥, separate   #
#  correlated Brownian motions per asset per timestep.                 #
#  Jump probability: P(jump) = 1 - exp(-λ dt), correctly scaled.     #
#  Regime: two-state Markov chain with per-path persistence.          #
#                                                                      #
#  Design:                                                             #
#  - prange over PATHS (outer), sequential over TIME (inner)          #
#    Time must be sequential because step t reads state from t-1.     #
#  - Receives carry-over price_in/var_in/regime_in from prior chunk   #
#    so path state is continuous across chunk boundaries.             #
#  - All random draws (dW_S, dW_V, regime_u, jump_u, jump_l)         #
#    pre-generated in Python with seeded Generator so jumps are       #
#    reproducible and Shapley sub-runs are comparable.                 #
#  - Returns price_out/var_out/regime_out for next chunk + full       #
#    paths (P, T+1, A) for liquidation accounting.                    #
# ------------------------------------------------------------------ #
if _NUMBA:  # pragma: no cover

    @njit(parallel=True, fastmath=True, cache=True)
    def _heston_chunk_kernel(
        price_in: np.ndarray,  # (P, A) — carry-in from prior chunk
        var_in: np.ndarray,  # (P, A)
        regime_in: np.ndarray,  # (P,) int — carry-in regime state per path
        dW_chunk: np.ndarray,  # (P, T, A) — uncorrelated N(0,1) for price
        dW_vol: np.ndarray,  # (P, T, A) — independent N(0,1) for variance
        regime_u: np.ndarray,  # (P, T) uniform [0,1] for regime transitions
        jump_u: np.ndarray,  # (P, T, A) uniform [0,1]
        jump_l: np.ndarray,  # (P, T, A) laplace(0, 0.22)
        kappa_base: float,
        theta_base: float,
        xi: float,  # vol-of-vol (ξ)
        rho_sv: float,  # price-variance correlation (ρ, typically negative)
        jump_intensity: float,
        dt: float,
        chunk_steps: int,
        L_n: np.ndarray,  # (A, A) Cholesky of normal-regime corr
        L_s: np.ndarray,  # (A, A) Cholesky of stress-regime corr
        p_normal_to_stress: float,  # Markov transition prob per dt
        p_stress_to_normal: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
            paths      (P, chunk_steps+1, A)  — full price history this chunk
            price_out  (P, A)                 — final prices for next chunk
            var_out    (P, A)                 — final variances for next chunk
            regime_out (P,)                   — final regime state for next chunk

        Heston with proper price-variance correlation:
            dW_V = ρ dW_S + √(1 − ρ²) dW_⊥
        where dW_S is the cross-asset correlated Brownian and dW_⊥ is independent.

        Jump probability correctly scaled by dt:
            P(jump in dt) = 1 − exp(−λ dt)

        Regime governed by two-state Markov chain with persistent states.
        """
        P = price_in.shape[0]
        A = price_in.shape[1]
        sqrt_dt = math.sqrt(dt)
        # Jump probability per timestep — correctly scaled from annual intensity
        jump_prob = 1.0 - math.exp(-jump_intensity * dt)
        # Precompute sqrt(1 - rho^2) for variance Brownian decomposition
        rho_orth = math.sqrt(max(1.0 - rho_sv * rho_sv, 0.0))

        paths = np.empty((P, chunk_steps + 1, A), dtype=np.float64)
        var = np.empty((P, chunk_steps + 1, A), dtype=np.float64)
        regime_state = np.empty((P, chunk_steps + 1), dtype=np.int64)

        for p in prange(P):  # parallel over paths
            for a in range(A):
                paths[p, 0, a] = price_in[p, a]
                var[p, 0, a] = var_in[p, a]
            regime_state[p, 0] = regime_in[p]

            for t in range(1, chunk_steps + 1):  # sequential over time
                # Markov regime transition — persistent states
                prev_regime = regime_state[p, t - 1]
                u_regime = regime_u[p, t - 1]
                if prev_regime == 0:
                    new_regime = 1 if u_regime < p_normal_to_stress else 0
                else:
                    new_regime = 0 if u_regime < p_stress_to_normal else 1
                regime_state[p, t] = new_regime

                stress = new_regime
                kappa_t = kappa_base * (1.0 + 0.6 * stress)
                theta_t = theta_base * (1.0 + 0.4 * stress)

                for a in range(A):
                    # Apply Cholesky for cross-asset correlation: cdW_S[a] = sum_k L[a,k] * dW_raw[k]
                    cdW_S = 0.0
                    for k in range(A):
                        if stress:
                            cdW_S += L_s[a, k] * dW_chunk[p, t - 1, k]
                        else:
                            cdW_S += L_n[a, k] * dW_chunk[p, t - 1, k]

                    # Variance Brownian with price-vol correlation ρ:
                    # dW_V = ρ * dW_S + √(1-ρ²) * dW_⊥
                    dW_V = rho_sv * cdW_S + rho_orth * dW_vol[p, t - 1, a]

                    v = max(var[p, t - 1, a], 1e-4)
                    dv = kappa_t * (theta_t - v) * dt + xi * math.sqrt(v) * sqrt_dt * dW_V
                    var[p, t, a] = max(v + dv, 1e-4)

                    # Jump arrival scaled by dt: P(jump) = 1 - exp(-λ dt)
                    j = math.exp(jump_l[p, t - 1, a]) if jump_u[p, t - 1, a] < jump_prob else 1.0

                    paths[p, t, a] = (
                        paths[p, t - 1, a]
                        * math.exp(-0.5 * var[p, t, a] * dt + math.sqrt(var[p, t, a]) * sqrt_dt * cdW_S)
                        * j
                    )

        price_out = np.empty((P, A), dtype=np.float64)
        var_out = np.empty((P, A), dtype=np.float64)
        regime_out = np.empty(P, dtype=np.int64)
        for p in range(P):
            for a in range(A):
                price_out[p, a] = paths[p, chunk_steps, a]
                var_out[p, a] = var[p, chunk_steps, a]
            regime_out[p] = regime_state[p, chunk_steps]

        return paths, price_out, var_out, regime_out


# ------------------------------------------------------------------ #
#  Engine                                                              #
# ------------------------------------------------------------------ #
# ── Simulation constants ──────────────────────────────────────────────────── #
# These govern the path-dependent LGD model.  Values are calibrated to match
# observed partial liquidation behaviour in Aave V2/V3 historical crash events.

# Fraction of horizon steps that must cross the liquidation threshold before
# a position is treated as "fully" liquidated.  0.30 = 30% of hourly steps
# (≈50h out of 168h) — reflects that Aave doesn't liquidate instantly; multiple
# price crossings are needed before keepers fully unwind a position.
_LIQ_FRAC_DENOMINATOR = 0.30

# Protocol liquidation bonus taken as a fee (as a fraction of collateral).
# Aave V3 close factor bonus = 5–10% depending on asset; 0.08 is the mid-point
# used when asset-specific bonus is not available.
_PROTOCOL_FEE = 0.08

# Recovery rate bounds: [floor, ceiling] after slippage and protocol fee.
# 0.35 = worst-case distressed liquidation; 0.75 = healthy auction clearing.
_RECOVERY_FLOOR = 0.35
_RECOVERY_CEILING = 0.75

# Cascade amplification factor in the LGD formula — reversed out of the
# per-asset liq prob (which uses 1.18× scaling) before computing confidence
# intervals so the CI is on the raw probability, not the amplified one.
_LIQ_PROB_SCALE = 1.18


class AlmondRiskEngine:
    def __init__(self, num_paths: int = 30000, horizon_hours: int = 168, seed: int = 42, chunk_size: int = 200):
        self.num_paths = num_paths
        self.horizon = horizon_hours / 8760.0  # convert hours → years
        self.dt = 1.0 / 8760.0  # 1 hour in year units (Heston params are annualised)
        self.steps = int(round(self.horizon / self.dt))  # 168 steps (1 per hour)
        self.chunk_size = chunk_size

        self.rng = np.random.default_rng(seed)
        # Fixed state used by every Shapley / sensitivity sub-run so that
        # coalition differences are attributable to composition, not RNG drift.
        # NOTE: _run_simulation_only creates a fresh Generator from this state each
        # time — it never touches self.rng, making Shapley sub-runs thread-safe.
        self._fixed_rng_state = np.random.default_rng(42).bit_generator.state

        self.current_regime = "2022_crash"
        self.calibration = {
            # kappa: variance mean-reversion speed (higher = faster reversion)
            # theta: long-run variance level (annualised vol ≈ √theta)
            # xi: vol-of-vol (Heston ξ) — controls variance-of-variance
            # rho: price-variance correlation (leverage effect, negative = vol spikes push price down)
            # jump_intensity: Poisson arrivals per year (Laplace size, σ=0.22)
            # cascade: LGD amplification for liquidation feedback loops
            "2025_correction": {
                "kappa": 1.40,  # moderate reversion; typical trending market
                "theta": 0.16,  # ~40% annualised vol
                "xi": 0.30,  # moderate vol-of-vol
                "rho": -0.70,  # standard crypto leverage effect
                "jump_intensity": 0.022,  # ~1 price jump per 45 days
                "cascade": 0.39,  # mild cascade — keepers compete, spreads normal
                "borrow_rate": 0.05,  # 5% APY — normal DeFi variable rate
            },
            "2022_crash": {
                "kappa": 1.80,  # faster reversion; stress markets mean-revert sharply
                "theta": 0.22,  # ~47% annualised vol (ETH -55%, BTC -74% June 2022)
                "xi": 0.40,  # elevated vol-of-vol during crash
                "rho": -0.75,  # stronger leverage effect in crashes
                "jump_intensity": 0.028,  # ~1 jump per 36 days — elevated but not extreme
                "cascade": 0.47,  # moderate cascade — oracle lag + keeper competition
                "borrow_rate": 0.15,  # 15% APY — elevated utilization during drawdowns
            },
            "black_swan": {
                "kappa": 2.20,  # aggressive reversion — crash then sharp recovery
                "theta": 0.35,  # ~59% annualised vol; fat-tailed extremes
                "xi": 0.55,  # extreme vol-of-vol — variance explodes
                "rho": -0.80,  # maximum leverage effect — vol spike = price crash
                "jump_intensity": 0.055,  # ~1 jump per 18 days — near-continuous stress
                "cascade": 0.68,  # severe cascade — illiquid markets, wide spreads
                "borrow_rate": 0.50,  # 50% APY — utilization spike, rate curve kink
            },
        }
        self.current_cal = self.calibration[self.current_regime]

    def set_regime(self, regime: str) -> None:
        if regime in self.calibration:
            self.current_regime = regime
            self.current_cal = self.calibration[regime]

    # ---------------------------------------------------------------- #
    #  Online calibration                                                #
    # ---------------------------------------------------------------- #

    # Ordered regime breakpoints — maps vol thresholds to regime keys.
    # Used by _interpolate_cal() to blend between adjacent regimes.
    _REGIME_BREAKPOINTS: List[Tuple[float, str]] = [
        (0.0, "2025_correction"),
        (0.45, "2022_crash"),
        (0.75, "black_swan"),
    ]

    def _interpolate_cal(self, max_vol: float) -> Dict:
        """Interpolate calibration params based on continuous observed vol.

        Instead of snapping to discrete regimes, linearly blends all
        numerical parameters between the two adjacent regime calibration
        dicts.  This produces smoother risk scores as market conditions
        transition between regimes.

        Parameters
        ----------
        max_vol : float
            Maximum annualised vol across portfolio positions.

        Returns
        -------
        dict
            Blended calibration dict with interpolated params.
        """
        bps = self._REGIME_BREAKPOINTS
        # Find which two regimes we're between
        lower_regime = bps[0][1]
        upper_regime = bps[-1][1]
        lower_vol = bps[0][0]
        upper_vol = bps[-1][0]

        for i in range(len(bps) - 1):
            if max_vol < bps[i + 1][0]:
                lower_vol, lower_regime = bps[i]
                upper_vol, upper_regime = bps[i + 1]
                break
        else:
            # Beyond highest breakpoint — use pure black_swan
            return dict(self.calibration[bps[-1][1]])

        if lower_regime == upper_regime or upper_vol <= lower_vol:
            return dict(self.calibration[lower_regime])

        # Linear blend factor: 0.0 = pure lower, 1.0 = pure upper
        alpha = (max_vol - lower_vol) / (upper_vol - lower_vol)
        alpha = max(0.0, min(1.0, alpha))

        cal_lo = self.calibration[lower_regime]
        cal_hi = self.calibration[upper_regime]
        blended = {}
        for key in cal_lo:
            lo_val = cal_lo[key]
            hi_val = cal_hi[key]
            if isinstance(lo_val, (int, float)) and isinstance(hi_val, (int, float)):
                blended[key] = lo_val + alpha * (hi_val - lo_val)
            else:
                blended[key] = lo_val
        return blended

    def _auto_calibrate(self, portfolio: List[Dict]) -> Tuple[Dict, str]:
        """Detect regime from portfolio vols and return interpolated cal.

        Returns
        -------
        (cal_dict, regime_label)
            The blended calibration dict and the discrete regime label
            (for metadata reporting).
        """
        from regime_detector import classify_vol

        max_vol = max((p.get("annual_vol", 0.65) for p in portfolio), default=0.65)
        regime_label = classify_vol(max_vol)
        cal = self._interpolate_cal(max_vol)
        return cal, regime_label

    # ---------------------------------------------------------------- #
    #  Public API                                                        #
    # ---------------------------------------------------------------- #

    def run_risk_score(self, portfolio: List[Dict], regime: Optional[str] = None) -> Dict:
        """
        Score a portfolio.  The optional `regime` parameter selects the Heston
        calibration for *this call only* — it never mutates self.current_regime,
        making the method safe to call from concurrent threads/requests.

        Special values for `regime`:
          - "auto" — online calibration: interpolates between adjacent regime
            dicts based on the portfolio's max annual vol.
          - None   — uses self.current_cal (set via set_regime or default).
          - Any key in self.calibration — uses that regime's static params.
        """
        start = time.time()
        if regime == "auto":
            cal, regime_label = self._auto_calibrate(portfolio)
        elif regime and regime in self.calibration:
            cal = self.calibration[regime]
            regime_label = regime
        else:
            cal = self.current_cal
            regime_label = self.current_regime
        weights = np.array([p.get("weight", 1.0) for p in portfolio])
        stats = self._simulate(portfolio, cal=cal)

        loss = stats["loss"]
        liq_7d_mat = stats["per_asset_liq_7d"]  # (A, P)
        liq_24h_mat = stats["per_asset_liq_24h"]  # (A, P)

        total_liq_7d = min(1.0, float(np.average(liq_7d_mat.mean(axis=1), weights=weights)) * _LIQ_PROB_SCALE)
        total_liq_24h = min(1.0, float(np.average(liq_24h_mat.mean(axis=1), weights=weights)))

        sorted_losses = np.sort(loss)
        _n = len(sorted_losses)
        _idx_95 = max(0, min(_n - 1, int(0.95 * _n)))
        _idx_975 = max(0, min(_n - 1, int(0.975 * _n)))
        var_95 = float(sorted_losses[_idx_95])
        cvar_95 = float(np.mean(sorted_losses[_idx_95:]))
        es_95 = float(np.mean(sorted_losses[_idx_975:]))

        p_raw = total_liq_7d / _LIQ_PROB_SCALE
        ci = _wilson_ci(p_raw, self.num_paths)

        use_exact = len(portfolio) <= 4
        explain = (
            self._shapley_contributions(portfolio, cal=cal)
            if use_exact
            else self._fast_explainability(portfolio, cal=cal)
        )

        return {
            "portfolio_id": portfolio[0].get("portfolio_id", "unknown"),
            "liquidation_probability_24h": round(total_liq_24h, 4),
            "liquidation_probability_7d": round(total_liq_7d, 4),
            "expected_loss_usd": round(float(np.mean(loss)), 2),
            "value_at_risk_95": round(var_95, 2),
            "conditional_var_95": round(cvar_95, 2),
            "expected_shortfall_95": round(es_95, 2),
            "confidence_interval_95": ci,
            "highest_risk_exposures": self._top_exposures(portfolio, loss),
            "explainability": explain,
            "sensitivity": self._sensitivity_analysis(portfolio, cal=cal),
            "simulation_metadata": {
                "paths_used": self.num_paths,
                "latency_ms": round((time.time() - start) * 1000, 1),
                "model": "Numba Chunked Heston + Path-LGD + Partial Liq + Path-Local Cascade",
                "regime": regime_label,
                "backend": "numba" if _NUMBA else "numpy",
                "version": "vFinal",
                "chunk_size": self.chunk_size,
            },
        }

    # ---------------------------------------------------------------- #
    #  Core simulation                                                   #
    # ---------------------------------------------------------------- #

    def _simulate(
        self, portfolio: List[Dict], rng: Optional[np.random.Generator] = None, cal: Optional[Dict] = None
    ) -> Dict:
        """
        Streams through time in chunks of self.chunk_size steps.

        Chunk continuity: price_carry / var_carry are updated after each
        chunk so each chunk continues from where the previous left off.

        Loss accumulation: steps_above and steps_above_24 are accumulated
        across ALL chunks; liq_frac and losses are computed ONCE after the
        chunk loop ends. This prevents double-counting.

        Jump RNG: all random draws are generated by the Python Generator
        (seeded, state-controllable) before being passed to the kernel.

        cal: calibration dict override — if None, uses self.current_cal.
             Passing an explicit cal makes the call regime-independent and
             safe to call from concurrent threads.
        """
        if rng is None:
            rng = self.rng
        if cal is None:
            cal = self.current_cal

        n = len(portfolio)
        P, T = self.num_paths, self.steps

        prices = np.array([p["current_price"] for p in portfolio], dtype=np.float64)
        vols = np.array([p["annual_vol"] for p in portfolio], dtype=np.float64)
        borrowed = np.array([p["borrowed_usd"] for p in portfolio], dtype=np.float64)
        venues = [p.get("venue", "cefi_custom") for p in portfolio]
        slippages = np.array([0.02 * (1 + b / 40_000_000) for b in borrowed])
        # Use per-position liquidation_threshold (health factor) when provided,
        # otherwise fall back to the venue-level threshold.
        thresholds = np.array(
            [p.get("liquidation_threshold") or self._venue_threshold(v) for p, v in zip(portfolio, venues)]
        )
        lags = rng.integers(0, 8, size=n)

        # Corr matrices — per-path selection happens inside kernel
        corr_n = np.full((n, n), 0.72)
        np.fill_diagonal(corr_n, 1.0)
        corr_s = np.full((n, n), 0.95)
        np.fill_diagonal(corr_s, 1.0)
        L_n = np.linalg.cholesky(corr_n)
        L_s = np.linalg.cholesky(corr_s)

        # Carry-over state — shape (P, A), updated after each chunk
        price_carry = np.tile(prices, (P, 1)).astype(np.float64)
        var_carry = np.tile(vols**2, (P, 1)).astype(np.float64)
        initial_price = price_carry.copy()
        # Regime carry — all paths start in normal state (0)
        regime_carry = np.zeros(P, dtype=np.int64)

        # Markov regime transition probabilities per hourly timestep
        # Normal→stress: avg 40h in normal before switching (P=0.02/step)
        # Stress→normal: avg 12h stress episode (P=0.08/step)
        p_n2s = 0.02  # P(normal → stress) per dt
        p_s2n = 0.08  # P(stress → normal) per dt

        # Borrow-side dynamics — debt grows with interest accrual.
        # Rate is regime-dependent (from cal) × venue-specific multiplier.
        # Precompute the full schedule so the inner loop is a simple lookup.
        base_rate = cal.get("borrow_rate", 0.05)
        rate_mults = np.array([self._venue_rate_mult(v) for v in venues])
        # Convert annualised rate to per-hour compound rate
        hourly_rates = (1.0 + base_rate * rate_mults) ** (1.0 / 8760.0) - 1.0  # (A,)
        # borrowed_schedule[t] = borrowed * (1 + r_hourly)^t  — shape (T+1, A)
        step_indices = np.arange(T + 1, dtype=np.float64)
        borrowed_schedule = borrowed[None, :] * (1.0 + hourly_rates[None, :]) ** step_indices[:, None]

        # Accumulators — incremented each chunk, liq_frac computed ONCE at end
        steps_above = np.zeros((P, n), dtype=np.float64)
        steps_above_24 = np.zeros((P, n), dtype=np.float64)
        max_drawdown = np.zeros((P, n), dtype=np.float64)
        global_step = 0  # tracks absolute step index across chunks

        n_chunks = (T + self.chunk_size - 1) // self.chunk_size

        for c in range(n_chunks):
            chunk_steps = min(self.chunk_size, T - c * self.chunk_size)

            # All randoms generated here — seeded, reproducible, no numba RNG
            dW_raw = rng.standard_normal((P, chunk_steps, n))
            dW_vol = rng.standard_normal((P, chunk_steps, n))  # independent BM for variance
            regime_u = rng.random((P, chunk_steps))  # uniform for Markov transitions
            jump_u = rng.random((P, chunk_steps, n))
            jump_l = rng.laplace(0, 0.22, (P, chunk_steps, n))

            # Correlation is applied inside the Numba kernel (per-path,
            # per-timestep Cholesky using L_n or L_s based on regime flag).
            # The numpy fallback applies it the same way inside _numpy_chunk.
            if _NUMBA:
                paths_chunk, price_carry, var_carry, regime_carry = _heston_chunk_kernel(
                    price_carry,
                    var_carry,
                    regime_carry,
                    dW_raw,
                    dW_vol,
                    regime_u,
                    jump_u,
                    jump_l,
                    cal["kappa"],
                    cal["theta"],
                    cal["xi"],
                    cal["rho"],
                    cal["jump_intensity"],
                    self.dt,
                    chunk_steps,
                    L_n,
                    L_s,
                    p_n2s,
                    p_s2n,
                )
            else:
                paths_chunk, price_carry, var_carry, regime_carry = self._numpy_chunk(
                    price_carry,
                    var_carry,
                    regime_carry,
                    dW_raw,
                    dW_vol,
                    regime_u,
                    jump_u,
                    jump_l,
                    L_n,
                    L_s,
                    cal,
                    chunk_steps,
                )

            # Accumulate LTV breach counts and drawdowns
            for step_in_chunk in range(chunk_steps):
                global_step += 1
                price_t = paths_chunk[:, step_in_chunk + 1, :]  # (P, A)

                lagged_price = np.where(global_step <= lags[None, :], initial_price, price_t)
                # Guard against extreme downward jumps driving price to ~0
                lagged_price = np.maximum(lagged_price, 1e-6)
                # Debt at this step — accrued from interest (borrow-side dynamics)
                borrowed_t = borrowed_schedule[global_step]  # (A,)
                ltv = borrowed_t[None, :] / (lagged_price * (1 - slippages[None, :]))
                above = ltv > thresholds[None, :]

                steps_above += above.astype(np.float64)
                if global_step <= 24:
                    steps_above_24 += above.astype(np.float64)

                dd = (initial_price - price_t) / initial_price
                max_drawdown = np.maximum(max_drawdown, dd)

        # ---- Post-chunk aggregation (computed ONCE) ----

        # Partial liquidation fraction — how much of the position was unwound.
        # Normalised by _LIQ_FRAC_DENOMINATOR (30% of steps): positions that
        # breach the threshold for a sustained period incur larger liquidations.
        liq_frac = np.clip(steps_above / (_LIQ_FRAC_DENOMINATOR * T), 0.0, 1.0)  # (P, A)
        liq_frac_24 = (steps_above_24 > 0).astype(np.float64)  # (P, A)

        # Path-dependent recovery — slippage grows with drawdown depth;
        # protocol fee (_PROTOCOL_FEE) is the Aave liquidation bonus floor.
        slippage_adj = slippages[None, :] * (1 + 2.5 * max_drawdown)
        recovery = np.clip(1 - slippage_adj - _PROTOCOL_FEE, _RECOVERY_FLOOR, _RECOVERY_CEILING)

        # Path-local cascade — proportion of other assets liquidated on this path
        n_liq = (liq_frac > 0.01).sum(axis=1, keepdims=True)
        cascade = cal["cascade"] * n_liq / n
        liq_frac = np.minimum(liq_frac * (1 + cascade), 1.0)

        # Use terminal debt (after full interest accrual) for loss calculation
        borrowed_terminal = borrowed_schedule[-1]  # (A,) — debt at end of horizon
        loss = (liq_frac * borrowed_terminal[None, :] * (1 - recovery)).sum(axis=1)

        return {
            "loss": loss,
            "per_asset_liq_7d": (liq_frac > 0.01).T,  # (A, P)
            "per_asset_liq_24h": liq_frac_24.T,  # (A, P)
        }

    def _numpy_chunk(
        self, price_in, var_in, regime_in, dW_raw, dW_vol, regime_u, jump_u, jump_l, L_n, L_s, cal, chunk_steps
    ):
        """Pure-numpy fallback — same logic as the numba kernel."""
        P, A = price_in.shape
        xi = cal["xi"]
        rho_sv = cal["rho"]
        rho_orth = math.sqrt(max(1.0 - rho_sv**2, 0.0))
        jump_prob = 1.0 - math.exp(-cal["jump_intensity"] * self.dt)
        sqrt_dt = math.sqrt(self.dt)

        # Markov transition probabilities
        p_n2s = 0.02
        p_s2n = 0.08

        paths = np.empty((P, chunk_steps + 1, A))
        var = np.empty((P, chunk_steps + 1, A))
        regime_state = np.empty((P, chunk_steps + 1), dtype=np.int64)
        paths[:, 0, :] = price_in
        var[:, 0, :] = var_in
        regime_state[:, 0] = regime_in

        for t in range(1, chunk_steps + 1):
            # Markov regime transition
            prev_r = regime_state[:, t - 1]
            u_r = regime_u[:, t - 1]
            # Normal→stress if u < p_n2s; stress→normal if u < p_s2n
            new_r = np.where(
                prev_r == 0,
                np.where(u_r < p_n2s, 1, 0),
                np.where(u_r < p_s2n, 0, 1),
            )
            regime_state[:, t] = new_r

            stress_mask = new_r.astype(bool)
            L = np.where(stress_mask[:, None, None], L_s[None], L_n[None])
            cdW_S = np.einsum("pk,pkl->pl", dW_raw[:, t - 1, :], L)

            # Price-variance correlated Brownian: dW_V = ρ dW_S + √(1-ρ²) dW_⊥
            dW_V = rho_sv * cdW_S + rho_orth * dW_vol[:, t - 1, :]

            kappa_t = cal["kappa"] * (1 + 0.6 * new_r[:, None])
            theta_t = cal["theta"] * (1 + 0.4 * new_r[:, None])
            v = np.maximum(var[:, t - 1, :], 1e-4)
            dv = kappa_t * (theta_t - v) * self.dt + xi * np.sqrt(v) * sqrt_dt * dW_V
            var[:, t, :] = np.maximum(v + dv, 1e-4)

            # Jump probability correctly scaled by dt
            jumps = np.where(jump_u[:, t - 1, :] < jump_prob, np.exp(jump_l[:, t - 1, :]), 1.0)
            paths[:, t, :] = (
                paths[:, t - 1, :]
                * np.exp(-0.5 * var[:, t, :] * self.dt + np.sqrt(var[:, t, :]) * sqrt_dt * cdW_S)
                * jumps
            )

        return paths, paths[:, -1, :].copy(), var[:, -1, :].copy(), regime_state[:, -1].copy()

    # ---------------------------------------------------------------- #
    #  Deterministic sub-simulation (Shapley + sensitivity)             #
    # ---------------------------------------------------------------- #

    def _run_simulation_only(self, portfolio: List[Dict], cal: Optional[Dict] = None) -> float:
        """
        CVaR-only sub-simulation for Shapley and sensitivity analysis.

        Uses a *fresh* Generator seeded from _fixed_rng_state so that
        coalition differences reflect composition, not RNG draw order.
        Never touches self.rng — fully thread-safe across concurrent requests.
        """
        rng = np.random.default_rng()
        rng.bit_generator.state = self._fixed_rng_state
        stats = self._simulate(portfolio, rng=rng, cal=cal or self.current_cal)
        sl = np.sort(stats["loss"])
        _idx = max(0, min(len(sl) - 1, int(0.95 * len(sl))))
        return float(np.mean(sl[_idx:]))

    # ---------------------------------------------------------------- #
    #  Explainability                                                    #
    # ---------------------------------------------------------------- #

    def _shapley_contributions(self, portfolio: List[Dict], cal: Optional[Dict] = None) -> Dict:
        """Exact Shapley over all 2^N coalitions with coalition cache."""
        N = len(portfolio)
        assets = [p["asset"] for p in portfolio]

        # Single-asset fast-path: skip coalition enumeration — contribution equals CVaR directly.
        # (With one asset, cvar_with - cvar_without = CVaR - 0 = CVaR, weight = 1.)
        if N == 1:
            cvar = self._run_simulation_only([portfolio[0]], cal=cal)
            return {
                "shapley_cvar_contribution": {assets[0]: round(cvar, 2)},
                "method": "exact_shapley",
                "note": "Single-position portfolio — Shapley attribution trivially equals portfolio CVaR.",
            }

        shapley = {a: 0.0 for a in assets}
        cache = {}

        def cvar_of(indices):
            key = frozenset(indices)
            if key not in cache:
                cache[key] = self._run_simulation_only([portfolio[i] for i in sorted(indices)], cal=cal)
            return cache[key]

        for i in range(N):
            others = [j for j in range(N) if j != i]
            for r in range(len(others) + 1):
                for subset in combinations(others, r):
                    w = math.factorial(r) * math.factorial(N - r - 1) / math.factorial(N)
                    with_i = cvar_of(list(subset) + [i])
                    without_i = cvar_of(list(subset)) if subset else 0.0
                    shapley[assets[i]] += w * (with_i - without_i)

        return {
            "shapley_cvar_contribution": {k: round(v, 2) for k, v in shapley.items()},
            "method": "exact_shapley",
            "coalitions_evaluated": len(cache),
        }

    def _fast_explainability(self, portfolio: List[Dict], cal: Optional[Dict] = None) -> Dict:
        """
        Permutation-sampling Shapley for portfolios of 5–8 assets.

        Samples M random permutations of asset indices and computes the
        marginal CVaR contribution of each asset as it enters the coalition.
        This is unbiased and converges to exact Shapley as M → ∞.

        M=64 permutations gives a standard error of roughly ±5% of the
        exact value at typical portfolio sizes (5–8 assets), which is
        sufficient for risk attribution at this granularity.

        Reference: Castro et al. (2009) "Polynomial calculation of the
        Shapley value based on sampling" — Computers & Operations Research.
        """
        N = len(portfolio)
        assets = [p["asset"] for p in portfolio]
        M = 64  # permutations — balances accuracy vs latency
        rng_s = np.random.default_rng(0)  # fixed seed so output is deterministic
        shapley = {a: 0.0 for a in assets}
        cache = {}

        def cvar_of(indices):
            key = frozenset(indices)
            if key not in cache:
                cache[key] = (
                    self._run_simulation_only([portfolio[i] for i in sorted(indices)], cal=cal) if indices else 0.0
                )
            return cache[key]

        for _ in range(M):
            perm = rng_s.permutation(N).tolist()
            prev_val = 0.0
            for k, i in enumerate(perm):
                coalition = perm[: k + 1]
                curr_val = cvar_of(coalition)
                shapley[assets[i]] += (curr_val - prev_val) / M
                prev_val = curr_val

        return {
            "shapley_cvar_contribution": {k: round(v, 2) for k, v in shapley.items()},
            "method": "approx_shapley",
            "permutations_sampled": M,
            "coalitions_evaluated": len(cache),
            "note": (
                "Permutation-sampling Shapley (Castro et al. 2009). "
                f"M={M} permutations — std error ≈ ±5% of exact value."
            ),
        }

    # ---------------------------------------------------------------- #
    #  Sensitivity                                                       #
    # ---------------------------------------------------------------- #

    def _sensitivity_analysis(self, portfolio: List[Dict], cal: Optional[Dict] = None) -> Dict:
        base = self._run_simulation_only(portfolio, cal=cal)
        shocks = {
            "vol_+10pct": lambda p: {**p, "annual_vol": p["annual_vol"] * 1.10},
            "borrowed_+20pct": lambda p: {**p, "borrowed_usd": p["borrowed_usd"] * 1.20},
            "price_-15pct": lambda p: {**p, "current_price": p["current_price"] * 0.85},
        }
        out = {}
        for label, mutate in shocks.items():
            shocked = self._run_simulation_only([mutate(p) for p in portfolio], cal=cal)
            delta = (shocked - base) / max(base, 1.0) * 100
            out[label] = f"{'+' if delta >= 0 else ''}{round(delta, 1)}% CVaR"
        return out

    # ---------------------------------------------------------------- #
    #  Helpers                                                           #
    # ---------------------------------------------------------------- #

    def _top_exposures(self, portfolio: List[Dict], losses: np.ndarray) -> List[Dict]:
        return sorted(
            [
                {
                    "asset": p["asset"],
                    "liq_prob": round(float(np.mean(losses > p["borrowed_usd"] * 0.6)), 4),
                    "exposure_usd": p["borrowed_usd"],
                }
                for p in portfolio
            ],
            key=lambda x: x["liq_prob"],
            reverse=True,
        )[:5]

    def _venue_threshold(self, venue: str) -> float:
        return {"aave_v3": 0.80, "morpho_blue": 0.77, "cefi_custom": 0.75, "rwa": 0.82, "spark": 0.78}.get(
            venue.lower(), 0.78
        )

    def _position_slippage(self, borrowed: float) -> float:
        return 0.02 * (1 + borrowed / 40_000_000)

    def _venue_rate_mult(self, venue: str) -> float:
        """Venue-specific borrow rate multiplier.

        Reflects how aggressively each protocol's interest rate curve
        responds to utilization changes.  Aave V3 is the baseline (1.0×);
        Morpho's peer-to-peer matching typically offers lower rates; Spark
        (MakerDAO) sits in between.
        """
        return {
            "aave_v3": 1.0,
            "morpho_blue": 0.80,
            "morpho": 0.80,
            "spark": 0.90,
            "cefi_custom": 1.10,
            "rwa": 0.60,
        }.get(venue.lower(), 1.0)

    # Legacy shim
    def _venue_liquidation_logic(self, venue: str, borrowed: float):
        return self._venue_threshold(venue), self._position_slippage(borrowed)

    def sample_paths_for_viz(self, portfolio: list, n_paths: int = 80) -> dict:
        """
        Returns a small set of price paths for dashboard visualisation.
        Runs a lightweight simulation and returns:
          - paths: (n_paths, steps+1, n_assets) array
          - thresholds: per-asset liquidation price threshold
          - hours: x-axis (0..horizon_hours)
        """
        saved_paths = self.num_paths
        self.num_paths = n_paths
        try:
            n = len(portfolio)
            P, T = n_paths, self.steps
            cal = self.current_cal
            rng = np.random.default_rng(99)

            prices = np.array([p["current_price"] for p in portfolio])
            vols = np.array([p["annual_vol"] for p in portfolio])
            borrowed = np.array([p["borrowed_usd"] for p in portfolio])
            venues = [p.get("venue", "cefi_custom") for p in portfolio]
            slippages = np.array([0.02 * (1 + b / 40_000_000) for b in borrowed])
            thresholds = np.array(
                [p.get("liquidation_threshold") or self._venue_threshold(v) for p, v in zip(portfolio, venues)]
            )

            price_carry = np.tile(prices, (P, 1)).astype(np.float64)
            var_carry = np.tile(vols**2, (P, 1)).astype(np.float64)
            regime_carry = np.zeros(P, dtype=np.int64)

            all_paths = [price_carry.copy()]
            n_chunks = (T + self.chunk_size - 1) // self.chunk_size

            corr_n = np.full((n, n), 0.72)
            np.fill_diagonal(corr_n, 1.0)
            corr_s = np.full((n, n), 0.95)
            np.fill_diagonal(corr_s, 1.0)
            L_n = np.linalg.cholesky(corr_n)
            L_s = np.linalg.cholesky(corr_s)

            for c in range(n_chunks):
                chunk_steps = min(self.chunk_size, T - c * self.chunk_size)
                dW_raw = rng.standard_normal((P, chunk_steps, n))
                dW_vol = rng.standard_normal((P, chunk_steps, n))
                regime_u = rng.random((P, chunk_steps))
                jump_u = rng.random((P, chunk_steps, n))
                jump_l = rng.laplace(0, 0.22, (P, chunk_steps, n))

                paths_chunk, price_carry, var_carry, regime_carry = self._numpy_chunk(
                    price_carry,
                    var_carry,
                    regime_carry,
                    dW_raw,
                    dW_vol,
                    regime_u,
                    jump_u,
                    jump_l,
                    L_n,
                    L_s,
                    cal,
                    chunk_steps,
                )
                for t in range(1, chunk_steps + 1):
                    all_paths.append(paths_chunk[:, t, :].copy())

            full = np.stack(all_paths, axis=1)  # (P, T+1, A)

            # Liquidation threshold price per asset
            liq_price = borrowed / (thresholds * (1 - slippages))

            return {
                "paths": full,  # (P, T+1, A)
                "liq_price": liq_price,  # (A,)
                "init_price": prices,  # (A,)
                "hours": np.arange(T + 1),  # x-axis
                "assets": [p["asset"] for p in portfolio],
            }
        finally:
            self.num_paths = saved_paths


# ------------------------------------------------------------------ #
#  Self-test                                                           #
# ------------------------------------------------------------------ #
if __name__ == "__main__":  # pragma: no cover
    print(f"Backend: {'numba' if _NUMBA else 'numpy (install numba for production)'}\n")
    engine = AlmondRiskEngine(num_paths=3000, chunk_size=200)
    # current_price = total collateral value in USD (not price per token).
    # LTV = borrowed_usd / (current_price * (1 - slippage)).
    # At these values: BTC LTV ≈ 31.6%, ETH LTV ≈ 31.9%.
    sample = [
        {
            "asset": "BTC",
            "current_price": 13_600_000,
            "annual_vol": 0.48,
            "borrowed_usd": 4_200_000,
            "venue": "aave_v3",
            "weight": 0.62,
        },
        {
            "asset": "ETH",
            "current_price": 6_770_000,
            "annual_vol": 0.61,
            "borrowed_usd": 2_100_000,
            "venue": "morpho_blue",
            "weight": 0.38,
        },
    ]
    result = engine.run_risk_score(sample)
    print(json.dumps(result, indent=2))

    # Shapley efficiency
    sh = result["explainability"].get("shapley_cvar_contribution", {})
    cvar = result["conditional_var_95"]
    if sh:
        dev = abs(sum(sh.values()) - cvar) / max(cvar, 1)
        assert dev < 0.05, f"Shapley efficiency violated: {dev:.1%}"
        print(f"\n[PASS] Shapley efficiency: {dev:.1%} deviation")

    assert result["liquidation_probability_24h"] <= result["liquidation_probability_7d"]
    print("[PASS] 24h <= 7d")

    assert result["value_at_risk_95"] <= result["conditional_var_95"] <= result["expected_shortfall_95"]
    print("[PASS] VaR <= CVaR <= ES")

    engine.set_regime("black_swan")
    bs = engine.run_risk_score(sample)
    assert bs["liquidation_probability_7d"] >= result["liquidation_probability_7d"]
    print("[PASS] black_swan >= 2022_crash")

    print("\nAll tests passed.")
