# Trading Edge Validation — Immutable Decision Document

**Date committed:** 2026-04-24
**Status:** BINDING. Any edit to this document after its initial commit
invalidates the test protocol.

---

## Hypothesis under test

> A bot using `score_max` (vol-adjusted multi-asset DTL) generates higher
> realized liquidation PnL than an HF-based baseline bot under real Polygon
> Aave V3 market conditions, over a ≥ 21-day live run with identical execution
> infrastructure.

## Scope

- **Chain:** Polygon
- **Protocol:** Aave V3
- **Execution:** flash-loan-backed liquidations via identical infra for both bots
- **Universe:** all positions with debt ≥ $5,000
- **Parallel universes:** multi-asset (≥ 2 collateral assets with > 5% weight) AND full universe

## GO criteria — ALL must hold

1. **PnL superiority:** `score_max` bot realized PnL ≥ 1.5× HF baseline PnL
2. **Absolute profitability:** net PnL > $0 after gas + failed-tx costs
3. **Execution viability:** win rate ≥ 20% of attempted liquidations

## NO-GO triggers — ANY one triggers

- PnL ≤ 1.2× HF baseline, OR
- Net PnL ≤ $0, OR
- Win rate < 10%

## Indeterminate zone

Results between GO and NO-GO thresholds.
- Extend live execution by +14 days with **no changes** to system, thresholds, or logging.
- If still indeterminate after extension → **NO-GO by default.**

## Minimum sample requirement

Kill switch requires BOTH:
- ≥ 21 days of live execution, AND
- ≥ 50 attempted liquidations (per bot)

If < 50 attempts after 21 days → extend up to +14 days.
If < 50 after extension → **scope failure**, not signal failure. Widen scope
(e.g., lower min debt threshold, add full universe) and re-run. Do NOT conclude
on the signal from an under-sampled test.

## Execution failure branch

Triggered if: identified opportunities show high theoretical PnL, but attempted
win rate < 10% (i.e., signal is good, execution loses).

- Maximum 3 weeks of execution-layer work (private relay integration, gas strategy, latency improvements)
- Re-run full 21-day protocol with ≥ 50 attempts
- If still NO-GO → kill the trading path permanently. Do not rewrite the bot a third time.

## NO-GO commitment

On NO-GO:
1. Stop the bot strategy immediately.
2. No parameter tuning, no re-running, no new datasets, no regime-hunting.
3. Next step: 2 weeks of analytics / risk-product customer discovery (5–10 protocol risk team interviews).
4. Do not reopen the trading path without **new primary evidence** — i.e., a new
   Phase 1.5-style validation result in a different regime or chain, produced
   under the same immutable protocol as this test.

## Pre-test checkpoints

Before live execution begins:
- [x] This decision doc committed to git with visible hash
- [ ] Competitive scan complete (top Polygon Aave V3 liquidators identified)
- [ ] Phase 0 flash-loan validation passed (3 asset categories: volatile, stable, edge)
- [ ] Logging schema implemented and end-to-end tested
- [ ] Both bots run in parallel on Polygon testnet
- [ ] Private relay path (Fastlane PFL or equivalent) integrated

## Logging schema (non-negotiable — do not skip to save time)

For every opportunity observed:
```
wallet_id, timestamp_observed,
identified_by_model (HF / score_max / both),
rank_position_hf, rank_position_score_max,
attempted (yes/no), reason_not_attempted,
won (yes/no), winner_address,
pnl_estimate_usd, pnl_realized_usd,
gas_used, latency_ms_detect_to_submit,
path (public_mempool / private_relay)
```

Derived metrics computed during post-hoc analysis:
- Selection quality: identified → attempted
- Execution quality: attempted → won
- End-to-end: identified → won
- Opportunity leakage: ranked top-K but not attempted; attempted but lost

## Realism statements (acknowledged before start)

- The edge is conditional (multi-asset, slow-burn regimes), not universal.
- A GO result at this sample size is "pilot-validated, worth ~3 more months of investment," not "proven alpha."
- Private orderflow may dominate the competitive surface and can zero the edge independent of signal quality.
- 50 attempted liquidations is small-sample statistics. The GO threshold is calibrated for this.

## Budget ceiling

Total time investment before next strategic inflection:
- Phase 0: 3 days
- Infra build: 14 days
- Paper trading (debug only): 10 days
- Live execution: 21 days (extendable +14 once)
- Execution-failure rebuild: +21 days max, once
- **Hard cap: 10 weeks from today.**

If NO-GO or still indeterminate at the cap → pivot as committed above.
