"""
update_observed_rates.py
────────────────────────
Reads the Dune per-user position CSVs and computes empirical liquidation rates
for each LTV_BUCKET point used in backtest_v3.py.

Each LTV_BUCKET point gets a non-overlapping window so observed rates are
monotonically increasing and each window has a unique rate:

  LTV_BUCKET   window lo   window hi   rationale
  ──────────   ──────────  ──────────  ─────────────────────────────────────
  0.20         0.10        0.27        low-LTV baseline
  0.35         0.27        0.43        straddles 25-35% + 35-45% Dune buckets
  0.50         0.43        0.57        centered on 45-55% Dune bucket
  0.65         0.57        0.70        mostly 55-65% Dune bucket
  0.75         0.70        0.78        lower 65-75% Dune bucket
  0.82         0.78        0.90        75-85% Dune bucket

Monotonicity check is run and a warning is printed if violated (it shouldn't be
for well-behaved crash events).

Outputs:
  data/observed_may2021.json    — {ltv: rate, ...}
  data/observed_june2022.json   — {ltv: rate, ...}

Also prints the lines to paste into backtest_v3.py SCENARIOS.
"""

import json
import pathlib
import pandas as pd

DATA  = pathlib.Path("data")

# LTV_BUCKET point → (window_lo, window_hi)
WINDOWS = {
    0.20: (0.10, 0.27),
    0.35: (0.27, 0.43),
    0.50: (0.43, 0.57),
    0.65: (0.57, 0.70),
    0.75: (0.70, 0.78),
    0.82: (0.78, 0.90),
}

CRASH_FILES = {
    "may_2021":  DATA / "aave_v2_may_2021_positions.csv",
    "june_2022": DATA / "aave_v2_june_2022_positions.csv",
}


def compute_rates(csv_path: pathlib.Path, windows: dict) -> dict:
    df = pd.read_csv(csv_path)
    df["ltv"]           = pd.to_numeric(df["ltv"],           errors="coerce")
    df["was_liquidated"] = pd.to_numeric(df["was_liquidated"], errors="coerce")
    df = df.dropna(subset=["ltv", "was_liquidated"])

    rates = {}
    for ltv_pt, (lo, hi) in sorted(windows.items()):
        mask   = (df["ltv"] >= lo) & (df["ltv"] < hi)
        subset = df[mask]
        n      = len(subset)
        if n == 0:
            # fallback: use nearest bucket
            print(f"  [WARN] No positions in [{lo:.2f}, {hi:.2f}) for LTV={ltv_pt} — using 0.0")
            rates[ltv_pt] = 0.0
        else:
            rate = round(float(subset["was_liquidated"].mean()), 4)
            rates[ltv_pt] = rate
            print(f"  LTV {ltv_pt:.2f}  [{lo:.2f},{hi:.2f})  n={n:,}  liq_rate={rate:.1%}")

    return rates


def check_monotonicity(rates: dict, label: str):
    pts  = sorted(rates.keys())
    prev = -1.0
    ok   = True
    for p in pts:
        if rates[p] < prev:
            print(f"  [WARN] {label}: non-monotone at LTV={p:.2f} ({rates[p]:.4f} < {prev:.4f})")
            ok = False
        prev = rates[p]
    if ok:
        print(f"  [OK] {label}: rates are monotonically non-decreasing")


def main():
    all_rates = {}

    for window_key, csv_path in CRASH_FILES.items():
        if not csv_path.exists():
            print(f"[SKIP] {csv_path} not found — run dune_positions.py first")
            continue

        print(f"\n{'='*60}")
        print(f"  {window_key.replace('_', ' ').title()}")
        print(f"  Source: {csv_path}")
        df_info = pd.read_csv(csv_path)
        print(f"  Total positions: {len(df_info):,}")
        print(f"  Total liquidated: {int(pd.to_numeric(df_info['was_liquidated'], errors='coerce').sum()):,}")
        print(f"{'='*60}")

        rates = compute_rates(csv_path, WINDOWS)
        check_monotonicity(rates, window_key)

        out = DATA / f"observed_{window_key}.json"
        with open(out, "w") as f:
            json.dump(rates, f, indent=2)
        print(f"\n  Saved → {out}")

        all_rates[window_key] = rates

    # Print paste-ready lines for backtest_v3.py
    if all_rates:
        print("\n" + "="*60)
        print("  PASTE INTO backtest_v3.py SCENARIOS:")
        print("="*60)
        for window_key, rates in all_rates.items():
            rate_str = ", ".join(f"{k}: {v}" for k, v in sorted(rates.items()))
            print(f"\n  # {window_key}")
            print(f'  "observed": {{{rate_str}}},')


if __name__ == "__main__":
    main()
