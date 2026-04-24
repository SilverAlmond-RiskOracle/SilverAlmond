"""Cross-chain dedupe/flagging for the Phase 1 validation dataset.

Reads data/clean_multichain_aug2024_{positions,assets}.csv and writes
_dedup.csv variants with a `borrower_global_first` boolean flag that marks
the earliest liquidation per borrower across all chains (ordered by liq_time,
then chain, then tx_hash for determinism).

Keeps every row. Downstream code can filter `borrower_global_first == True`
for a first-liq-per-borrower-globally benchmark, or use the borrower as the
fold unit in LOEO CV to prevent leakage across same-wallet cross-chain events.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
POS_IN = DATA / "clean_multichain_aug2024_positions.csv"
ASSETS_IN = DATA / "clean_multichain_aug2024_assets.csv"
POS_OUT = DATA / "clean_multichain_aug2024_positions_dedup.csv"
ASSETS_OUT = DATA / "clean_multichain_aug2024_assets_dedup.csv"


def add_global_first_flag(positions: pd.DataFrame) -> pd.DataFrame:
    ordered = positions.sort_values(["liq_time", "chain", "tx_hash"], kind="stable")
    first_tx = ordered.groupby("borrower", sort=False)["tx_hash"].first()
    positions = positions.copy()
    positions["borrower_global_first"] = positions["tx_hash"].isin(set(first_tx))
    return positions


def main() -> None:
    positions = pd.read_csv(POS_IN)
    assets = pd.read_csv(ASSETS_IN)

    positions = add_global_first_flag(positions)

    flag_by_tx = dict(zip(positions["tx_hash"], positions["borrower_global_first"], strict=True))
    assets = assets.copy()
    assets["borrower_global_first"] = assets["tx_hash"].map(flag_by_tx)
    missing = assets["borrower_global_first"].isna().sum()
    if missing:
        raise RuntimeError(f"{missing} asset rows have no matching position tx_hash")
    assets["borrower_global_first"] = assets["borrower_global_first"].astype(bool)

    positions.to_csv(POS_OUT, index=False)
    assets.to_csv(ASSETS_OUT, index=False)

    total = len(positions)
    first = int(positions["borrower_global_first"].sum())
    multi_chain_borrowers = (
        positions.groupby("borrower")["chain"].nunique().pipe(lambda s: (s > 1).sum())
    )
    print(f"positions: {total} total, {first} global-first, {total - first} subsequent-chain")
    print(f"unique borrowers: {positions['borrower'].nunique()}")
    print(f"borrowers on >1 chain: {multi_chain_borrowers}")
    print(f"assets: {len(assets)} rows, {int(assets['borrower_global_first'].sum())} global-first")
    print(f"wrote {POS_OUT.name}, {ASSETS_OUT.name}")


if __name__ == "__main__":
    main()
