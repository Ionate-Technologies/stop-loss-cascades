"""H2 test (PRD Stage 4)."""

import numpy as np
import polars as pl
import pytest
from scipy.stats import spearmanr

from stop_loss_cascades.data.parquet import DAY_MS
from stop_loss_cascades.events.forced_flow import h2_table


def events(link: float, seed: int = 0, n: int = 3_000) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    drop, sigma = rng.normal(size=n), rng.uniform(20, 200, n)
    return pl.DataFrame(
        {
            "symbol": rng.choice(["A", "B"], n, p=[0.25, 0.75]),
            "ts_ms": rng.integers(0, 600, n) * DAY_MS,
            "oi_change": -drop * 1e-3,
            "flow_z_peak": rng.exponential(5, n),
            "sigma_bps": sigma,
            "c_entry_bps_60": sigma * np.exp(link * drop + rng.normal(size=n)),
        }
    )


def test_correlation_is_spearman_within_assets_weighted_by_events() -> None:
    table = events(0.3)
    result, deciding = h2_table(table, 500, 0.95, seed=0)
    rows = result.filter((pl.col("measure") == "oi_drop") & (pl.col("outcome") == "sigma"))
    want = {}
    for (symbol,), own in table.group_by("symbol"):
        outcome = own["c_entry_bps_60"] / own["sigma_bps"]
        want[symbol] = (spearmanr(-own["oi_change"], outcome).statistic, own.height)
    for symbol, (rho, _) in want.items():
        got = rows.filter(pl.col("symbol") == symbol)["spearman"][0]
        assert got == pytest.approx(rho)
    average = sum(r * n for r, n in want.values()) / table.height
    assert deciding.estimate == pytest.approx(average)
    assert deciding.lower > 0
    top = rows.filter(pl.col("symbol") == "ALL").row(0, named=True)
    assert top["median_highest_fifth"] > top["median_lowest_fifth"]


def test_no_link_gives_an_interval_around_zero() -> None:
    _, deciding = h2_table(events(0.0), 500, 0.95, seed=0)
    assert deciding.lower < 0 < deciding.upper
    assert deciding.upper - deciding.lower == pytest.approx(4 / 3_000**0.5, rel=0.25)


def test_missing_readings_are_left_out() -> None:
    table = events(0.3).with_columns(
        pl.when(pl.int_range(pl.len()) < 1_000)
        .then(float("nan"))
        .otherwise(pl.col("oi_change"))
        .alias("oi_change")
    )
    result, _ = h2_table(table, 50, 0.95, seed=0)
    assert result.filter(pl.col("symbol") == "ALL")["n_events"].to_list() == [
        2000,
        2000,
        3000,
        3000,
    ]
