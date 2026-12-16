"""H2: does the continuation grow with the forced flow at the break (PRD Stage 4)?

The proxy failed its validation, so the plan's rule makes the open-interest drop the
measure that decides. The peak 1-second volume z-score in the minute after the break is a
secondary, exploratory measure. Both are compared with the 60-minute continuation from
the break price, in sigma (decides) and in bps. See docs/decisions.md, 15 and 16 Dec 2026.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import rankdata

from stop_loss_cascades.eval.bootstrap import Interval, interval_from
from stop_loss_cascades.events.study import ALL, day_of

MEASURES = {"oi_drop": -pl.col("oi_change"), "volume_z": pl.col("flow_z_peak")}
OUTCOMES = {
    "sigma": pl.col("c_entry_bps_60") / pl.col("sigma_bps"),
    "bps": pl.col("c_entry_bps_60"),
}
DECIDES = ("oi_drop", "sigma")
_PARTS = 5


def _rank_correlation(sums: np.ndarray) -> np.ndarray:
    """Correlation from rows of weighted sums of 1, x, y, xx, yy and xy."""
    n, x, y, xx, yy, xy = np.moveaxis(sums, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (n * xy - x * y) / np.sqrt((n * xx - x * x) * (n * yy - y * y))


def _resampled(own: pl.DataFrame, days: np.ndarray, counts: np.ndarray):
    """Spearman correlation of one asset and its day-block resamples.

    Ranks are taken once on the full sample; a resample reweights the days.
    """
    x, y = (rankdata(own[c].to_numpy()) for c in ("x", "y"))
    x, y = (x - x.mean()) / len(x), (y - y.mean()) / len(y)
    terms = np.column_stack([np.ones(len(x)), x, y, x * x, y * y, x * y])
    daily = np.zeros((len(days), terms.shape[1]))
    np.add.at(daily, np.searchsorted(days, day_of(own["ts_ms"])), terms)
    return float(_rank_correlation(terms.sum(axis=0))), _rank_correlation(counts @ daily)


def h2_table(
    events: pl.DataFrame, n_resamples: int, confidence: float, seed: int
) -> tuple[pl.DataFrame, Interval]:
    """Rank correlation of each measure with each outcome, per asset and averaged.

    Returns:
        One row per measure, outcome and asset (the average over assets, weighted by
        events, has symbol "ALL"), with the median outcome in the lowest and highest fifth
        of the measure within the asset; and the interval H2 is judged on.
    """
    days = np.unique(day_of(events["ts_ms"]))
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=n_resamples)
    rows, deciding = [], None
    for measure, x in MEASURES.items():
        for outcome, y in OUTCOMES.items():
            used = events.select("symbol", "ts_ms", x.alias("x"), y.alias("y")).filter(
                pl.col("x").is_finite() & pl.col("y").is_finite()
            )
            used = used.with_columns(
                ((pl.col("x").rank("ordinal") - 1) * _PARTS // pl.len())
                .over("symbol")
                .alias("part")
            )
            found = []
            for symbol in sorted(used["symbol"].unique()):
                own = used.filter(pl.col("symbol") == symbol)
                found.append((symbol, own, *_resampled(own, days, counts)))
            weights = np.array([own.height for _, own, _, _ in found], dtype=float)
            weights /= weights.sum()
            average = float(weights @ [rho for _, _, rho, _ in found])
            draws = weights @ np.stack([d for *_, d in found])
            for symbol, own, rho, drawn in [(ALL, used, average, draws), *found]:
                interval = interval_from(rho, drawn, confidence)
                if (measure, outcome) == DECIDES and symbol == ALL:
                    deciding = interval
                medians = [
                    own.filter(pl.col("part") == part)["y"].median() for part in (0, _PARTS - 1)
                ]
                rows.append(
                    {
                        "measure": measure,
                        "outcome": outcome,
                        "symbol": symbol,
                        "n_events": own.height,
                        "spearman": rho,
                        "ci_lower": interval.lower,
                        "ci_upper": interval.upper,
                        "median_lowest_fifth": medians[0],
                        "median_highest_fifth": medians[1],
                    }  # fmt: skip
                )
    assert deciding is not None
    return pl.DataFrame(rows), deciding
