"""Market features at the break and at every later step (PRD Stage 4).

One function computes the 21 market fields of the observation for any list of times, so
the classifier (the break alone) and the RL environment (every 15 seconds) see the same
numbers. A value at time ``t`` uses only trades printed at or before ``t``, 1-second
buckets that had already closed, and open-interest and funding readings stamped at or
before ``t``. At the break that is the breaking print itself, which is stricter than the
plan's cut-off of break time plus 250 ms: the latency stays a delay between deciding and
trading, not extra information.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.tape import Tape
from stop_loss_cascades.events.outcomes import compute_sigma
from stop_loss_cascades.events.seconds import SECOND_MS, SecondsChunk
from stop_loss_cascades.levels.types import LevelType

BPS = 10_000.0
DAY_MS = 86_400_000
HOUR_MS = 3_600_000

LEVEL_FIELDS: tuple[str, ...] = tuple(f"level_{kind.value}" for kind in LevelType)
RETURN_WINDOWS_S: dict[str, int] = {
    "ret_15s": 15,
    "ret_1m": 60,
    "ret_5m": 300,
    "ret_15m": 900,
    "ret_60m": 3_600,
}
MARKET_FIELDS: tuple[str, ...] = (
    *LEVEL_FIELDS,
    "break_direction",
    "distance_from_level",
    "merged_level_count",
    *RETURN_WINDOWS_S,
    "flow_z_peak_10s",
    "flow_z_peak_60s",
    "liquidation_proxy",
    "oi_change",
    "funding_rate",
    "sigma",
    "tod_sin",
    "tod_cos",
)
"""The observation without the agent's own state, in order."""

SIGNED_FIELDS: tuple[str, ...] = ("distance_from_level", *RETURN_WINDOWS_S, "funding_rate")
"""Fields whose sign means up or down, not with or against the break."""

CLIP = 10.0
SIGMA_REFERENCE_BPS = 50.0
BASELINE_S = 86_400
OI_INTERVAL_S = 300


@dataclass(frozen=True)
class BreakContext:
    """What is known about an event the moment it happens."""

    break_ms: int
    down: bool
    level_price: float
    level_types: tuple[str, ...]
    n_levels_merged: int
    sigma_bps: float


@dataclass(frozen=True)
class SecondsTable:
    """Running totals of the 1-second table, for the 24-hour flow baseline."""

    t0_ms: int
    count: np.ndarray
    """Usable seconds before each index (leading zero, like the other totals)."""
    total: dict[bool, np.ndarray]
    """Volume before each index; key True for aggressive sells."""
    squares: dict[bool, np.ndarray]
    open_interest: np.ndarray
    funding_rate: np.ndarray

    @classmethod
    def build(
        cls, t0_ms: int, valid: np.ndarray, buy: np.ndarray, sell: np.ndarray, oi, funding
    ) -> SecondsTable:
        def running(values: np.ndarray) -> np.ndarray:
            return np.concatenate(([0.0], np.cumsum(np.where(valid, values, 0.0))))

        volume = {True: np.nan_to_num(sell), False: np.nan_to_num(buy)}
        return cls(
            t0_ms,
            running(np.ones(len(valid))),
            {side: running(v) for side, v in volume.items()},
            {side: running(v * v) for side, v in volume.items()},
            np.asarray(oi, dtype=float),
            np.asarray(funding, dtype=float),
        )

    @classmethod
    def from_chunk(cls, chunk: SecondsChunk) -> SecondsTable:
        return cls.build(
            chunk.t0_ms, chunk.valid, chunk.buy_volume, chunk.sell_volume,
            chunk.open_interest, chunk.funding_rate,
        )  # fmt: skip

    @classmethod
    def from_frame(cls, table: pl.DataFrame) -> SecondsTable:
        """From consecutive rows of the 1-second table."""
        ts = table["ts_ms"].to_numpy()
        if (np.diff(ts) != SECOND_MS).any():
            raise ValueError("the 1-second table has a hole")
        names = ("buy_volume", "sell_volume", "open_interest", "funding_rate")
        columns = [table[name].cast(pl.Float64).to_numpy() for name in names]
        return cls.build(int(ts[0]), np.ones(len(ts), dtype=bool), *columns)

    def baseline(self, sells: bool, times_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of one side's 1-second volume in the 24 hours before.

        Only seconds that had closed by each time count. Unusable days are skipped.
        """
        end = np.clip((times_ms - self.t0_ms) // SECOND_MS, 0, len(self.count) - 1)
        start = np.clip(end - BASELINE_S, 0, None)
        n = np.maximum(self.count[end] - self.count[start], 1.0)
        mean = (self.total[sells][end] - self.total[sells][start]) / n
        square = (self.squares[sells][end] - self.squares[sells][start]) / n
        return mean, np.sqrt(np.maximum(square - mean * mean, 0.0))

    def reading(self, values: np.ndarray, times_ms: np.ndarray, lag_s: int = 0) -> np.ndarray:
        """A carried-forward column as it stood at each time, ``lag_s`` seconds earlier."""
        index = (times_ms - self.t0_ms) // SECOND_MS - lag_s
        out = np.full(len(index), np.nan)
        inside = (index >= 0) & (index < len(values))
        out[inside] = values[index[inside]]
        return out


def _flow_peaks(
    tape: Tape, seconds: SecondsTable, sells: bool, times_ms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Peak z-score of one side's volume over the 10 and 60 one-second buckets before."""
    side = tape.sells if sells else tape.buys
    edges = times_ms[:, None] + np.arange(-60, 1) * SECOND_MS
    volume = np.diff(side.cum_quantity[np.searchsorted(side.ts_ms, edges, side="right")], axis=1)
    mean, spread = seconds.baseline(sells, times_ms)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (volume - mean[:, None]) / spread[:, None]
    z[spread <= 0] = 0.0
    return z[:, -10:].max(axis=1), z.max(axis=1)


def distance_from_level(price: np.ndarray, level: float, sigma_bps: float) -> np.ndarray:
    """Distance of price from a level in sigma, positive above it."""
    return np.clip((price / level - 1.0) * BPS / sigma_bps, -CLIP, CLIP)


def market_features(
    event: BreakContext, tape: Tape, seconds: SecondsTable, times_ms: np.ndarray
) -> np.ndarray:
    """The market fields at each time, one row per time in `MARKET_FIELDS` order.

    Args:
        event: The break.
        tape: Trades from an hour before the first time.
        seconds: 1-second totals from 24 hours before the first time.
        times_ms: Decision times, UTC ms.

    Returns:
        Array of shape ``(len(times_ms), 21)``. Returns are divided by sigma scaled to
        their window, flow z-scores are on a log scale, open interest is in percent,
        funding in bps, sigma is the log of its ratio to 50 bps. All clipped to +-10.
    """
    times_ms = np.asarray(times_ms, dtype=np.int64)
    n = len(times_ms)

    def price_at(at: np.ndarray) -> np.ndarray:
        index = np.searchsorted(tape.ts_ms, at, side="right") - 1
        return tape.price[np.clip(index, 0, None)]

    price = price_at(times_ms)
    columns: dict[str, np.ndarray] = {
        name: np.full(n, float(name.removeprefix("level_") in event.level_types))
        for name in LEVEL_FIELDS
    }
    columns["break_direction"] = np.full(n, -1.0 if event.down else 1.0)
    columns["distance_from_level"] = distance_from_level(price, event.level_price, event.sigma_bps)
    columns["merged_level_count"] = np.full(n, float(event.n_levels_merged))
    for name, window_s in RETURN_WINDOWS_S.items():
        change = np.log(price / price_at(times_ms - window_s * SECOND_MS)) * BPS
        columns[name] = change / (event.sigma_bps * np.sqrt(window_s / 3_600))

    peak_10, peak_60 = _flow_peaks(tape, seconds, event.down, times_ms)
    now = seconds.reading(seconds.open_interest, times_ms)
    with np.errstate(invalid="ignore", divide="ignore"):
        change = now / seconds.reading(seconds.open_interest, times_ms, OI_INTERVAL_S) - 1.0
    change = np.where(np.isfinite(change), change, 0.0)
    columns["flow_z_peak_10s"] = np.log1p(np.maximum(peak_10, 0.0))
    columns["flow_z_peak_60s"] = np.log1p(np.maximum(peak_60, 0.0))
    columns["liquidation_proxy"] = np.where(change < 0, columns["flow_z_peak_60s"], 0.0)
    columns["oi_change"] = change * 100
    columns["funding_rate"] = np.nan_to_num(seconds.reading(seconds.funding_rate, times_ms)) * BPS
    columns["sigma"] = np.full(n, np.log(event.sigma_bps / SIGMA_REFERENCE_BPS))
    angle = 2 * np.pi * (times_ms % DAY_MS) / DAY_MS
    columns["tod_sin"], columns["tod_cos"] = np.sin(angle), np.cos(angle)
    return np.clip(np.column_stack([columns[name] for name in MARKET_FIELDS]), -CLIP, CLIP)


def build_event_features(
    event: Mapping[str, Any], trades: pl.DataFrame, one_second: pl.DataFrame
) -> dict[str, float]:
    """The market fields of one event at its break, from frames.

    Args:
        event: Event row with ``break_ts_ms``, ``direction``, ``level_price`` and
            ``level_types``; ``n_levels_merged`` and ``sigma_bps`` are used if present.
        trades: Processed trades around the break.
        one_second: 1-second table around the break, without holes.

    Returns:
        Feature name to value, identical whether or not later data is present.
    """
    break_ms = int(event["break_ts_ms"])
    sigma = event.get("sigma_bps")
    if sigma is None:
        closed = one_second.filter(pl.col("ts_ms") < break_ms // SECOND_MS * SECOND_MS)
        minutes = closed["last_price"].to_numpy()[::-1][:3_601:60][::-1]
        sigma = compute_sigma(np.diff(np.log(minutes)))
    context = BreakContext(
        break_ms,
        event["direction"] == "down",
        float(event["level_price"]),
        tuple(event["level_types"]),
        int(event.get("n_levels_merged", len(event["level_types"]))),
        float(sigma),
    )
    row = market_features(
        context,
        Tape.from_frame(trades),
        SecondsTable.from_frame(one_second),
        np.array([break_ms]),
    )[0]
    return dict(zip(MARKET_FIELDS, row.tolist(), strict=True))
