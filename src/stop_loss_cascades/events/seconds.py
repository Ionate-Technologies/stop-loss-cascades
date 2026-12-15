"""Contiguous 1-second arrays for the event study (PRD Stage 2).

The event study works on runs of consecutive days of the 1-second table held as
NumPy arrays, so a moment is an array index and a look-back or horizon is a slice. A
day that is missing or excluded by the quality checks is filled with NaN and marked
invalid, which keeps the index arithmetic exact across holes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from stop_loss_cascades.data.parquet import day_start_ms

SECONDS_PER_DAY = 86_400
SECOND_MS = 1_000

_FLOAT_COLUMNS = (
    "buy_volume",
    "sell_volume",
    "buy_notional",
    "sell_notional",
    "last_price",
    "high_price",
    "low_price",
    "open_interest",
    "funding_rate",
)


@dataclass(frozen=True)
class SecondsChunk:
    """Consecutive days of the 1-second table as arrays of equal length."""

    symbol: str
    first_day: date
    n_days: int
    buy_volume: np.ndarray
    sell_volume: np.ndarray
    buy_notional: np.ndarray
    sell_notional: np.ndarray
    last_price: np.ndarray
    high_price: np.ndarray
    """NaN in a second with no trade."""
    low_price: np.ndarray
    open_interest: np.ndarray
    funding_rate: np.ndarray
    valid: np.ndarray
    """False on every second of a missing or excluded day."""

    @property
    def t0_ms(self) -> int:
        return day_start_ms(self.first_day)

    @property
    def size(self) -> int:
        return self.n_days * SECONDS_PER_DAY

    def index_of(self, ts_ms: int) -> int:
        """Array index of the second containing ``ts_ms`` (may fall outside the chunk)."""
        return (ts_ms - self.t0_ms) // SECOND_MS

    def ts_of(self, index: int) -> int:
        return self.t0_ms + int(index) * SECOND_MS

    def day_slice(self, day: date) -> slice:
        start = (day - self.first_day).days * SECONDS_PER_DAY
        return slice(start, start + SECONDS_PER_DAY)

    def days(self) -> list[date]:
        return [self.first_day + timedelta(days=n) for n in range(self.n_days)]


def chunk_from_days(
    symbol: str, first_day: date, frames: list[pl.DataFrame | None]
) -> SecondsChunk:
    """Build a chunk from one 1-second frame per consecutive day (None = unusable day)."""
    n = len(frames) * SECONDS_PER_DAY
    arrays = {name: np.full(n, np.nan) for name in _FLOAT_COLUMNS}
    valid = np.zeros(n, dtype=bool)
    for position, frame in enumerate(frames):
        if frame is None:
            continue
        if frame.height != SECONDS_PER_DAY:
            raise ValueError(f"{symbol}: a 1-second day must have {SECONDS_PER_DAY} rows")
        where = slice(position * SECONDS_PER_DAY, (position + 1) * SECONDS_PER_DAY)
        for name in _FLOAT_COLUMNS:
            arrays[name][where] = frame[name].cast(pl.Float64).to_numpy()
        valid[where] = True
    return SecondsChunk(
        symbol=symbol, first_day=first_day, n_days=len(frames), valid=valid, **arrays
    )


def trailing_max(values: np.ndarray, window: int) -> np.ndarray:
    """Maximum over the ``window`` elements ending at each index, NaN ignored."""
    filled = np.where(np.isnan(values), -np.inf, values)
    origin = window - 1 - window // 2
    return maximum_filter1d(filled, size=window, origin=origin, mode="constant", cval=-np.inf)


def trailing_min(values: np.ndarray, window: int) -> np.ndarray:
    """Minimum over the ``window`` elements ending at each index, NaN ignored."""
    filled = np.where(np.isnan(values), np.inf, values)
    origin = window - 1 - window // 2
    return minimum_filter1d(filled, size=window, origin=origin, mode="constant", cval=np.inf)


def forward_max(values: np.ndarray, window: int) -> np.ndarray:
    """Maximum over the ``window`` elements starting at each index, NaN ignored."""
    filled = np.where(np.isnan(values), -np.inf, values)
    return maximum_filter1d(
        filled, size=window, origin=-(window // 2), mode="constant", cval=-np.inf
    )


def forward_min(values: np.ndarray, window: int) -> np.ndarray:
    """Minimum over the ``window`` elements starting at each index, NaN ignored."""
    filled = np.where(np.isnan(values), np.inf, values)
    return minimum_filter1d(
        filled, size=window, origin=-(window // 2), mode="constant", cval=np.inf
    )


def invalid_count_prefix(valid: np.ndarray) -> np.ndarray:
    """Prefix sums of invalid seconds; ``p[b] - p[a]`` counts them in ``[a, b)``."""
    return np.concatenate(([0], np.cumsum(~valid)))


def window_is_valid(prefix: np.ndarray, start: np.ndarray | int, stop: np.ndarray | int):
    """True where ``[start, stop)`` lies inside the chunk and holds only valid seconds."""
    start = np.asarray(start)
    stop = np.asarray(stop)
    inside = (start >= 0) & (stop <= len(prefix) - 1)
    lo = np.clip(start, 0, len(prefix) - 1)
    hi = np.clip(stop, 0, len(prefix) - 1)
    return inside & ((prefix[hi] - prefix[lo]) == 0)
