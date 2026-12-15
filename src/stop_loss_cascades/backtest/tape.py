"""Trade tape held as arrays (PRD Stage 3).

A `Tape` is a run of aggregated trades in time order. Cumulative volume per aggressor
side is built once, so walking an order through the tape is two binary searches however
many trades it spans.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import polars as pl

BAR_MS = 60_000

_ALIASES = {"transact_time": "ts_ms", "quantity": "qty"}
"""Raw aggTrades column names, mapped to the names of the processed trades."""


@dataclass(frozen=True)
class SideTape:
    """Trades of one aggressor side, with running totals (a leading zero each)."""

    ts_ms: np.ndarray
    price: np.ndarray
    cum_quantity: np.ndarray
    cum_notional: np.ndarray


@dataclass(frozen=True)
class Tape:
    """Trades in time order."""

    ts_ms: np.ndarray
    price: np.ndarray
    quantity: np.ndarray
    is_sell: np.ndarray
    """True for an aggressive sell (the buyer was the maker)."""

    @classmethod
    def from_frame(cls, trades: pl.DataFrame) -> Tape:
        """Build a tape from processed trades or raw aggTrades rows."""
        trades = trades.rename({k: v for k, v in _ALIASES.items() if k in trades.columns})
        ts_ms = trades["ts_ms"].to_numpy()
        arrays = (
            ts_ms,
            trades["price"].to_numpy(),
            trades["qty"].to_numpy(),
            trades["is_buyer_maker"].to_numpy(),
        )
        if not (np.isfinite(arrays[1]).all() and np.isfinite(arrays[2]).all()):
            raise ValueError("a trade has a price or quantity that is not finite")
        if len(ts_ms) > 1 and (np.diff(ts_ms) < 0).any():
            order = np.argsort(ts_ms, kind="stable")  # same-millisecond trades keep their order
            arrays = tuple(a[order] for a in arrays)
        return cls(*arrays)

    @staticmethod
    def join(tapes: Sequence[Tape]) -> Tape:
        """Join tapes that follow one another in time."""
        if len(tapes) == 1:
            return tapes[0]
        return Tape(
            np.concatenate([t.ts_ms for t in tapes]),
            np.concatenate([t.price for t in tapes]),
            np.concatenate([t.quantity for t in tapes]),
            np.concatenate([t.is_sell for t in tapes]),
        )

    @property
    def size(self) -> int:
        return len(self.ts_ms)

    def between(self, start_ms: int, end_ms: int) -> Tape:
        """Trades with ``start_ms <= ts < end_ms``."""
        lo, hi = np.searchsorted(self.ts_ms, (start_ms, end_ms), side="left")
        part = slice(int(lo), int(hi))
        return Tape(self.ts_ms[part], self.price[part], self.quantity[part], self.is_sell[part])

    def _side(self, sells: bool) -> SideTape:
        pick = self.is_sell if sells else ~self.is_sell
        price, quantity = self.price[pick], self.quantity[pick]
        return SideTape(
            self.ts_ms[pick],
            price,
            np.concatenate(([0.0], np.cumsum(quantity))),
            np.concatenate(([0.0], np.cumsum(price * quantity))),
        )

    @cached_property
    def sells(self) -> SideTape:
        return self._side(True)

    @cached_property
    def buys(self) -> SideTape:
        return self._side(False)

    def price_at(self, ts_ms: int) -> float:
        """Last trade price at or before ``ts_ms``; the first price if there is none."""
        if self.size == 0:
            return float("nan")
        index = int(np.searchsorted(self.ts_ms, ts_ms, side="right")) - 1
        return float(self.price[max(index, 0)])

    def bar_close(self, ts_ms: int) -> float:
        """Close of the 1-minute bar containing ``ts_ms``."""
        end = (ts_ms // BAR_MS + 1) * BAR_MS
        return self.price_at(end - 1)
