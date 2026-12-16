"""Memory-mapped episodes for the RL environment (PRD Stage 4).

The cache holds the exact trades of every episode, not a resampled version, so the
environment fills orders with the same code as the Stage 3 engine. Market features are
precomputed for each of the 241 step times. Built by `rl.episode_build`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.engine import NO_FUNDING, Funding
from stop_loss_cascades.backtest.tape import Tape
from stop_loss_cascades.features.build import MARKET_FIELDS

STEP_SECONDS = 15
EPISODE_STEPS = 240
EPISODE_MS = EPISODE_STEPS * STEP_SECONDS * 1_000
STEP_TIMES_MS = np.arange(EPISODE_STEPS + 1) * STEP_SECONDS * 1_000
"""Step times after the break, the end of the episode included."""

EVENTS_FILE = "events.parquet"
MARKET_FILE = "market.f32"
FUNDING_FILE = "funding.parquet"
TAPE_FILES: dict[str, tuple[str, type]] = {
    "ts_ms": ("tape_ts_ms.i64", np.int64),
    "price": ("tape_price.f64", np.float64),
    "qty": ("tape_qty.f32", np.float32),
    "is_buyer_maker": ("tape_is_sell.bool", np.bool_),
}


@dataclass(frozen=True)
class Episode:
    """Everything the environment needs to play one break event."""

    symbol: str
    break_ms: int
    down: bool
    level_price: float
    sigma_bps: float
    adv_quantity: float
    market: np.ndarray
    """Market features per step time, shape (241, 21)."""
    lookahead_distance: np.ndarray
    """``distance_from_level`` as the lookahead_levels flaw shows it."""
    tape: Tape
    funding: Funding = NO_FUNDING
    """Settlements of the asset during the episode."""


@dataclass(frozen=True)
class EpisodeCache:
    """Episodes by position; a subset shares the same mapped files."""

    events: pl.DataFrame
    market: np.ndarray
    tape: tuple[np.ndarray, ...]
    rows: np.ndarray
    """Position of each event of this cache in the mapped files."""
    funding: dict[str, Funding]

    @classmethod
    def open(cls, folder: Path) -> EpisodeCache:
        events = pl.read_parquet(folder / EVENTS_FILE)
        shape = (events.height, EPISODE_STEPS + 1, len(MARKET_FIELDS) + 1)
        market = np.memmap(folder / MARKET_FILE, dtype=np.float32, mode="r", shape=shape)
        tape = tuple(
            np.memmap(folder / file, dtype=dtype, mode="r") for file, dtype in TAPE_FILES.values()
        )
        table = pl.read_parquet(folder / FUNDING_FILE)
        funding = {
            symbol: Funding(own["ts_ms"].to_numpy(), own["rate"].to_numpy())
            for (symbol,), own in table.group_by("symbol", maintain_order=True)
        }
        return cls(events, market, tape, np.arange(events.height), funding)

    def __len__(self) -> int:
        return self.events.height

    def subset(self, keep: np.ndarray) -> EpisodeCache:
        """The events where ``keep`` is true."""
        keep = np.asarray(keep, dtype=bool)
        events = self.events.filter(keep)
        return EpisodeCache(events, self.market, self.tape, self.rows[keep], self.funding)

    @cached_property
    def _columns(self) -> dict[str, list]:
        names = (
            "symbol", "break_ms", "direction", "level_price", "sigma_bps",
            "adv_quantity", "tape_from", "tape_to", "end_ms",
        )  # fmt: skip
        return {name: self.events[name].to_list() for name in names}

    @cached_property
    def _groups(self) -> list[list[np.ndarray]]:
        """Event positions per asset, then per level type."""
        table = self.events.with_row_index("at").explode("level_types")
        return [
            [kind["at"].to_numpy() for _, kind in own.group_by("level_types", maintain_order=True)]
            for _, own in table.group_by("symbol", maintain_order=True)
        ]

    def sample(self, rng: np.random.Generator) -> int:
        """An event drawn uniformly over assets, then level types, then events."""
        if not len(self):
            raise ValueError("the cache has no events to sample")
        kinds = self._groups[rng.integers(len(self._groups))]
        events = kinds[rng.integers(len(kinds))]
        return int(events[rng.integers(len(events))])

    def episode(self, index: int) -> Episode:
        own = {name: values[index] for name, values in self._columns.items()}
        market = np.asarray(self.market[self.rows[index]])
        part = slice(own["tape_from"], own["tape_to"])
        ts_ms, price, quantity, is_sell = (np.asarray(column[part]) for column in self.tape)
        paid = self.funding.get(own["symbol"], NO_FUNDING)
        due = slice(*np.searchsorted(paid.ts_ms, (own["break_ms"], own["end_ms"])))
        return Episode(
            own["symbol"],
            own["break_ms"],
            own["direction"] == "down",
            own["level_price"],
            own["sigma_bps"],
            own["adv_quantity"],
            market[:, :-1],
            market[:, -1],
            Tape(ts_ms, price, quantity, is_sell),
            Funding(paid.ts_ms[due], paid.rate[due]),
        )
