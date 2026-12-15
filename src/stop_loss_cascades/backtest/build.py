"""Replay the fixed rule over the event table, one symbol-month at a time (PRD Stage 3).

Reads the Stage 2 events and the daily trade files. Days that are missing, excluded by
the quality checks or past the last allowed day are never opened, so the locked holdout
stays unread.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.costs import MarketState
from stop_loss_cascades.backtest.engine import NO_FUNDING, BacktestEngine, Funding
from stop_loss_cascades.backtest.reconcile import Step, run_step
from stop_loss_cascades.backtest.rule import Scenario, break_time, run_rule
from stop_loss_cascades.backtest.tape import BAR_MS, Tape
from stop_loss_cascades.data import parquet, pipeline
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.data.pipeline import Store

DATASET = "rule_trades"
_COLUMNS = ["ts_ms", "price", "qty", "is_buyer_maker"]
_READ_AHEAD = 3


class DayTapes:
    """Daily tapes of one symbol, read ahead in the background in date order."""

    def __init__(self, store: Store, symbol: str, unusable: set[date], last_allowed: date) -> None:
        self._store = store
        self._folder = pipeline.processed_dir(store, Market.USD_M, "trades", symbol)
        self._unusable = unusable
        self._last_allowed = last_allowed
        self._pool = ThreadPoolExecutor(_READ_AHEAD)
        self._loaded: dict[date, Future[tuple[Tape, np.ndarray] | None]] = {}

    def __enter__(self) -> DayTapes:
        return self

    def __exit__(self, *exc: object) -> None:
        self._pool.shutdown(cancel_futures=True)

    def _read(self, day: date) -> tuple[Tape, np.ndarray] | None:
        if day in self._unusable or day > self._last_allowed:
            return None
        path = self._folder / f"date={day.isoformat()}" / "part.parquet"
        had = path.exists()
        local = self._store.fetch(path)
        if local is None:
            return None
        tape = Tape.from_frame(pl.read_parquet(local, columns=_COLUMNS))
        if not had:
            self._store.discard(local)
        return tape, np.concatenate(([0.0], np.cumsum(tape.quantity)))

    def prepare(self, day: date) -> None:
        """Start reading ``day`` if it is not already in memory."""
        if day not in self._loaded:
            self._loaded[day] = self._pool.submit(self._read, day)

    def forget_before(self, day: date) -> None:
        for old in [d for d in self._loaded if d < day]:
            del self._loaded[old]

    def get(self, day: date) -> tuple[Tape, np.ndarray] | None:
        self.prepare(day)
        return self._loaded[day].result()

    def window(self, start_ms: int, end_ms: int) -> Tape | None:
        """Trades in ``[start_ms, end_ms)``; None if the first day is unusable."""
        day, last = parquet.day_of(start_ms), parquet.day_of(end_ms - 1)
        parts = []
        while day <= last:
            loaded = self.get(day)
            if loaded is not None:
                parts.append(loaded[0].between(start_ms, end_ms))
            elif not parts:
                return None
            day += timedelta(days=1)
        return Tape.join(parts)

    def volume_before(self, ts_ms: int) -> float:
        """Volume traded in the 24 hours before ``ts_ms``; unusable days count as zero."""
        total = 0.0
        for at in (ts_ms - parquet.DAY_MS, ts_ms):
            loaded = self.get(parquet.day_of(at))
            if loaded is None:
                continue
            tape, running = loaded
            cut = running[np.searchsorted(tape.ts_ms, at, side="left")]
            total += cut if at == ts_ms else running[-1] - cut
        return float(total)


def build_rule_month(
    store: Store,
    symbol: str,
    month: date,
    scenarios: list[Scenario],
    retracement: float,
    *,
    buffer: float,
    horizon_ms: int,
    funding: pl.DataFrame | None,
    unusable: set[date],
    last_allowed: date,
    commit: str,
    force: bool = False,
) -> str:
    """Run every scenario, and the steps back to Stage 2, on every event of a symbol-month.

    The first scenario must be the hardened one; its costs are used for the steps.

    Returns:
        ``built``, ``skipped`` (already built) or ``empty`` (no events in the month).
    """
    market = Market.USD_M
    label = pipeline.month_label(month)
    part = pipeline.manifest_part(store, market, DATASET, symbol, month)
    if store.exists(part) and not force:
        return "skipped"
    source = pipeline.processed_dir(store, market, "events", symbol) / f"month={label}"
    source = source / "part.parquet"
    had = source.exists()
    local = store.fetch(source)
    if local is None:
        return "empty"
    events = pl.read_parquet(local).sort("ts_ms")
    if not had:
        store.discard(local)
    if events.is_empty():
        return "empty"

    paid = NO_FUNDING
    if funding is not None and not funding.is_empty():
        paid = Funding(funding["funding_time_ms"].to_numpy(), funding["funding_rate"].to_numpy())
    engines = {s.name: BacktestEngine(s.costs, s.flaws) for s in scenarios}
    longest = max(2 * (s.costs.latency_ms + s.costs.fill_window_ms) for s in scenarios)

    rows: list[dict[str, object]] = []
    days = [parquet.day_of(ts) for ts in events["ts_ms"]]
    ahead = sorted(set(days))
    with DayTapes(store, symbol, unusable, last_allowed) as tapes:
        for event, day in zip(events.iter_rows(named=True), days, strict=True):
            tapes.forget_before(day - timedelta(days=1))
            tapes.prepare(day - timedelta(days=1))
            for upcoming in ahead[ahead.index(day) :][:_READ_AHEAD]:
                tapes.prepare(upcoming)
            second = event["ts_ms"]
            tape = tapes.window(second, second + 1_000 + horizon_ms + longest + BAR_MS)
            if tape is None:
                raise ValueError(f"{symbol}: no trades for an event on {day}")
            down, level = event["direction"] == "down", event["level_price"]
            break_ms = break_time(tape, second, level, down=down, buffer=buffer)
            state = MarketState(
                sigma_daily=event["sigma_bps"] / 10_000 * np.sqrt(24.0),
                adv_quantity=tapes.volume_before(break_ms),
            )
            common = {
                "down": down, "retracement": retracement, "market": state,
                "funding": paid, "horizon_ms": horizon_ms,
            }  # fmt: skip
            done = {
                name: run_rule(engine, symbol, tape, break_ms, level, **common)
                for name, engine in engines.items()
            }
            for step in Step:
                done[step.value] = run_step(
                    step, scenarios[0].costs, symbol, tape, second, level, **common
                )
            for name, trade in done.items():
                if trade is None:
                    continue
                result = trade.result
                entry, cover = result.fills
                bps = 10_000 / result.capital_usd
                rows.append(
                    {
                        "event_id": event["event_id"],
                        "symbol": symbol,
                        "ts_ms": second,
                        "direction": event["direction"],
                        "scenario": name,
                        "break_ts_ms": break_ms,
                        "entry_ts_ms": entry.ts_ms,
                        "exit_ts_ms": cover.ts_ms,
                        "entry_price": entry.price,
                        "exit_price": cover.price,
                        "filled_share": trade.filled_share,
                        "gross_bps": result.gross_usd * bps,
                        "fee_bps": result.fee_usd * bps,
                        "impact_bps": result.impact_usd * bps,
                        "funding_bps": result.funding_usd * bps,
                        "net_bps": result.net_return_bps,
                    }
                )
    out = pipeline.processed_dir(store, market, DATASET, symbol) / f"month={label}"
    out = parquet.write_parquet(pl.DataFrame(rows), out / "part.parquet")
    pipeline.finish(store, part, [out], commit)
    return "built"
