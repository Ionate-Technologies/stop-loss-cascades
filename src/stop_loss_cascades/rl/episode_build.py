"""Build the episodes of the RL environment, one symbol-month at a time (PRD Stage 4).

Two datasets are written per month. ``episodes`` has one row per break event with its
market features at each of the 241 step times. ``episode_tape`` holds the trades from each
break to the last moment an order of that episode can fill; episodes that overlap share
their trades. `write_cache` joins the months into flat files that training processes map
into memory, so sixteen of them share one copy.

Days that are missing, excluded or past the last allowed day are never opened.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.build import DayTapes
from stop_loss_cascades.backtest.costs import CostParams
from stop_loss_cascades.backtest.levels import lookahead_day_levels
from stop_loss_cascades.backtest.rule import break_time
from stop_loss_cascades.backtest.tape import BAR_MS
from stop_loss_cascades.data import parquet, pipeline
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.data.pipeline import Store
from stop_loss_cascades.events.build import load_chunk
from stop_loss_cascades.features.build import (
    MARKET_FIELDS,
    BreakContext,
    SecondsTable,
    distance_from_level,
    market_features,
)
from stop_loss_cascades.levels.types import LevelType
from stop_loss_cascades.rl.episode_cache import (
    EPISODE_MS,
    EVENTS_FILE,
    FUNDING_FILE,
    MARKET_FILE,
    STEP_TIMES_MS,
    TAPE_FILES,
)

EPISODES = "episodes"
TAPE = "episode_tape"
LOOKBACK_MS = 3_600_000
_AHEAD = 3
_FUNDING_SCHEMA = {"symbol": pl.String, "ts_ms": pl.Int64, "rate": pl.Float64}


def tape_end(break_ms: int, costs: CostParams) -> int:
    """First moment after which nothing in the episode can fill, under any flaw."""
    return break_ms + EPISODE_MS + costs.latency_ms + costs.fill_window_ms + BAR_MS


def _day_extremes(klines: pl.DataFrame, symbol: str) -> dict[tuple[int, str], float]:
    table = lookahead_day_levels(klines, symbol)
    keys = table.select("available_from", "side", "price").iter_rows()
    return {(start, side): price for start, side, price in keys}


def build_episodes_month(
    store: Store,
    symbol: str,
    month: date,
    *,
    buffer: float,
    costs: CostParams,
    klines: pl.DataFrame,
    unusable: set[date],
    last_allowed: date,
    commit: str,
    force: bool = False,
) -> str:
    """Build the episodes and their trades for one symbol-month.

    Returns:
        ``built``, ``skipped`` (already built) or ``empty`` (no events in the month).
    """
    market = Market.USD_M
    label = f"month={pipeline.month_label(month)}"
    part = pipeline.manifest_part(store, market, EPISODES, symbol, month)
    if store.exists(part) and not force:
        return "skipped"
    source = pipeline.processed_dir(store, market, "events", symbol) / label / "part.parquet"
    had = source.exists()
    local = store.fetch(source)
    if local is None:
        return "empty"
    events = pl.read_parquet(local).sort("ts_ms", "event_id")
    if not had:
        store.discard(local)
    if events.is_empty():
        return "empty"

    extremes = _day_extremes(klines, symbol)
    days = [parquet.day_of(ts) for ts in events["ts_ms"]]
    ahead = sorted(set(days))
    closed_days = unusable | {d for d in _following(days) if d > last_allowed}
    rows: list[dict[str, object]] = []
    market_rows: list[np.ndarray] = []
    tapes_out: list[pl.DataFrame] = []
    written_to = 0
    seconds_day, seconds = None, None
    with DayTapes(store, symbol, unusable, last_allowed) as tapes:
        for event, day in zip(events.iter_rows(named=True), days, strict=True):
            tapes.forget_before(day - timedelta(days=1))
            for upcoming in ahead[ahead.index(day) :][:_AHEAD]:
                tapes.prepare(upcoming)
            if day != seconds_day:
                span = [day - timedelta(days=1), day, day + timedelta(days=1)]
                seconds = SecondsTable.from_chunk(
                    load_chunk(store, market, symbol, span, closed_days)
                )
                seconds_day = day
            second, down = event["ts_ms"], event["direction"] == "down"
            level = event["level_price"]
            longest = second + 1_000 + tape_end(0, costs)
            tape = tapes.window(second - LOOKBACK_MS, longest)
            if tape is None:
                raise ValueError(f"{symbol}: no trades for an event on {day}")
            break_ms = break_time(tape, second, level, down=down, buffer=buffer)
            times = break_ms + STEP_TIMES_MS
            context = BreakContext(
                break_ms, down, level, tuple(event["level_types"]),
                event["n_levels_merged"], event["sigma_bps"],
            )  # fmt: skip
            features = market_features(context, tape, seconds, times)
            final = level
            if LevelType.PREV_DAY.value in event["level_types"]:
                side = "low" if down else "high"
                final = extremes.get((parquet.day_start_ms(day), side), level)
            price = tape.price[np.searchsorted(tape.ts_ms, times, side="right") - 1]
            lookahead = distance_from_level(price, final, event["sigma_bps"])
            market_rows.append(np.column_stack([features, lookahead]).astype(np.float32))
            end = tape_end(break_ms, costs)
            rows.append(
                {
                    "event_id": event["event_id"],
                    "symbol": symbol,
                    "ts_ms": second,
                    "break_ms": break_ms,
                    "end_ms": end,
                    "direction": event["direction"],
                    "level_price": level,
                    "lookahead_level": final,
                    "level_types": event["level_types"],
                    "label": event["label"],
                    "sigma_bps": event["sigma_bps"],
                    "adv_quantity": tapes.volume_before(break_ms),
                }
            )
            # from the break second: breaks inside one second need not be in table order
            fresh = tape.between(max(second, written_to), end)
            written_to = max(written_to, end)
            tapes_out.append(
                pl.DataFrame(
                    {
                        "ts_ms": fresh.ts_ms,
                        "price": fresh.price,
                        "qty": fresh.quantity,
                        "is_buyer_maker": fresh.is_sell,
                    }
                )
            )
    width = len(STEP_TIMES_MS) * (len(MARKET_FIELDS) + 1)
    flat = np.stack(market_rows).reshape(len(rows), width)
    table = pl.DataFrame(rows).with_columns(
        pl.Series("market", flat, dtype=pl.Array(pl.Float32, width))
    )
    outputs = []
    for dataset, frame in ((EPISODES, table), (TAPE, pl.concat(tapes_out))):
        path = pipeline.processed_dir(store, market, dataset, symbol) / label / "part.parquet"
        outputs.append(parquet.write_parquet(frame, path))
    pipeline.finish(store, part, outputs, commit)
    return "built"


def _following(days: list[date]) -> set[date]:
    return {d + timedelta(days=1) for d in days}


def write_cache(store: Store, symbols: list[str], folder: Path) -> Path:
    """Join every built month of ``symbols`` into the flat files `EpisodeCache` opens."""
    folder.mkdir(parents=True, exist_ok=True)
    tables: list[pl.DataFrame] = []
    rates = [pl.DataFrame(schema=_FUNDING_SCHEMA)]
    trades = 0
    handles = {name: (folder / file).open("wb") for name, (file, _) in TAPE_FILES.items()}
    market_file = (folder / MARKET_FILE).open("wb")
    try:
        for symbol in symbols:
            funding = pipeline.load_funding(store, symbol)
            if funding is not None:
                rates.append(
                    funding.select(
                        pl.lit(symbol).alias("symbol"),
                        pl.col("funding_time_ms").alias("ts_ms"),
                        pl.col("funding_rate").alias("rate"),
                    ).cast(_FUNDING_SCHEMA)
                )
            root, tape_root = (
                pipeline.processed_dir(store, Market.USD_M, name, symbol)
                for name in (EPISODES, TAPE)
            )
            for path in (p for p in store.list(root) if p.name == "part.parquet"):
                tape_path = tape_root / path.parent.name / path.name
                frames = []
                for source in (path, tape_path):
                    had = source.exists()
                    local = store.fetch(source)
                    if local is None:
                        raise ValueError(f"{source} is missing")
                    frames.append(pl.read_parquet(local))
                    if not had:
                        store.discard(local)
                events, tape = frames
                ts = tape["ts_ms"].to_numpy()
                first, last = (np.searchsorted(ts, events[c]) for c in ("break_ms", "end_ms"))
                tables.append(
                    events.drop("market").with_columns(
                        pl.Series("tape_from", trades + first, dtype=pl.Int64),
                        pl.Series("tape_to", trades + last, dtype=pl.Int64),
                    )
                )
                events["market"].to_numpy().astype(np.float32).tofile(market_file)
                for name, (_, dtype) in TAPE_FILES.items():
                    tape[name].to_numpy().astype(dtype).tofile(handles[name])
                trades += tape.height
    finally:
        market_file.close()
        for handle in handles.values():
            handle.close()
    if not tables:
        raise ValueError("no episodes found; run build-episodes first")
    pl.concat(tables).write_parquet(folder / EVENTS_FILE)
    pl.concat(rates).write_parquet(folder / FUNDING_FILE)
    return folder
