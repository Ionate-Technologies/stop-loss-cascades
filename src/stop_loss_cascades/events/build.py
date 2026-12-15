"""Stage 2 build steps: the event table, control candidates and proxy windows.

One step per symbol-month, reading the 1-second table. Each month is loaded with a
day of padding on either side: the day before supplies the 60-minute look-back, the
24-hour volume baseline and the cooldown across midnight; the day after supplies the
240-minute horizon. Days that are missing, excluded by the quality checks or outside
the allowed period are loaded as invalid, and any event or control whose window
touches one is dropped. The locked holdout is never read: padding stops at the last
allowed day.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.data import parquet, pipeline
from stop_loss_cascades.data.download import Dataset, Frequency, Market, archive_url, raw_path
from stop_loss_cascades.data.pipeline import PROCESSED, RAW, Store
from stop_loss_cascades.events import fixed_rule, outcomes
from stop_loss_cascades.events.controls import build_candidates
from stop_loss_cascades.events.detect import detect_events
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.events.seconds import SecondsChunk, chunk_from_days
from stop_loss_cascades.proxy import liquidation

RULE_KEYS: dict[str, float] = {"hold": fixed_rule.HOLD}


def rule_key(retracement: float) -> str:
    """Column suffix for a retracement setting, e.g. ``r50`` for 0.5."""
    if retracement == fixed_rule.HOLD:
        return "hold"
    return f"r{round(retracement * 100):d}"


def load_chunk(
    store: Store, market: Market, symbol: str, days: list[date], unusable: set[date]
) -> SecondsChunk:
    """Load consecutive days of the 1-second table; unusable or absent days are invalid."""
    folder = pipeline.processed_dir(store, market, "one_second", symbol)
    frames: list[pl.DataFrame | None] = []
    for day in days:
        if day in unusable:
            frames.append(None)
            continue
        path = folder / f"date={day.isoformat()}" / "part.parquet"
        had = path.exists()
        local = store.fetch(path)
        if local is None:
            frames.append(None)
            continue
        frames.append(pl.read_parquet(local))
        if not had:
            store.discard(local)
    return chunk_from_days(symbol, days[0], frames)


def month_days(month: date, first_allowed: date, last_allowed: date) -> list[date]:
    """Days of ``month`` inside ``[first_allowed, last_allowed]``."""
    return [d for d in pipeline.days_in_month(month) if first_allowed <= d <= last_allowed]


def padded(days: list[date], last_allowed: date) -> list[date]:
    """``days`` with one day before and (if allowed) one day after."""
    out = [days[0] - timedelta(days=1), *days]
    if days[-1] + timedelta(days=1) <= last_allowed:
        out.append(days[-1] + timedelta(days=1))
    return out


def describe_events(
    chunk: SecondsChunk,
    events: pl.DataFrame,
    params: EventParams,
    extremes: outcomes.ForwardExtremes,
    funding: pl.DataFrame | None,
) -> pl.DataFrame:
    """Add sigma, outcomes, labels, the proxy and the fixed-rule trade to raw events.

    Events whose look-back or primary horizon touches invalid data, or whose sigma is
    not a positive number, are dropped.
    """
    if events.is_empty():
        return events.drop("index")
    index = events["index"].to_numpy()
    down = outcomes.is_down(events["direction"].to_list())
    level = events["level_price"].to_numpy()
    entry = np.where(down, level * (1 - params.break_buffer), level * (1 + params.break_buffer))

    sigma = outcomes.sigma_at(chunk, index, params.sigma_window_min)
    columns: dict[str, object] = {
        "sigma_bps": sigma,
        "move_bps": outcomes.lookback_move_bps(chunk, index, entry, params.lookback_s),
    }
    primary = params.primary_horizon_min
    keep = np.isfinite(sigma) & (sigma > 0)
    for horizon in params.horizons_min:
        measured = extremes.measure(index, down, level, entry, horizon, params.lookback_s)
        columns[f"c_bps_{horizon}"] = measured["c_bps"]
        columns[f"c_entry_bps_{horizon}"] = measured["c_entry_bps"]
        columns[f"retracement_{horizon}"] = measured["retracement"]
        columns[f"time_to_extreme_min_{horizon}"] = np.array(
            [
                outcomes.time_to_extreme_min(chunk, int(i), bool(d), horizon) if ok else np.nan
                for i, d, ok in zip(index, down, measured["valid"], strict=True)
            ]
        )
        if horizon == primary:
            keep &= measured["valid"]
            end_price = measured["end_price"]

    still_beyond = np.where(down, end_price < level, end_price > level)
    back = outcomes.back_through_level(chunk, index, down, level, params.reversal_within_min)
    columns["still_beyond_level"] = still_beyond
    columns["back_through_level"] = back
    columns["label"] = outcomes.assign_labels(
        columns[f"c_bps_{primary}"], sigma, still_beyond, back, params
    ).tolist()

    z_sell = liquidation.aggressive_volume_zscore(
        chunk.sell_volume, chunk.valid, params.proxy_z_lookback_s
    )
    z_buy = liquidation.aggressive_volume_zscore(
        chunk.buy_volume, chunk.valid, params.proxy_z_lookback_s
    )
    columns.update(
        liquidation.event_proxy(
            chunk, index, down, z_sell, z_buy, params.proxy_peak_window_s, params.oi_interval_s
        )
    )

    if funding is not None and not funding.is_empty():
        funding_times = funding["funding_time_ms"].to_numpy()
        funding_rates = funding["funding_rate"].to_numpy()
    else:
        funding_times, funding_rates = np.array([], dtype=np.int64), np.array([])
    settings = [*params.retracement_grid, fixed_rule.HOLD]
    trade_fields = ("net_bps", "gross_bps", "impact_bps", "funding_bps", "filled_share")
    trades: dict[str, list[float]] = {
        f"trade_{field}_{rule_key(r)}": [] for r in settings for field in trade_fields
    }
    exits: dict[str, list[int | None]] = {f"trade_exit_ts_ms_{rule_key(r)}": [] for r in settings}
    for i, d, lv, sg, ok in zip(index, down, level, sigma, keep, strict=True):
        for r in settings:
            result = (
                fixed_rule.simulate_trade(
                    chunk, int(i), float(lv), bool(d), float(sg), r, params,
                    funding_times, funding_rates,
                )
                if ok
                else None
            )  # fmt: skip
            for field in trade_fields:
                trades[f"trade_{field}_{rule_key(r)}"].append(
                    result[field] if result else float("nan")
                )
            exits[f"trade_exit_ts_ms_{rule_key(r)}"].append(
                chunk.ts_of(int(result["exit_index"])) if result else None
            )
    columns.update(trades)
    out = events.drop("index").with_columns(
        *[pl.Series(name, values) for name, values in columns.items()],
        *[pl.Series(name, values, dtype=pl.Int64) for name, values in exits.items()],
    )
    return out.filter(pl.Series(keep))


def build_events_month(
    store: Store,
    symbol: str,
    month: date,
    params: EventParams,
    levels: pl.DataFrame,
    funding: pl.DataFrame | None,
    unusable: set[date],
    first_allowed: date,
    last_allowed: date,
    commit: str,
    *,
    force: bool = False,
) -> str:
    """Build the event table and control candidates of one symbol-month.

    Returns:
        ``built``, ``skipped`` (already built) or ``empty`` (no allowed day in the month).
    """
    market = Market.USD_M
    part = pipeline.manifest_part(store, market, "events", symbol, month)
    if store.exists(part) and not force:
        return "skipped"
    days = month_days(month, first_allowed, last_allowed)
    if not days:
        return "empty"
    span = padded(days, last_allowed)
    chunk = load_chunk(store, market, symbol, span, unusable)
    extremes = outcomes.ForwardExtremes(chunk, params.horizons_min)

    raw = detect_events(chunk, levels, days, params, warmup_days=[span[0]])
    events = describe_events(chunk, raw, params, extremes, funding)
    candidates = build_candidates(chunk, levels, days, params, extremes)

    label = pipeline.month_label(month)
    out_events = (
        pipeline.processed_dir(store, market, "events", symbol) / f"month={label}" / "part.parquet"
    )
    out_candidates = (
        pipeline.processed_dir(store, market, "candidates", symbol)
        / f"month={label}"
        / "part.parquet"
    )
    outputs = [parquet.write_parquet(events, out_events)]
    if not candidates.is_empty():
        outputs.append(parquet.write_parquet(candidates, out_candidates))
    pipeline.finish(store, part, outputs, commit)
    return "built"


def load_snapshots(store: Store, symbol: str, days: list[date]) -> tuple[pl.DataFrame, set[date]]:
    """Read the raw coin-margined liquidation snapshots of ``days``.

    Returns:
        The rows of every day that has a file, and the set of days that have one.
    """
    frames: list[pl.DataFrame] = []
    present: set[date] = set()
    for day in days:
        url = archive_url(
            Dataset.LIQUIDATION_SNAPSHOT, symbol, day, Frequency.DAILY, market=Market.COIN_M
        )
        path: Path = raw_path(url, store.root / RAW)
        had = path.exists()
        local = store.fetch(path)
        if local is None:
            continue
        frames.append(parquet.read_liquidation_snapshot_zip(local))
        present.add(day)
        if not had:
            store.discard(local)
    schema = {"time": pl.Int64, "side": pl.String, "last_fill_quantity": pl.Float64}
    rows = pl.concat(frames) if frames else pl.DataFrame(schema=schema)
    return rows, present


def build_proxy_windows_month(
    store: Store,
    symbol: str,
    month: date,
    params: EventParams,
    first_allowed: date,
    last_allowed: date,
    commit: str,
    *,
    force: bool = False,
) -> str:
    """Build the proxy and the liquidated quantity per 5-minute window, one contract-month."""
    market = Market.COIN_M
    part = pipeline.manifest_part(store, market, "proxy_windows", symbol, month)
    if store.exists(part) and not force:
        return "skipped"
    days = month_days(month, first_allowed, last_allowed)
    if not days:
        return "empty"
    chunk = load_chunk(store, market, symbol, [days[0] - timedelta(days=1), *days], set())
    windows = liquidation.window_proxy(chunk, days, params.proxy_z_lookback_s, params.oi_interval_s)
    snapshots, present = load_snapshots(store, symbol, days)
    totals = liquidation.snapshot_totals(snapshots, params.oi_interval_s)
    day_ms = parquet.DAY_MS
    present_starts = [parquet.day_start_ms(day) for day in present]
    joined = (
        windows.join(totals, on=["ts_ms", "side"], how="left")
        .with_columns(
            pl.col("liquidated_qty").fill_null(0.0),
            (pl.col("ts_ms") // day_ms * day_ms).is_in(present_starts).alias("snapshot_day"),
            pl.lit(symbol).alias("symbol"),
        )
        .select("symbol", pl.all().exclude("symbol"))
    )
    out = (
        pipeline.processed_dir(store, market, "proxy_windows", symbol)
        / f"month={pipeline.month_label(month)}"
        / "part.parquet"
    )
    pipeline.finish(store, part, [parquet.write_parquet(joined, out)], commit)
    return "built"


def load_dataset(store: Store, market: Market, dataset: str, symbols: list[str]) -> pl.DataFrame:
    """Read every monthly part of a Stage 2 dataset for the given symbols."""
    frames = []
    for symbol in symbols:
        frame = pipeline.load_month_parts(store, market, dataset, symbol)
        if not frame.is_empty():
            frames.append(frame)
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def processed_file(store: Store, *parts: str) -> Path:
    """Path of a file under the processed folder."""
    return store.root.joinpath(PROCESSED, *parts)
