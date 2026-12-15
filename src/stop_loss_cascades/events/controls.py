"""Matched control moments (PRD Stage 2).

For each event, draw up to 5 control moments: same asset, same hour of day, same
sigma tercile, a price move of the same size over the same 60-minute look-back, and
no level within 0.5%. RQ1 compares events against these controls.

Candidates are the minute boundaries of every usable day. "Same size" means the same
direction and within 20% of the event's look-back move (or 5 bps if that is wider).
A candidate within an hour of an event on the same asset is not used, so a control is
never an event in disguise.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from stop_loss_cascades.events.detect import DAY_MS, levels_for_day, watched_levels
from stop_loss_cascades.events.outcomes import (
    BPS,
    ForwardExtremes,
    lookback_move_bps,
    sigma_at,
)
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.events.seconds import SECONDS_PER_DAY, SecondsChunk

MAX_CONTROLS_PER_EVENT = 5
NO_LEVEL_DISTANCE = 0.005
"""A control must have no level within 0.5% of its price."""


def build_candidates(
    chunk: SecondsChunk,
    levels: pl.DataFrame,
    days: list[date],
    params: EventParams,
    extremes: ForwardExtremes,
) -> pl.DataFrame:
    """Describe every minute boundary of ``days`` as a possible control moment.

    Returns:
        One row per usable minute: ``symbol``, ``ts_ms``, ``hour``, ``sigma_bps``,
        ``move_bps`` (its sign gives the direction it can stand in for),
        ``level_distance_bps`` (to the nearest watched level) and, per horizon ``h``,
        ``c_entry_bps_<h>`` and ``retracement_<h>`` measured from the moment's price.
    """
    watched = watched_levels(levels, params)
    frames: list[pl.DataFrame] = []
    for day in days:
        where = chunk.day_slice(day)
        if where.start < 0 or where.stop > chunk.size or not chunk.valid[where.start]:
            continue
        indices = np.arange(where.start, where.stop, 60, dtype=np.int64)
        price = chunk.last_price[np.clip(indices - 1, 0, chunk.size - 1)]
        sigma = sigma_at(chunk, indices, params.sigma_window_min)
        move = lookback_move_bps(chunk, indices, price, params.lookback_s)

        day_start = chunk.ts_of(where.start)
        reach = 2 * params.control_min_level_distance
        prices = levels_for_day(watched, day_start).filter(
            pl.col("price").is_between(
                np.nanmin(price) * (1 - reach), np.nanmax(price) * (1 + reach), closed="both"
            )
        )
        ts = chunk.t0_ms + indices * 1000
        distance = np.full(len(indices), np.inf)
        level_price = prices["price"].to_numpy()
        available = prices["available_from"].to_numpy()
        until = prices["valid_until"].to_numpy()
        # nearest level among those watched at each minute; chunked by level to stay small
        for p, a, u in zip(level_price, available, until, strict=True):
            live = (ts >= a) & (ts < u)
            gap = np.abs(p - price) / price
            distance = np.where(live & (gap < distance), gap, distance)

        down = move < 0
        columns: dict[str, np.ndarray] = {
            "ts_ms": ts,
            "hour": (indices % SECONDS_PER_DAY) // 3600,
            "sigma_bps": sigma,
            "move_bps": move,
            "level_distance_bps": distance * BPS,
        }
        usable = np.isfinite(sigma) & (sigma > 0) & np.isfinite(move) & (move != 0)
        for horizon in params.horizons_min:
            measured = extremes.measure(indices, down, price, price, horizon, params.lookback_s)
            columns[f"c_entry_bps_{horizon}"] = measured["c_entry_bps"]
            columns[f"retracement_{horizon}"] = measured["retracement"]
            if horizon == params.primary_horizon_min:
                usable &= measured["valid"]
        frame = pl.DataFrame(columns).with_columns(pl.lit(chunk.symbol).alias("symbol"))
        frames.append(frame.filter(pl.Series(usable)))
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames).select("symbol", pl.all().exclude("symbol"))


def sigma_tercile_edges(sigma_bps: np.ndarray) -> tuple[float, float]:
    """Cut points that split ``sigma_bps`` into three equal-count groups."""
    low, high = np.quantile(np.asarray(sigma_bps, dtype=float), [1 / 3, 2 / 3])
    return float(low), float(high)


def sigma_tercile(sigma_bps: np.ndarray, edges: tuple[float, float]) -> np.ndarray:
    """Tercile index (0, 1, 2) of each value against fixed cut points."""
    return np.digitize(np.asarray(sigma_bps, dtype=float), edges)


def draw_controls(
    events: pl.DataFrame,
    candidates: pl.DataFrame,
    seed: int,
    params: EventParams,
) -> pl.DataFrame:
    """Draw up to 5 matched control moments per event, for one asset.

    Matching: same hour of day, same sigma tercile (cut points from the asset's
    events), same-direction look-back move of the same size, no watched level within
    0.5%, and not within an hour of any event on the asset.

    Args:
        events: The asset's events with ``event_id``, ``ts_ms``, ``sigma_bps`` and
            ``move_bps``.
        candidates: Output of :func:`build_candidates` for the same asset.
        seed: Seed for reproducible draws.
        params: Matching tolerances and the cap per event.

    Returns:
        The chosen candidate rows with ``event_id`` added; events with no match get
        no rows. A candidate may serve several events but never one event twice.
    """
    if events.is_empty() or candidates.is_empty():
        return candidates.head(0).with_columns(pl.lit(None, pl.String).alias("event_id"))
    rng = np.random.default_rng(seed)
    edges = sigma_tercile_edges(events["sigma_bps"].to_numpy())

    event_ts = np.sort(events["ts_ms"].to_numpy())
    cand_ts = candidates["ts_ms"].to_numpy()
    nearest = np.searchsorted(event_ts, cand_ts)
    before = np.abs(cand_ts - event_ts[np.clip(nearest - 1, 0, len(event_ts) - 1)])
    after = np.abs(event_ts[np.clip(nearest, 0, len(event_ts) - 1)] - cand_ts)
    clear = np.minimum(before, after) > params.control_event_exclusion_s * 1000
    far_from_levels = (
        candidates["level_distance_bps"].to_numpy() >= params.control_min_level_distance * BPS
    )
    pool = candidates.with_row_index("row").filter(pl.Series(clear & far_from_levels))

    hour = pool["hour"].to_numpy()
    tercile = sigma_tercile(pool["sigma_bps"].to_numpy(), edges)
    move = pool["move_bps"].to_numpy()
    rows = pool["row"].to_numpy()
    groups: dict[tuple[int, int], np.ndarray] = {}
    for key in {(int(h), int(t)) for h, t in zip(hour, tercile, strict=True)}:
        groups[key] = np.flatnonzero((hour == key[0]) & (tercile == key[1]))

    event_hour = (events["ts_ms"].to_numpy() % DAY_MS) // 3_600_000
    event_tercile = sigma_tercile(events["sigma_bps"].to_numpy(), edges)
    chosen_rows: list[int] = []
    chosen_events: list[str] = []
    for event_id, e_hour, e_tercile, e_move in zip(
        events["event_id"].to_list(),
        event_hour,
        event_tercile,
        events["move_bps"].to_numpy(),
        strict=True,
    ):
        members = groups.get((int(e_hour), int(e_tercile)))
        if members is None or not np.isfinite(e_move):
            continue
        tolerance = max(
            params.control_move_tolerance * abs(e_move), params.control_move_tolerance_bps
        )
        candidate_move = move[members]
        match = members[
            (np.abs(candidate_move - e_move) <= tolerance)
            & (np.sign(candidate_move) == np.sign(e_move))
        ]
        if len(match) == 0:
            continue
        take = rng.choice(match, size=min(params.max_controls, len(match)), replace=False)
        chosen_rows.extend(rows[take].tolist())
        chosen_events.extend([event_id] * len(take))

    picked = candidates[chosen_rows] if chosen_rows else candidates.head(0)
    return picked.with_columns(pl.Series("event_id", chosen_events, dtype=pl.String))
