"""Liquidation proxy (PRD Stage 2).

The free archive has no liquidation history for USD-M futures, so forced flow is
estimated for the whole window: aggressive volume in the break direction in 1-second
buckets as a z-score against the previous 24 hours; the open-interest change over the
5-minute metrics interval containing the break; proxy = peak 1-second z-score in the
60 seconds after the break, counted only when open interest fell. Validated against
snapshots of the matching coin-margined perpetuals (25 Jun 2023 - 14 Oct 2024) by
Spearman rho: rho >= 0.5 uses the proxy, otherwise H2 uses the open-interest drop alone.

For the validation the same proxy is computed for every 5-minute window and both
directions: the peak z-score of aggressive sell (buy) volume inside the window, counted
only when open interest fell across it, against the quantity of long (short)
liquidations reported in that window.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from stop_loss_cascades.events.seconds import SecondsChunk, forward_max

RHO_THRESHOLD = 0.5
Z_SCORE_WINDOW_HOURS = 24
PROXY_WINDOW_SECONDS = 60


class H2Input(StrEnum):
    """Which forced-flow measure H2 uses, decided by the validation rule."""

    PROXY = "proxy"
    OI_DROP = "oi_drop"


@dataclass(frozen=True, slots=True)
class ProxyValidation:
    """Outcome of validating the proxy against liquidation snapshots."""

    spearman_rho: float
    n_windows: int
    h2_input: H2Input


def aggressive_volume_zscore(volume: np.ndarray, valid: np.ndarray, lookback_s: int) -> np.ndarray:
    """1-second aggressive volume as a z-score against the previous ``lookback_s`` seconds.

    The baseline is the mean and standard deviation of the ``lookback_s`` seconds
    before each second, the current second excluded. NaN until a full valid look-back
    exists, and where the baseline has no variation.
    """
    filled = np.nan_to_num(np.asarray(volume, dtype=float))
    total = np.concatenate(([0.0], np.cumsum(filled)))
    squares = np.concatenate(([0.0], np.cumsum(filled * filled)))
    invalid = np.concatenate(([0], np.cumsum(~valid)))
    index = np.arange(len(filled))
    start = index - lookback_s
    ready = start >= 0
    lo = np.clip(start, 0, None)
    mean = (total[index] - total[lo]) / lookback_s
    variance = (squares[index] - squares[lo]) / lookback_s - mean * mean
    clean = ready & ((invalid[index + 1] - invalid[lo]) == 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (filled - mean) / np.sqrt(np.where(variance > 0, variance, np.nan))
    z[~clean] = np.nan
    return z


def open_interest_change(chunk: SecondsChunk, indices: np.ndarray, interval_s: int) -> np.ndarray:
    """Relative change in open interest across the metrics interval containing each index.

    The interval runs from the last ``interval_s`` boundary at or before the moment to
    the next one. NaN where either reading is missing.
    """
    indices = np.asarray(indices, dtype=np.int64)
    start = indices - indices % interval_s
    end = start + interval_s
    inside = end < chunk.size
    before = chunk.open_interest[np.clip(start, 0, chunk.size - 1)]
    after = chunk.open_interest[np.clip(end, 0, chunk.size - 1)]
    with np.errstate(invalid="ignore", divide="ignore"):
        change = after / before - 1.0
    change[~inside] = np.nan
    return change


def liquidation_proxy(peak_z: np.ndarray, oi_change: np.ndarray) -> np.ndarray:
    """Proxy: the peak z-score, counted only when open interest fell (otherwise 0).

    NaN where the peak or the open-interest change is unknown.
    """
    peak_z = np.asarray(peak_z, dtype=float)
    oi_change = np.asarray(oi_change, dtype=float)
    proxy = np.where(oi_change < 0, peak_z, 0.0)
    proxy[~np.isfinite(peak_z) | ~np.isfinite(oi_change)] = np.nan
    return proxy


def event_proxy(
    chunk: SecondsChunk,
    indices: np.ndarray,
    down: np.ndarray,
    z_sell: np.ndarray,
    z_buy: np.ndarray,
    peak_window_s: int,
    interval_s: int,
) -> dict[str, np.ndarray]:
    """Proxy inputs per event: peak z in the 60 s after the break, and the OI change.

    Returns:
        ``flow_z_peak``, ``oi_change`` and ``liquidation_proxy``.
    """
    indices = np.asarray(indices, dtype=np.int64)
    at = np.clip(indices, 0, chunk.size - 1)
    peak_sell = forward_max(z_sell, peak_window_s)[at]
    peak_buy = forward_max(z_buy, peak_window_s)[at]
    peak = np.where(down, peak_sell, peak_buy)
    peak[~np.isfinite(peak)] = np.nan
    change = open_interest_change(chunk, indices, interval_s)
    return {
        "flow_z_peak": peak,
        "oi_change": change,
        "liquidation_proxy": liquidation_proxy(peak, change),
    }


def window_proxy(chunk: SecondsChunk, days: list, lookback_s: int, interval_s: int) -> pl.DataFrame:
    """The proxy for every metrics interval of ``days``, in both directions.

    Returns:
        Two rows per interval (``side`` "sell" and "buy"): ``ts_ms`` (interval start),
        ``peak_z`` (peak z-score of that side's aggressive volume inside the interval),
        ``oi_change`` and ``proxy``.
    """
    z = {
        "sell": aggressive_volume_zscore(chunk.sell_volume, chunk.valid, lookback_s),
        "buy": aggressive_volume_zscore(chunk.buy_volume, chunk.valid, lookback_s),
    }
    frames = []
    for day in days:
        where = chunk.day_slice(day)
        if where.start < 0 or where.stop > chunk.size or not chunk.valid[where.start]:
            continue
        starts = np.arange(where.start, where.stop, interval_s, dtype=np.int64)
        change = open_interest_change(chunk, starts, interval_s)
        for side, scores in z.items():
            peak = forward_max(scores, interval_s)[starts]
            peak[~np.isfinite(peak)] = np.nan
            frames.append(
                pl.DataFrame(
                    {
                        "ts_ms": chunk.t0_ms + starts * 1000,
                        "side": [side] * len(starts),
                        "peak_z": peak,
                        "oi_change": change,
                        "proxy": liquidation_proxy(peak, change),
                    }
                )
            )
    if not frames:
        return pl.DataFrame(
            schema={
                "ts_ms": pl.Int64,
                "side": pl.String,
                "peak_z": pl.Float64,
                "oi_change": pl.Float64,
                "proxy": pl.Float64,
            }
        )
    return pl.concat(frames)


def snapshot_totals(snapshots: pl.DataFrame, interval_s: int) -> pl.DataFrame:
    """Liquidated quantity per metrics interval and side from liquidation snapshots.

    A SELL liquidation order closes a long by selling, so it is matched with aggressive
    sell volume; a BUY order with aggressive buy volume. Rows identical in every column
    are counted once.

    Args:
        snapshots: Rows with ``time`` (UTC ms), ``side`` ("BUY"/"SELL") and
            ``last_fill_quantity``.

    Returns:
        ``ts_ms`` (interval start), ``side`` ("sell"/"buy") and ``liquidated_qty``.
    """
    step = interval_s * 1000
    return (
        snapshots.unique()
        .with_columns(
            (pl.col("time") // step * step).alias("ts_ms"),
            pl.col("side").str.to_lowercase(),
        )
        .group_by("ts_ms", "side")
        .agg(pl.col("last_fill_quantity").sum().alias("liquidated_qty"))
        .sort("ts_ms", "side")
    )


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation, NaN if either side is constant or too short."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def validate_proxy(windows: pl.DataFrame, threshold: float = RHO_THRESHOLD) -> ProxyValidation:
    """Spearman-validate the proxy against liquidation-snapshot totals over 5-minute windows.

    Covers 25 Jun 2023 - 14 Oct 2024 on the coin-margined validation contracts. The
    snapshot feed is sampled, so ranks are compared. With several contracts the
    statistic is the average of the per-contract correlations, weighted by the number
    of windows, so no contract's price scale or liquidity dominates the ranks.
    If rho >= 0.5 the result selects ``H2Input.PROXY``; otherwise ``H2Input.OI_DROP``
    and the write-up states the limitation.

    Args:
        windows: One row per contract, interval and side with ``symbol``, ``proxy``
            and ``liquidated_qty``.
    """
    usable = windows.filter(pl.col("proxy").is_not_nan() & pl.col("proxy").is_not_null())
    weighted = 0.0
    total = 0
    for (_symbol,), rows in usable.group_by("symbol"):
        rho = spearman(rows["proxy"].to_numpy(), rows["liquidated_qty"].to_numpy())
        if np.isfinite(rho):
            weighted += rho * rows.height
            total += rows.height
    rho = weighted / total if total else float("nan")
    chosen = H2Input.PROXY if np.isfinite(rho) and rho >= threshold else H2Input.OI_DROP
    return ProxyValidation(spearman_rho=rho, n_windows=total, h2_input=chosen)
