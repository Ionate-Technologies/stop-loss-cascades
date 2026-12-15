"""Event-study statistics and report (PRD Stage 2): RQ1, RQ4 and the fixed-rule trade.

Works on the event table, the matched controls and the proxy windows. Every interval
is a day-block bootstrap. The event-versus-control comparison uses the continuation
measured from the price at the moment (``c_entry_bps``), so both start level.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from stop_loss_cascades.eval import bootstrap
from stop_loss_cascades.eval.multiple_testing import benjamini_hochberg
from stop_loss_cascades.events.build import rule_key
from stop_loss_cascades.events.fixed_rule import HOLD
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.proxy import liquidation

DAY_MS = 86_400_000
ALL = "ALL"


@dataclass(frozen=True)
class StudySettings:
    """Inputs of the statistics that are not event-study definitions."""

    n_resamples: int
    confidence: float
    fdr: float
    seed: int
    rule_train_start: date
    rule_train_end: date
    """Fold-1 training period, on which the fixed rule's one parameter is chosen."""
    min_events_per_asset: int = 300


def day_of(ts_ms: pl.Series | np.ndarray) -> np.ndarray:
    return np.asarray(ts_ms, dtype=np.int64) // DAY_MS


def with_controls(events: pl.DataFrame, controls: pl.DataFrame) -> pl.DataFrame:
    """Controls joined with their event's asset, direction and level types."""
    keys = events.select("event_id", "direction", "level_types", pl.col("ts_ms").alias("event_ts"))
    return controls.join(keys, on="event_id", how="inner")


def event_counts(events: pl.DataFrame) -> pl.DataFrame:
    """Events per asset, level type and direction (a merged event counts in each type)."""
    return (
        events.explode("level_types")
        .group_by("symbol", pl.col("level_types").alias("level_type"), "direction")
        .len("n_events")
        .sort("symbol", "level_type", "direction")
    )


def _compare(
    ev: pl.DataFrame, ct: pl.DataFrame, column: str, settings: StudySettings, scale: str | None
) -> dict[str, float]:
    """Median of ``column`` for events minus controls, with a paired day-block CI."""
    a = ev[column].to_numpy().astype(float)
    b = ct[column].to_numpy().astype(float)
    if scale:
        a = a / ev[scale].to_numpy()
        b = b / ct[scale].to_numpy()
    a_days, b_days = day_of(ev["ts_ms"]), day_of(ct["ts_ms"])
    keep_a, keep_b = np.isfinite(a), np.isfinite(b)
    a, a_days, b, b_days = a[keep_a], a_days[keep_a], b[keep_b], b_days[keep_b]
    if len(a) == 0 or len(b) == 0:
        return {
            "n_events": len(a), "n_controls": len(b), "median_event": float("nan"),
            "median_control": float("nan"), "difference": float("nan"),
            "ci_lower": float("nan"), "ci_upper": float("nan"), "p_value": float("nan"),
        }  # fmt: skip
    interval = bootstrap.paired_difference_ci(
        a, a_days, b, b_days, settings.seed, settings.n_resamples, "median", settings.confidence
    )
    return {
        "n_events": len(a),
        "n_controls": len(b),
        "median_event": float(np.median(a)),
        "median_control": float(np.median(b)),
        "difference": interval.estimate,
        "ci_lower": interval.lower,
        "ci_upper": interval.upper,
        "p_value": interval.p_value if interval.p_value is not None else float("nan"),
    }


def rq1_table(
    events: pl.DataFrame, controls: pl.DataFrame, params: EventParams, settings: StudySettings
) -> pl.DataFrame:
    """RQ1 at the primary horizon: events against matched controls.

    Rows: all assets pooled, each asset, and the asset x level type x direction grid.
    Only events that have at least one control enter. Benjamini-Hochberg is applied
    across the grid rows.
    """
    column = f"c_entry_bps_{params.primary_horizon_min}"
    joined = with_controls(events, controls)
    matched = events.filter(pl.col("event_id").is_in(joined["event_id"].unique().to_list()))
    rows: list[dict[str, object]] = []

    def add(scope: str, symbol: str, level_type: str, direction: str, ev, ct) -> None:
        stats = _compare(ev, ct, column, settings, None)
        in_sigma = _compare(ev, ct, column, settings, "sigma_bps") if scope != "grid" else None
        rows.append(
            {
                "scope": scope, "symbol": symbol, "level_type": level_type,
                "direction": direction, **stats,
                "difference_sigma": in_sigma["difference"] if in_sigma else None,
            }
        )  # fmt: skip

    add("pooled", ALL, ALL, ALL, matched, joined)
    symbols = sorted(matched["symbol"].unique().to_list())
    for symbol in symbols:
        add(
            "asset", symbol, ALL, ALL,
            matched.filter(pl.col("symbol") == symbol),
            joined.filter(pl.col("symbol") == symbol),
        )  # fmt: skip
    types = sorted(matched.explode("level_types")["level_types"].unique().to_list())
    for symbol in symbols:
        for level_type in types:
            for direction in ("down", "up"):
                pick = (
                    (pl.col("symbol") == symbol)
                    & (pl.col("direction") == direction)
                    & pl.col("level_types").list.contains(level_type)
                )
                add(
                    "grid", symbol, level_type, direction, matched.filter(pick), joined.filter(pick)
                )

    table = pl.DataFrame(rows, infer_schema_length=None)
    grid = (table["scope"] == "grid").to_numpy()
    p_values = np.where(grid, table["p_value"].to_numpy(), np.nan)
    rejected = benjamini_hochberg(p_values, settings.fdr)
    return table.with_columns(
        pl.Series(
            "bh_significant",
            [bool(r) if g else None for g, r in zip(grid, rejected, strict=True)],
            dtype=pl.Boolean,
        ),
        (pl.col("ci_lower") > 0).alias("ci_above_zero"),
    )


def horizon_table(
    events: pl.DataFrame, controls: pl.DataFrame, params: EventParams, settings: StudySettings
) -> pl.DataFrame:
    """Events against controls at every horizon, per asset and pooled; with medians of
    the plan's continuation, time to the extreme and retracement for the events."""
    joined = with_controls(events, controls)
    matched = events.filter(pl.col("event_id").is_in(joined["event_id"].unique().to_list()))
    rows = []
    for symbol in [ALL, *sorted(matched["symbol"].unique().to_list())]:
        ev = matched if symbol == ALL else matched.filter(pl.col("symbol") == symbol)
        ct = joined if symbol == ALL else joined.filter(pl.col("symbol") == symbol)
        for horizon in params.horizons_min:
            stats = _compare(ev, ct, f"c_entry_bps_{horizon}", settings, None)
            valid = ev.filter(pl.col(f"c_bps_{horizon}").is_finite())
            rows.append(
                {
                    "symbol": symbol,
                    "horizon_min": horizon,
                    **stats,
                    "median_c_from_level_bps": valid[f"c_bps_{horizon}"].median(),
                    "median_time_to_extreme_min": valid[f"time_to_extreme_min_{horizon}"].median(),
                    "median_retracement": valid[f"retracement_{horizon}"].median(),
                    "median_control_retracement": ct.filter(
                        pl.col(f"retracement_{horizon}").is_finite()
                    )[f"retracement_{horizon}"].median(),
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None)


def label_table(events: pl.DataFrame) -> pl.DataFrame:
    """Share of cascade, reversal and ambiguous events per asset and direction."""
    counts = events.group_by("symbol", "direction", "label").len("n")
    totals = events.group_by("symbol", "direction").len("total")
    return (
        counts.join(totals, on=["symbol", "direction"])
        .with_columns((pl.col("n") / pl.col("total")).alias("share"))
        .sort("symbol", "direction", "label")
    )


def rq4_table(
    events: pl.DataFrame, controls: pl.DataFrame, params: EventParams, settings: StudySettings
) -> tuple[pl.DataFrame, dict[str, float]]:
    """RQ4: the RQ1 effect size per asset, ranked, and the AVAX minus BTC difference.

    The effect size is the median continuation of events minus that of their controls,
    each in units of its own sigma, so assets of different volatility are comparable.
    Assets are resampled together (same days drawn), so their difference is paired.
    """
    column = f"c_entry_bps_{params.primary_horizon_min}"
    joined = with_controls(events, controls)
    matched = events.filter(pl.col("event_id").is_in(joined["event_id"].unique().to_list()))
    universe = np.union1d(day_of(matched["ts_ms"]), day_of(joined["ts_ms"]))
    estimates: dict[str, float] = {}
    resamples: dict[str, np.ndarray] = {}
    rows = []
    for symbol in sorted(matched["symbol"].unique().to_list()):
        ev = matched.filter(pl.col("symbol") == symbol)
        ct = joined.filter(pl.col("symbol") == symbol)
        a = (ev[column] / ev["sigma_bps"]).to_numpy()
        b = (ct[column] / ct["sigma_bps"]).to_numpy()
        keep_a, keep_b = np.isfinite(a), np.isfinite(b)
        args = (universe, settings.seed, settings.n_resamples, "median")
        ra = bootstrap.resample_statistic(a[keep_a], day_of(ev["ts_ms"])[keep_a], *args)
        rb = bootstrap.resample_statistic(b[keep_b], day_of(ct["ts_ms"])[keep_b], *args)
        estimates[symbol] = float(np.median(a[keep_a]) - np.median(b[keep_b]))
        resamples[symbol] = ra - rb
        interval = bootstrap.interval_from(
            estimates[symbol], resamples[symbol], settings.confidence
        )
        bps = _compare(ev, ct, column, settings, None)
        rows.append(
            {
                "symbol": symbol,
                "effect_sigma": interval.estimate,
                "ci_lower": interval.lower,
                "ci_upper": interval.upper,
                "effect_bps": bps["difference"],
                "n_events": int(keep_a.sum()),
            }
        )
    table = (
        pl.DataFrame(rows).sort("effect_sigma", descending=True).with_row_index("rank", offset=1)
    )
    difference = {"estimate": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
    if {"AVAXUSDT", "BTCUSDT"} <= set(estimates):
        interval = bootstrap.interval_from(
            estimates["AVAXUSDT"] - estimates["BTCUSDT"],
            resamples["AVAXUSDT"] - resamples["BTCUSDT"],
            settings.confidence,
            with_p=True,
        )
        difference = {
            "estimate": interval.estimate,
            "ci_lower": interval.lower,
            "ci_upper": interval.upper,
            "p_value": interval.p_value,
        }
    return table, difference


def sequence_trades(events: pl.DataFrame, key: str) -> pl.DataFrame:
    """Apply "one position per asset at a time" for one retracement setting.

    Events are taken in time order per asset; one that starts before the previous
    trade has closed is skipped. Events in the same second go in ``event_id`` order.
    """
    net, exit_ts = f"trade_net_bps_{key}", f"trade_exit_ts_ms_{key}"
    taken: list[int] = []
    usable = events.with_row_index("row").filter(
        pl.col(net).is_finite() & pl.col(exit_ts).is_not_null()
    )
    for (_symbol,), rows in usable.sort("ts_ms", "event_id").group_by(
        "symbol", maintain_order=True
    ):
        free_at = -1
        for row, ts, closes in zip(rows["row"], rows["ts_ms"], rows[exit_ts], strict=True):
            if ts >= free_at:
                taken.append(row)
                free_at = closes
    return events[sorted(taken)]


def choose_retracement(
    events: pl.DataFrame, params: EventParams, settings: StudySettings
) -> tuple[float, pl.DataFrame]:
    """Pick the retracement exit with the highest mean net return on fold 1's training period.

    Returns:
        The chosen setting and the table of every setting tried.
    """
    start = int(np.datetime64(settings.rule_train_start, "ms").astype(np.int64))
    end = int(np.datetime64(settings.rule_train_end, "ms").astype(np.int64)) + DAY_MS
    train = events.filter((pl.col("ts_ms") >= start) & (pl.col("ts_ms") < end))
    rows = []
    for setting in [*params.retracement_grid, HOLD]:
        key = rule_key(setting)
        trades = sequence_trades(train, key)
        net = trades[f"trade_net_bps_{key}"]
        rows.append(
            {
                "setting": key,
                "retracement": None if setting == HOLD else setting,
                "n_trades": trades.height,
                "mean_net_bps": net.mean(),
                "mean_gross_bps": trades[f"trade_gross_bps_{key}"].mean(),
            }
        )
    table = pl.DataFrame(rows, infer_schema_length=None)
    best = table.sort("mean_net_bps", descending=True, nulls_last=True)["setting"][0]
    chosen = next(s for s in [*params.retracement_grid, HOLD] if rule_key(s) == best)
    return chosen, table.with_columns((pl.col("setting") == best).alias("chosen"))


def fixed_rule_table(
    events: pl.DataFrame, chosen: float, params: EventParams, settings: StudySettings
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Net return of the fixed-rule trade with the chosen exit.

    Returns:
        The summary (pooled, per asset and per direction, for the whole development
        period, the choosing period and the period after it) and the trade list.
    """
    key = rule_key(chosen)
    trades = sequence_trades(events, key).select(
        "event_id", "symbol", "ts_ms", "direction",
        pl.col(f"trade_net_bps_{key}").alias("net_bps"),
        pl.col(f"trade_gross_bps_{key}").alias("gross_bps"),
        pl.col(f"trade_impact_bps_{key}").alias("impact_bps"),
        pl.col(f"trade_funding_bps_{key}").alias("funding_bps"),
        pl.col(f"trade_filled_share_{key}").alias("filled_share"),
        pl.col(f"trade_exit_ts_ms_{key}").alias("exit_ts_ms"),
    )  # fmt: skip
    split = int(np.datetime64(settings.rule_train_end, "ms").astype(np.int64)) + DAY_MS
    periods = {
        "development": trades,
        "choosing_period": trades.filter(pl.col("ts_ms") < split),
        "after_choosing": trades.filter(pl.col("ts_ms") >= split),
    }
    rows = []
    for period, subset in periods.items():
        groups: list[tuple[str, str, pl.DataFrame]] = [(ALL, ALL, subset)]
        groups += [
            (symbol, ALL, subset.filter(pl.col("symbol") == symbol))
            for symbol in sorted(subset["symbol"].unique().to_list())
        ]
        groups += [
            (ALL, direction, subset.filter(pl.col("direction") == direction))
            for direction in ("down", "up")
        ]
        for symbol, direction, group in groups:
            if group.is_empty():
                continue
            net = group["net_bps"].to_numpy()
            interval = bootstrap.day_block_bootstrap(
                net, day_of(group["ts_ms"]), settings.seed, "mean",
                settings.n_resamples, settings.confidence,
            )  # fmt: skip
            hold_min = (group["exit_ts_ms"] - group["ts_ms"]).mean() / 60_000
            rows.append(
                {
                    "period": period,
                    "symbol": symbol,
                    "direction": direction,
                    "n_trades": group.height,
                    "mean_net_bps": interval.estimate,
                    "ci_lower": interval.lower,
                    "ci_upper": interval.upper,
                    "mean_gross_bps": group["gross_bps"].mean(),
                    "mean_impact_bps": group["impact_bps"].mean(),
                    "mean_funding_bps": group["funding_bps"].mean(),
                    "hit_rate": float((net > 0).mean()),
                    "mean_holding_min": hold_min,
                    "total_net_usd": float(net.sum() / 10_000 * params.capital_usd),
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None), trades


def proxy_tables(windows: pl.DataFrame, threshold: float) -> tuple[pl.DataFrame, dict[str, object]]:
    """Proxy validation per contract and overall.

    The decision uses days that have a snapshot file. The other columns are context
    only: the peak z-score without the open-interest condition, the open-interest drop
    alone, and the proxy when days with no snapshot file are counted as zero
    liquidations.
    """
    usable = windows.filter(pl.col("proxy").is_not_nan())
    primary = usable.filter(pl.col("snapshot_day"))
    rows = []
    for symbol in sorted(primary["symbol"].unique().to_list()):
        own = primary.filter(pl.col("symbol") == symbol)
        every = usable.filter(pl.col("symbol") == symbol)
        qty = own["liquidated_qty"].to_numpy()
        rows.append(
            {
                "symbol": symbol,
                "n_windows": own.height,
                "windows_with_liquidations": int((qty > 0).sum()),
                "rho_proxy": liquidation.spearman(own["proxy"].to_numpy(), qty),
                "rho_peak_z_only": liquidation.spearman(own["peak_z"].to_numpy(), qty),
                "rho_oi_drop_only": liquidation.spearman(-own["oi_change"].to_numpy(), qty),
                "rho_proxy_missing_days_as_zero": liquidation.spearman(
                    every["proxy"].to_numpy(), every["liquidated_qty"].to_numpy()
                ),
            }
        )
    result = liquidation.validate_proxy(primary, threshold)
    summary = {
        "rho": result.spearman_rho,
        "n_windows": result.n_windows,
        "threshold": threshold,
        "h2_input": result.h2_input.value,
    }
    return pl.DataFrame(rows, infer_schema_length=None), summary
