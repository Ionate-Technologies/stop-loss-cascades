"""Data-quality checks (PRD Stage 1).

Runs the four checks from the plan on the trade tape: gaps over 60 seconds,
duplicate trade IDs, prices beyond 20% of the 1-minute median, and missing days.
Any day failing a check is listed in the committed quality report and excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl

MAX_GAP_SECONDS = 60
"""A gap between consecutive trades longer than this is flagged."""

MAX_PRICE_DEVIATION = 0.20
"""A price further than 20% from the 1-minute median is flagged."""

MINUTE_MS = 60_000
DAY_MS = 86_400_000

DAY_STATS_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "date": pl.Date(),
    "row_count": pl.Int64(),
    "first_ts_ms": pl.Int64(),
    "last_ts_ms": pl.Int64(),
    "first_agg_trade_id": pl.Int64(),
    "last_agg_trade_id": pl.Int64(),
    "last_price": pl.Float64(),
    "gaps_over_60s": pl.Int64(),
    "max_gap_seconds": pl.Float64(),
    "duplicate_trade_ids": pl.Int64(),
    "price_outliers": pl.Int64(),
    "missing_agg_trade_ids": pl.Int64(),
    "duplicate_rows_removed": pl.Int64(),
}
"""One row per symbol-day: the check counts plus what the next day needs to carry on."""


@dataclass(frozen=True, slots=True)
class DayCarry:
    """What a day's checks need from the trading day before it."""

    last_ts_ms: int
    last_agg_trade_id: int
    last_price: float


@dataclass(frozen=True, slots=True)
class DayQuality:
    """Quality outcome for one symbol-day."""

    symbol: str
    day: date
    gaps_over_60s: int
    duplicate_trade_ids: int
    price_outliers: int
    missing: bool
    waived: frozenset[str] = frozenset()
    """Checks not applied to this day: by rule (the gap check) or by a named exception."""
    kept_reason: str | None = None
    duplicate_rows_removed: int = 0

    @property
    def failed_checks(self) -> tuple[str, ...]:
        """Names of the checks this day fails, waived or not."""
        counts = {
            "gaps_over_60s": self.gaps_over_60s,
            "duplicate_trade_ids": self.duplicate_trade_ids,
            "price_outliers": self.price_outliers,
        }
        return tuple(name for name, count in counts.items() if count > 0)

    @property
    def excluded(self) -> bool:
        """A day that is missing or fails any applied check is excluded from the study."""
        return self.missing or any(name not in self.waived for name in self.failed_checks)

    @property
    def kept_by_exception(self) -> bool:
        """True if a named exception is the only reason the day is not excluded."""
        return self.kept_reason is not None and not self.excluded


def find_gaps(
    trades: pl.DataFrame,
    max_gap_seconds: int = MAX_GAP_SECONDS,
    *,
    prev_last_ts_ms: int | None = None,
    day_end_ms: int | None = None,
) -> pl.DataFrame:
    """Find gaps between consecutive trades longer than ``max_gap_seconds``.

    Args:
        trades: Trades with ``ts_ms``.
        max_gap_seconds: Longest silence that is not flagged.
        prev_last_ts_ms: Time of the last trade before this frame; if given, the
            silence from it to the first trade here is checked too.
        day_end_ms: End of the day (exclusive); if given, the silence from the last
            trade to the end of the day is checked too.

    Returns:
        Frame of ``gap_start_ms``, ``gap_end_ms``, ``gap_seconds`` for each gap.
    """
    times = trades["ts_ms"].cast(pl.Int64).sort()
    parts = [times]
    if prev_last_ts_ms is not None:
        parts.insert(0, pl.Series([prev_last_ts_ms], dtype=pl.Int64))
    if day_end_ms is not None and len(times):
        parts.append(pl.Series([day_end_ms], dtype=pl.Int64))
    series = pl.concat(parts).alias("gap_end_ms")
    return (
        pl.DataFrame({"gap_start_ms": series.shift(1), "gap_end_ms": series})
        .drop_nulls()
        .with_columns(((pl.col("gap_end_ms") - pl.col("gap_start_ms")) / 1000).alias("gap_seconds"))
        .filter(pl.col("gap_seconds") > max_gap_seconds)
    )


def find_duplicate_trade_ids(trades: pl.DataFrame) -> pl.DataFrame:
    """Find repeated ``agg_trade_id`` values.

    Returns:
        Frame of ``agg_trade_id``, ``count`` for ids appearing more than once.
    """
    return (
        trades.group_by("agg_trade_id")
        .agg(pl.len().cast(pl.Int64).alias("count"))
        .filter(pl.col("count") > 1)
        .sort("agg_trade_id")
    )


def find_price_outliers(
    trades: pl.DataFrame, max_deviation: float = MAX_PRICE_DEVIATION
) -> pl.DataFrame:
    """Find trades priced beyond 20% of the median price of their own UTC minute.

    Returns:
        The offending trades with ``minute_median`` alongside.
    """
    minute = pl.col("ts_ms") // MINUTE_MS
    return trades.with_columns(pl.col("price").median().over(minute).alias("minute_median")).filter(
        (pl.col("price") / pl.col("minute_median") - 1).abs() > max_deviation
    )


def find_missing_days(present: list[date], symbol: str, start: date, end: date) -> list[date]:
    """List calendar days in ``[start, end]`` with no data for ``symbol``."""
    if end < start:
        raise ValueError(f"{symbol}: end {end} is before start {start}")
    have = set(present)
    span = (end - start).days + 1
    return [day for n in range(span) if (day := start + timedelta(days=n)) not in have]


def drop_repeated_trades(
    trades: pl.DataFrame, prev: DayCarry | None = None
) -> tuple[pl.DataFrame, int]:
    """Remove trades the archive repeats, keeping the first copy of each.

    Two kinds of repeat are removed: rows identical in every column to an earlier row,
    and rows whose ``agg_trade_id`` is at or below the previous day's last id (the
    start of a day repeating the end of the day before). Two rows that share an id but
    differ in content are left alone, so the duplicate check still flags them.

    Returns:
        The repaired frame, in the original order, and the number of rows removed.
    """
    repaired = trades.unique(maintain_order=True)
    if prev is not None:
        repaired = repaired.filter(pl.col("agg_trade_id") > prev.last_agg_trade_id)
    return repaired, trades.height - repaired.height


def check_day(
    trades: pl.DataFrame, symbol: str, day: date, day_start_ms: int, prev: DayCarry | None = None
) -> dict[str, object]:
    """Run the per-day checks and return one :data:`DAY_STATS_SCHEMA` row.

    A repeated id counts once per extra copy. An id at or below the previous day's
    last id also counts as a duplicate. ``missing_agg_trade_ids`` (ids skipped in the
    sequence) is recorded for information and does not exclude a day.
    """
    if trades.is_empty():
        raise ValueError(f"{symbol} {day}: no trades")
    ids = trades["agg_trade_id"]
    first_id, last_id = int(ids.min()), int(ids.max())
    duplicates = trades.height - ids.n_unique()
    missing_ids = (last_id - first_id + 1) - ids.n_unique()
    if prev is not None:
        if first_id <= prev.last_agg_trade_id:
            duplicates += 1
        else:
            missing_ids += first_id - prev.last_agg_trade_id - 1

    gaps = find_gaps(
        trades,
        prev_last_ts_ms=prev.last_ts_ms if prev else None,
        day_end_ms=day_start_ms + DAY_MS,
    )
    ordered = trades.sort("ts_ms", "agg_trade_id")
    return {
        "symbol": symbol,
        "date": day,
        "row_count": trades.height,
        "first_ts_ms": int(ordered["ts_ms"][0]),
        "last_ts_ms": int(ordered["ts_ms"][-1]),
        "first_agg_trade_id": first_id,
        "last_agg_trade_id": last_id,
        "last_price": float(ordered["price"][-1]),
        "gaps_over_60s": gaps.height,
        "max_gap_seconds": float(gaps["gap_seconds"].max() or 0.0),
        "duplicate_trade_ids": int(duplicates),
        "price_outliers": find_price_outliers(trades).height,
        "missing_agg_trade_ids": int(missing_ids),
        "duplicate_rows_removed": 0,
    }


def day_stats_frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    """Build a typed day-stats frame from :func:`check_day` rows."""
    return pl.DataFrame(rows, schema=DAY_STATS_SCHEMA).sort("symbol", "date")


def with_current_columns(stats: pl.DataFrame) -> pl.DataFrame:
    """Add any day-stats column an older file lacks (as zero) and fix the column order."""
    missing = [name for name in DAY_STATS_SCHEMA if name not in stats.columns]
    stats = stats.with_columns(pl.lit(0, DAY_STATS_SCHEMA[name]).alias(name) for name in missing)
    return stats.select(list(DAY_STATS_SCHEMA))


def carry_from(stats: pl.DataFrame) -> DayCarry | None:
    """The carry for the day after the last row of a day-stats frame."""
    if stats.is_empty():
        return None
    last = stats.sort("date").row(-1, named=True)
    return DayCarry(last["last_ts_ms"], last["last_agg_trade_id"], last["last_price"])


def day_qualities(
    stats: pl.DataFrame,
    windows: dict[str, tuple[date, date]],
    *,
    gap_rule: bool = True,
    keep_days: dict[tuple[str, date], tuple[str, str]] | None = None,
) -> list[DayQuality]:
    """Turn day stats into one :class:`DayQuality` per symbol-day, missing days included.

    Args:
        stats: Day stats for any number of symbols.
        windows: Expected first and last day per symbol; days outside it are ignored.
        gap_rule: Whether a gap over 60 seconds excludes a day. Off for thinly traded
            contracts, where a quiet minute is normal.
        keep_days: Exceptions, ``(symbol, day) -> (check name, reason)``: that check
            does not exclude that day.
    """
    keep_days = keep_days or {}
    always_waived = frozenset() if gap_rule else frozenset({"gaps_over_60s"})
    results: list[DayQuality] = []
    for symbol, (start, end) in sorted(windows.items()):
        rows = stats.filter(
            (pl.col("symbol") == symbol) & pl.col("date").is_between(start, end, closed="both")
        )
        for row in rows.iter_rows(named=True):
            check, reason = keep_days.get((symbol, row["date"]), (None, None))
            results.append(
                DayQuality(
                    symbol=symbol,
                    day=row["date"],
                    gaps_over_60s=row["gaps_over_60s"],
                    duplicate_trade_ids=row["duplicate_trade_ids"],
                    price_outliers=row["price_outliers"],
                    missing=False,
                    waived=always_waived | ({check} if check else set()),
                    kept_reason=reason,
                    duplicate_rows_removed=row.get("duplicate_rows_removed") or 0,
                )
            )
        for day in find_missing_days(rows["date"].to_list(), symbol, start, end):
            results.append(DayQuality(symbol, day, 0, 0, 0, missing=True))
    return sorted(results, key=lambda r: (r.symbol, r.day))


def excluded_days_frame(results: list[DayQuality]) -> pl.DataFrame:
    """The excluded symbol-days with the reason for each, as a frame."""
    rows = [
        {
            "symbol": r.symbol,
            "date": r.day,
            "missing": r.missing,
            "gaps_over_60s": r.gaps_over_60s,
            "duplicate_trade_ids": r.duplicate_trade_ids,
            "price_outliers": r.price_outliers,
        }
        for r in results
        if r.excluded
    ]
    schema = {
        "symbol": pl.String,
        "date": pl.Date,
        "missing": pl.Boolean,
        "gaps_over_60s": pl.Int64,
        "duplicate_trade_ids": pl.Int64,
        "price_outliers": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema).sort("symbol", "date")


def write_quality_report(
    results: list[DayQuality], out_path: Path, *, title: str, gap_rule: bool = True
) -> Path:
    """Write the quality report: a summary per symbol and every excluded symbol-day.

    The excluded days are also written beside it as ``<name>_excluded_days.csv``.
    Days kept by a named exception and days repaired by removing repeated trades are
    listed in their own sections.

    Returns:
        Path of the written Markdown report, intended to be committed.
    """
    excluded = excluded_days_frame(results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    excluded.write_csv(out_path.with_name(out_path.stem + "_excluded_days.csv"))

    gap_note = (
        ""
        if gap_rule
        else " The gap check is reported but does not exclude a day here: these "
        "contracts trade thinly and a quiet minute is normal."
    )
    lines = [
        f"# {title}",
        "",
        "Checks per symbol-day on the aggTrades tape: a silence between trades of more "
        f"than {MAX_GAP_SECONDS} seconds, a repeated trade ID, a price more than "
        f"{MAX_PRICE_DEVIATION:.0%} from the median of its minute, and a day with no data. "
        "A day failing an applied check is excluded from the study. Trades the archive "
        "repeats are removed before the checks run." + gap_note,
        "",
        "## Summary",
        "",
        "| Symbol | Days expected | Days excluded | Missing | With gaps | "
        "With duplicate IDs | With price outliers | Repaired | Kept by exception |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for symbol in sorted({r.symbol for r in results}):
        rows = [r for r in results if r.symbol == symbol]
        lines.append(
            f"| {symbol} | {len(rows)} | {sum(r.excluded for r in rows)} "
            f"| {sum(r.missing for r in rows)} "
            f"| {sum(r.gaps_over_60s > 0 for r in rows)} "
            f"| {sum(r.duplicate_trade_ids > 0 for r in rows)} "
            f"| {sum(r.price_outliers > 0 for r in rows)} "
            f"| {sum(r.duplicate_rows_removed > 0 for r in rows)} "
            f"| {sum(r.kept_by_exception for r in rows)} |"
        )

    kept = [r for r in results if r.kept_by_exception]
    lines += ["", "## Days kept by exception", ""]
    if kept:
        lines += [
            "| Symbol | Date | Check not applied | Count | Reason |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in kept:
            for name in r.failed_checks:
                if name in r.waived and (gap_rule or name != "gaps_over_60s"):
                    lines.append(
                        f"| {r.symbol} | {r.day} | {name} | {getattr(r, name)} | {r.kept_reason} |"
                    )
    else:
        lines.append("None.")

    repaired = [r for r in results if r.duplicate_rows_removed > 0]
    lines += ["", "## Repaired days", ""]
    if repaired:
        lines += [
            "Repeated trades were removed, keeping the first copy of each.",
            "",
            "| Symbol | Date | Rows removed | Still excluded |",
            "| --- | --- | --- | --- |",
        ]
        for r in repaired:
            still = "yes" if r.excluded else ""
            lines.append(f"| {r.symbol} | {r.day} | {r.duplicate_rows_removed} | {still} |")
    else:
        lines.append("None.")

    lines += ["", "## Excluded days", ""]
    if excluded.is_empty():
        lines.append("None.")
    else:
        lines += [
            "| Symbol | Date | Missing | Gaps over 60 s | Duplicate IDs | Price outliers |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in excluded.iter_rows(named=True):
            lines.append(
                f"| {row['symbol']} | {row['date']} | {'yes' if row['missing'] else ''} "
                f"| {row['gaps_over_60s'] or ''} | {row['duplicate_trade_ids'] or ''} "
                f"| {row['price_outliers'] or ''} |"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path
