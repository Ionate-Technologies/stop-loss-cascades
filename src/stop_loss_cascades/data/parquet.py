"""Raw zip reading and Parquet conversion (PRD Stages 0-1).

Reads verified raw zips without unpacking them to disk and writes Parquet with
timestamps as UTC epoch milliseconds. Trades are streamed and split by UTC date, so a
multi-gigabyte monthly file never has to fit in memory. Also builds the dense
1-second table (aggressive buy and sell volume, last price, open interest, funding)
and the manifest rows (file hash, row count, build commit).
"""

from __future__ import annotations

import io
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from stop_loss_cascades.data.checksum import sha256_file

DAY_MS = 86_400_000
SECOND_MS = 1_000
COMPRESSION = "zstd"

AGG_TRADES_SCHEMA: dict[str, pl.DataType] = {
    "agg_trade_id": pl.Int64(),
    "price": pl.Float64(),
    "qty": pl.Float64(),
    "first_trade_id": pl.Int64(),
    "last_trade_id": pl.Int64(),
    "ts_ms": pl.Int64(),
    "is_buyer_maker": pl.Boolean(),
}
"""Columns and types of an aggTrades frame. ``ts_ms`` is the trade time, UTC ms."""

KLINES_COLUMNS: tuple[str, ...] = (
    "open_time_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time_ms",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
)
"""Columns kept from a 1m kline file (the trailing ``ignore`` column is dropped)."""

METRICS_COLUMNS: tuple[str, ...] = (
    "ts_ms",
    "open_interest",
    "open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)
"""Columns of a metrics frame; ``ts_ms`` is the 5-minute ``create_time``, UTC ms."""

ONE_SECOND_COLUMNS: tuple[str, ...] = (
    "ts_ms",
    "buy_volume",
    "sell_volume",
    "buy_notional",
    "sell_notional",
    "trade_count",
    "last_price",
    "high_price",
    "low_price",
    "open_interest",
    "funding_rate",
)
"""Columns of the 1-second aggregate table (``ts_ms`` is the bucket start, UTC ms).

``buy_notional`` and ``sell_notional`` are the sums of price x quantity of aggressive
buys and sells, so ``notional / volume`` is that side's VWAP for the second.
``high_price`` and ``low_price`` are null in a second with no trade."""

OPEN_INTEREST_MAX_AGE_MS = 15 * 60 * 1000
"""An open-interest reading older than this is not carried forward (left null)."""

_MS_RANGE = (10**12, 10**13)
"""Plausible epoch-millisecond range (2001 to 2286); guards against other units."""


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """One manifest row for a built Parquet file."""

    path: str
    sha256: str
    row_count: int
    build_commit: str


def day_of(ts_ms: int) -> date:
    """UTC calendar day of an epoch-millisecond timestamp."""
    return datetime.fromtimestamp(ts_ms / 1000, UTC).date()


def day_start_ms(day: date) -> int:
    """Epoch milliseconds of 00:00 UTC on ``day``."""
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * 1000


def _single_csv(archive: zipfile.ZipFile, zip_name: str) -> str:
    members = archive.namelist()
    if len(members) != 1 or not members[0].lower().endswith(".csv"):
        raise ValueError(f"expected exactly one CSV in {zip_name}")
    return members[0]


def _read_zip_csv(zip_path: Path) -> tuple[bytes, bool]:
    """Return the CSV bytes of a single-member zip and whether it has a header row."""
    with zipfile.ZipFile(zip_path) as archive:
        data = archive.read(_single_csv(archive, zip_path.name))
    return data, not data[:1].isdigit()


def _check_ms(ts_ms: int, zip_name: str) -> None:
    if not _MS_RANGE[0] <= ts_ms < _MS_RANGE[1]:
        raise ValueError(f"{zip_name}: timestamp {ts_ms} is not epoch milliseconds")


def read_agg_trades_zip(zip_path: Path) -> pl.DataFrame:
    """Read one raw aggTrades zip into a frame, in memory.

    Archive files hold a single CSV. Newer files carry a header row
    (``agg_trade_id,price,quantity,...,transact_time,is_buyer_maker``) and older ones
    do not; both are read into the same columns.

    Args:
        zip_path: Checksum-verified raw aggTrades zip.

    Returns:
        Frame with the columns and types of :data:`AGG_TRADES_SCHEMA`, in file order.

    Raises:
        ValueError: If the zip does not hold exactly one CSV file.
    """
    data, has_header = _read_zip_csv(zip_path)
    return pl.read_csv(
        io.BytesIO(data),
        has_header=has_header,
        new_columns=list(AGG_TRADES_SCHEMA),
        schema_overrides=list(AGG_TRADES_SCHEMA.values()),
    )


def split_agg_trades_zip(zip_path: Path, out_dir: Path) -> dict[date, Path]:
    """Stream one raw aggTrades zip into one Parquet file per UTC date.

    The CSV is read in blocks straight from the zip, so memory use stays bounded
    whatever the file size. Rows keep their file order.

    Args:
        zip_path: Checksum-verified raw aggTrades zip (daily or monthly).
        out_dir: Directory to write ``date=YYYY-MM-DD/part.parquet`` files under.

    Returns:
        Written file per date, in date order.

    Raises:
        ValueError: If the zip does not hold exactly one CSV, or a timestamp is not
            in epoch milliseconds.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    arrow_types = {
        "agg_trade_id": pa.int64(),
        "price": pa.float64(),
        "qty": pa.float64(),
        "first_trade_id": pa.int64(),
        "last_trade_id": pa.int64(),
        "ts_ms": pa.int64(),
        "is_buyer_maker": pa.bool_(),
    }
    schema = pa.schema(list(arrow_types.items()))
    writers: dict[int, pq.ParquetWriter] = {}
    paths: dict[date, Path] = {}
    try:
        with zipfile.ZipFile(zip_path) as archive:
            member = _single_csv(archive, zip_path.name)
            with archive.open(member) as raw:
                has_header = not raw.peek(1)[:1].isdigit()
                reader = pacsv.open_csv(
                    raw,
                    read_options=pacsv.ReadOptions(
                        column_names=list(arrow_types),
                        skip_rows=1 if has_header else 0,
                        block_size=64 << 20,
                    ),
                    convert_options=pacsv.ConvertOptions(column_types=arrow_types),
                )
                for batch in reader:
                    if batch.num_rows == 0:
                        continue
                    table = pa.Table.from_batches([batch], schema=schema)
                    days = pc.divide(table["ts_ms"], DAY_MS)
                    for day_index in pc.unique(days).to_pylist():
                        if day_index not in writers:
                            _check_ms(day_index * DAY_MS, zip_path.name)
                            day = day_of(day_index * DAY_MS)
                            path = out_dir / f"date={day.isoformat()}" / "part.parquet"
                            path.parent.mkdir(parents=True, exist_ok=True)
                            writers[day_index] = pq.ParquetWriter(
                                path, schema, compression=COMPRESSION
                            )
                            paths[day] = path
                        writers[day_index].write_table(table.filter(pc.equal(days, day_index)))
    finally:
        for writer in writers.values():
            writer.close()
    return dict(sorted(paths.items()))


def read_klines_zip(zip_path: Path) -> pl.DataFrame:
    """Read one raw 1m kline zip into a frame with :data:`KLINES_COLUMNS`.

    Files come with or without a header row; both give the same frame.
    """
    data, has_header = _read_zip_csv(zip_path)
    frame = pl.read_csv(
        io.BytesIO(data),
        has_header=has_header,
        new_columns=[*KLINES_COLUMNS, "ignore"],
        schema_overrides=[
            pl.Int64,
            pl.Float64,
            pl.Float64,
            pl.Float64,
            pl.Float64,
            pl.Float64,
            pl.Int64,
            pl.Float64,
            pl.Int64,
            pl.Float64,
            pl.Float64,
            pl.Int64,
        ],
    ).select(KLINES_COLUMNS)
    if not frame.is_empty():
        _check_ms(frame["open_time_ms"][0], zip_path.name)
    return frame


def read_metrics_zip(zip_path: Path) -> pl.DataFrame:
    """Read one raw daily metrics zip into a frame with :data:`METRICS_COLUMNS`.

    ``create_time`` (UTC wall time) becomes ``ts_ms``. Ratio columns that the archive
    leaves empty in older files are null.
    """
    data, _ = _read_zip_csv(zip_path)
    raw = pl.read_csv(io.BytesIO(data), has_header=True, infer_schema=False)
    raw.columns = ["create_time", "symbol", *METRICS_COLUMNS[1:]]
    return raw.select(
        pl.col("create_time")
        .str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC")
        .dt.epoch("ms")
        .alias("ts_ms"),
        *[
            pl.col(name).replace("", None).cast(pl.Float64, strict=True)
            for name in METRICS_COLUMNS[1:]
        ],
    ).sort("ts_ms")


def read_liquidation_snapshot_zip(zip_path: Path) -> pl.DataFrame:
    """Read one raw daily liquidationSnapshot zip.

    Returns:
        Frame with ``time`` (UTC ms), ``side`` ("BUY"/"SELL"), ``price``,
        ``average_price``, ``original_quantity``, ``last_fill_quantity`` and
        ``accumulated_fill_quantity``, in file order.
    """
    data, _ = _read_zip_csv(zip_path)
    frame = pl.read_csv(io.BytesIO(data), has_header=True, infer_schema_length=10_000)
    return frame.select(
        pl.col("time").cast(pl.Int64),
        pl.col("side").cast(pl.String),
        pl.col("price").cast(pl.Float64),
        pl.col("average_price").cast(pl.Float64),
        pl.col("original_quantity").cast(pl.Float64),
        pl.col("last_fill_quantity").cast(pl.Float64),
        pl.col("accumulated_fill_quantity").cast(pl.Float64),
    )


def build_one_second_table(
    trades: pl.DataFrame,
    metrics: pl.DataFrame | None,
    funding: pl.DataFrame | None,
    *,
    day: date,
    prev_last_price: float | None = None,
) -> pl.DataFrame:
    """Aggregate one day of aggTrades into 86,400 one-second buckets.

    Every second of the day gets a row. Volumes, notionals and the trade count are zero
    in a second with no trade, the high and low are null, and the last price is carried
    forward (from ``prev_last_price`` before the first trade).

    Open interest and funding are joined backwards in time only: a bucket sees the
    latest 5-minute open-interest reading and the latest settled funding rate stamped
    at or before the bucket start, never a later one. An open-interest reading more
    than 15 minutes old is left null.

    Args:
        trades: The day's aggTrades (:data:`AGG_TRADES_SCHEMA`).
        metrics: Metrics with ``ts_ms`` and ``open_interest``, or None.
        funding: Funding with ``funding_time_ms`` and ``funding_rate``, or None.
        day: The UTC day the trades belong to.
        prev_last_price: Last trade price before this day, if known.

    Returns:
        Frame with :data:`ONE_SECOND_COLUMNS`. Aggressive buy volume is trades where
        the buyer is the taker (``is_buyer_maker`` false); sell volume the converse.
    """
    start = day_start_ms(day)
    buckets = (
        trades.sort("ts_ms", "agg_trade_id")
        .group_by((pl.col("ts_ms") // SECOND_MS * SECOND_MS).alias("ts_ms"), maintain_order=True)
        .agg(
            pl.col("qty").filter(~pl.col("is_buyer_maker")).sum().alias("buy_volume"),
            pl.col("qty").filter(pl.col("is_buyer_maker")).sum().alias("sell_volume"),
            (pl.col("price") * pl.col("qty"))
            .filter(~pl.col("is_buyer_maker"))
            .sum()
            .alias("buy_notional"),
            (pl.col("price") * pl.col("qty"))
            .filter(pl.col("is_buyer_maker"))
            .sum()
            .alias("sell_notional"),
            pl.len().cast(pl.Int64).alias("trade_count"),
            pl.col("price").last().alias("last_price"),
            pl.col("price").max().alias("high_price"),
            pl.col("price").min().alias("low_price"),
        )
    )
    grid = pl.DataFrame({"ts_ms": pl.int_range(start, start + DAY_MS, SECOND_MS, eager=True)})
    table = grid.join(buckets, on="ts_ms", how="left").with_columns(
        pl.col("buy_volume").fill_null(0.0),
        pl.col("sell_volume").fill_null(0.0),
        pl.col("buy_notional").fill_null(0.0),
        pl.col("sell_notional").fill_null(0.0),
        pl.col("trade_count").fill_null(0),
        pl.col("last_price").forward_fill(),
    )
    if prev_last_price is not None:
        table = table.with_columns(pl.col("last_price").fill_null(prev_last_price))

    if metrics is not None and not metrics.is_empty():
        readings = metrics.select("ts_ms", "open_interest").drop_nulls().sort("ts_ms")
        table = table.join_asof(
            readings, on="ts_ms", strategy="backward", tolerance=OPEN_INTEREST_MAX_AGE_MS
        )
    else:
        table = table.with_columns(pl.lit(None, pl.Float64).alias("open_interest"))

    if funding is not None and not funding.is_empty():
        rates = funding.select(pl.col("funding_time_ms").alias("ts_ms"), "funding_rate").sort(
            "ts_ms"
        )
        table = table.join_asof(rates, on="ts_ms", strategy="backward")
    else:
        table = table.with_columns(pl.lit(None, pl.Float64).alias("funding_rate"))

    return table.select(ONE_SECOND_COLUMNS)


def write_parquet(frame: pl.DataFrame, path: Path) -> Path:
    """Write a frame as zstd Parquet, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path, compression=COMPRESSION)
    return path


def parquet_row_count(path: Path) -> int:
    """Row count of a Parquet file, from its footer."""
    return pl.scan_parquet(path).select(pl.len()).collect().item()


def manifest_entry(path: Path, key: str, build_commit: str) -> ManifestEntry:
    """Describe one built file: storage key, sha256, row count and build commit."""
    return ManifestEntry(
        path=key,
        sha256=sha256_file(path),
        row_count=parquet_row_count(path),
        build_commit=build_commit,
    )


def write_manifest(entries: list[ManifestEntry], manifest_path: Path) -> pl.DataFrame:
    """Write manifest rows (file hash, row count, build commit) as Parquet.

    Returns:
        The manifest as a frame, one row per :class:`ManifestEntry`, sorted by path.
    """
    frame = pl.DataFrame(
        [asdict(entry) for entry in entries],
        schema={
            "path": pl.String,
            "sha256": pl.String,
            "row_count": pl.Int64,
            "build_commit": pl.String,
        },
    ).sort("path")
    write_parquet(frame, manifest_path)
    return frame


def current_commit(repo_root: Path | None = None) -> str:
    """Git commit hash of the checked-out code, or ``"unknown"`` outside a repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"
