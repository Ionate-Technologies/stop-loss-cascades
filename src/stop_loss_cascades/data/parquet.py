"""Raw zip reading (PRD Stage 0) and Parquet conversion (PRD Stage 1).

Reads a raw aggTrades zip into a frame without unpacking it to disk. Converts verified
raw zips to Parquet partitioned by ``symbol/date`` with timestamps as UTC epoch
milliseconds, builds the 1-second aggregate table (aggressive buy and sell volume,
last price, joined with open interest and funding), and writes a manifest per output
with file hash, row count and build commit.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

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

ONE_SECOND_COLUMNS: tuple[str, ...] = (
    "ts_ms",
    "buy_volume",
    "sell_volume",
    "last_price",
    "open_interest",
    "funding_rate",
)
"""Columns of the 1-second aggregate table (``ts_ms`` is the bucket start, UTC ms)."""


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """One manifest row for a built Parquet file."""

    path: str
    sha256: str
    row_count: int
    build_commit: str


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
    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1 or len(archive.namelist()) != 1:
            raise ValueError(f"expected exactly one CSV in {zip_path.name}")
        data = archive.read(members[0])

    has_header = not data[:1].isdigit()
    return pl.read_csv(
        io.BytesIO(data),
        has_header=has_header,
        new_columns=list(AGG_TRADES_SCHEMA),
        schema_overrides=list(AGG_TRADES_SCHEMA.values()),
    )


def zip_to_parquet(zip_path: Path, out_root: Path, dataset: str, symbol: str) -> list[Path]:
    """Convert one raw zip to Parquet under ``out_root/<dataset>/symbol=<s>/date=<d>/``.

    Args:
        zip_path: Checksum-verified raw zip.
        out_root: Root of processed storage.
        dataset: Archive dataset name (see ``data.download.Dataset``).
        symbol: Perpetual symbol.

    Returns:
        Paths of the Parquet files written. Timestamps are stored as UTC milliseconds.
    """
    raise NotImplementedError("TODO(Stage 1): raw zip -> Parquet partitioned by symbol/date")


def build_one_second_table(
    trades: pl.LazyFrame, metrics: pl.LazyFrame, funding: pl.LazyFrame
) -> pl.LazyFrame:
    """Aggregate aggTrades into 1-second buckets and join open interest and funding.

    Args:
        trades: aggTrades with ``ts_ms``, ``price``, ``qty`` and ``is_buyer_maker``.
        metrics: 5-minute metrics carrying open interest, forward-filled onto buckets
            only from the interval's publication time onwards.
        funding: Funding history, applied from each ``funding_time_ms``.

    Returns:
        Lazy frame with :data:`ONE_SECOND_COLUMNS`. Aggressive buy volume is trades
        where the buyer is the taker; aggressive sell volume the converse.
    """
    raise NotImplementedError("TODO(Stage 1): 1-second aggregate table joined with OI + funding")


def write_manifest(
    parquet_paths: list[Path], manifest_path: Path, build_commit: str
) -> pl.DataFrame:
    """Write the manifest of built files: file hash, row count and build commit.

    Args:
        parquet_paths: Files to describe.
        manifest_path: Where to write the manifest (Parquet).
        build_commit: Git commit hash of the code that built the files.

    Returns:
        The manifest as a frame (one row per :class:`ManifestEntry`).
    """
    raise NotImplementedError("TODO(Stage 1): manifest with sha256, row count, build commit")
