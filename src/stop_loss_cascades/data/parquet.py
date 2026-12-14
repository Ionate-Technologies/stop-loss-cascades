"""Raw zip to Parquet conversion (PRD Stage 1).

Converts verified raw zips to Parquet partitioned by ``symbol/date`` with timestamps
as UTC epoch milliseconds, builds the 1-second aggregate table (aggressive buy and
sell volume, last price, joined with open interest and funding), and writes a
manifest per output with file hash, row count and build commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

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
