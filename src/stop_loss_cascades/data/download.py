"""Public data download (PRD Stages 0-1).

Builds archive URLs on data.binance.vision for aggTrades, 1m klines, metrics and
liquidationSnapshot (USD-M futures, ``futures/um``), downloads one file into raw
storage untouched, and fetches funding history from the public, unauthenticated
``fundingRate`` REST endpoint. No API keys are used and no orders are placed.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path

import polars as pl

BASE_URL = "https://data.binance.vision"
"""Root of Binance's public data archive."""


class Dataset(StrEnum):
    """Archive datasets used by the study."""

    AGG_TRADES = "aggTrades"
    KLINES_1M = "klines"
    METRICS = "metrics"
    LIQUIDATION_SNAPSHOT = "liquidationSnapshot"


class Frequency(StrEnum):
    """Archive file granularity."""

    DAILY = "daily"
    MONTHLY = "monthly"


def archive_url(
    dataset: Dataset,
    symbol: str,
    day: date,
    frequency: Frequency = Frequency.DAILY,
    *,
    checksum: bool = False,
) -> str:
    """Build the data.binance.vision URL for one archive file.

    Args:
        dataset: Which archive dataset to address.
        symbol: Perpetual symbol, e.g. ``"BTCUSDT"``.
        day: The UTC day (daily files) or any day in the month (monthly files).
        frequency: Daily or monthly file.
        checksum: If true, return the URL of the published ``.CHECKSUM`` sibling.

    Returns:
        The full HTTPS URL under ``futures/um``. Klines use the ``1m`` interval folder.
    """
    raise NotImplementedError("TODO(Stage 0): build futures/um archive URLs incl. .CHECKSUM")


def download_file(url: str, raw_dir: Path, *, overwrite: bool = False) -> Path:
    """Download one archive zip into raw storage, unmodified.

    Args:
        url: Public archive URL from :func:`archive_url`.
        raw_dir: Directory (mirroring the archive layout) to store the zip in.
        overwrite: Re-download even if the file already exists.

    Returns:
        Path of the stored zip. Callers verify it with ``data.checksum`` afterwards.
    """
    raise NotImplementedError("TODO(Stage 0): download one raw zip to raw storage")


def fetch_funding_history(symbol: str, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Fetch funding-rate history from the public REST ``fundingRate`` endpoint.

    Args:
        symbol: Perpetual symbol.
        start_ms: Inclusive start, epoch milliseconds UTC.
        end_ms: Exclusive end, epoch milliseconds UTC.

    Returns:
        Frame with ``symbol``, ``funding_time_ms`` (UTC ms) and ``funding_rate``,
        paginating the endpoint until the range is covered.
    """
    raise NotImplementedError("TODO(Stage 0): page through the public fundingRate endpoint")
