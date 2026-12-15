"""Public data download (PRD Stages 0-1).

Builds archive URLs on data.binance.vision for aggTrades, 1m klines, metrics and
liquidationSnapshot, downloads one file into raw
storage untouched, and fetches funding history from the public, unauthenticated
``fundingRate`` REST endpoint. No API keys are used and no orders are placed.

The study runs on USD-M futures (``futures/um``). The archive publishes
liquidationSnapshot for coin-margined contracts only (``futures/cm``), so that tree is
also addressable, for the liquidation-proxy validation alone.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from datetime import date
from enum import StrEnum
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import polars as pl

BASE_URL = "https://data.binance.vision"
"""Root of Binance's public data archive."""

ARCHIVE_ROOT = "data/futures"
"""Path of the futures trees under :data:`BASE_URL`; the market folder follows."""

FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
"""Public funding-rate history endpoint. It takes no API key."""

FUNDING_PAGE_LIMIT = 1000
"""Largest page the funding endpoint returns."""

KLINE_INTERVAL = "1m"
TIMEOUT_SECONDS = 60
USER_AGENT = "stop-loss-cascades-research"
ATTEMPTS = 4
RETRY_WAIT_SECONDS = 5.0
"""Wait before the first retry; doubled on each further attempt."""

_SYMBOL = re.compile(r"[A-Z0-9]+(_[A-Z0-9]+)?")
_DAILY_ONLY = frozenset({"metrics", "liquidationSnapshot"})


class Dataset(StrEnum):
    """Archive datasets used by the study."""

    AGG_TRADES = "aggTrades"
    KLINES_1M = "klines"
    METRICS = "metrics"
    LIQUIDATION_SNAPSHOT = "liquidationSnapshot"


class Market(StrEnum):
    """Futures tree of the archive."""

    USD_M = "um"
    COIN_M = "cm"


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
    market: Market = Market.USD_M,
    checksum: bool = False,
) -> str:
    """Build the data.binance.vision URL for one archive file.

    Args:
        dataset: Which archive dataset to address.
        symbol: Contract symbol, e.g. ``"BTCUSDT"`` or coin-margined ``"BTCUSD_PERP"``.
        day: The UTC day (daily files) or any day in the month (monthly files).
        frequency: Daily or monthly file.
        market: USD-M (default) or coin-margined tree.
        checksum: If true, return the URL of the published ``.CHECKSUM`` sibling.

    Returns:
        The full HTTPS URL under ``futures/<market>``. Klines use the ``1m`` interval folder.

    Raises:
        ValueError: If the symbol is not a plain contract name, or a monthly file is
            requested for a dataset the archive publishes daily only.
    """
    if not _SYMBOL.fullmatch(symbol):
        raise ValueError(f"symbol must be a contract name like BTCUSDT, got {symbol!r}")
    if frequency is Frequency.MONTHLY and dataset.value in _DAILY_ONLY:
        raise ValueError(f"{dataset.value} is published as daily files only")

    stamp = day.strftime("%Y-%m-%d" if frequency is Frequency.DAILY else "%Y-%m")
    if dataset is Dataset.KLINES_1M:
        folder = f"{dataset.value}/{symbol}/{KLINE_INTERVAL}"
        name = f"{symbol}-{KLINE_INTERVAL}-{stamp}.zip"
    else:
        folder = f"{dataset.value}/{symbol}"
        name = f"{symbol}-{dataset.value}-{stamp}.zip"
    url = f"{BASE_URL}/{ARCHIVE_ROOT}/{market.value}/{frequency.value}/{folder}/{name}"
    return f"{url}.CHECKSUM" if checksum else url


def raw_path(url: str, raw_dir: Path) -> Path:
    """Where an archive URL is stored under raw storage, mirroring the archive layout.

    Args:
        url: Archive URL from :func:`archive_url`.
        raw_dir: Root of raw storage.

    Returns:
        ``raw_dir`` joined with the URL path after ``data/``.

    Raises:
        ValueError: If the URL is not under a futures tree of the public archive.
    """
    relative = url.removeprefix(f"{BASE_URL}/data/")
    parts = relative.split("/")
    in_tree = url.startswith(f"{BASE_URL}/data/") and parts[0] == "futures"
    if not in_tree or len(parts) < 3 or parts[1] not in set(Market) or ".." in parts:
        raise ValueError(f"not a data.binance.vision futures URL: {url}")
    return raw_dir.joinpath(*relative.split("/"))


def download_file(url: str, raw_dir: Path, *, overwrite: bool = False) -> Path:
    """Download one archive zip into raw storage, unmodified.

    The bytes are streamed to a ``.part`` file and renamed once complete, so a
    half-written download never looks like a finished file. Network failures and
    HTTP 429 or 5xx answers are retried with a doubling wait; other HTTP errors,
    including 404, are raised at once.

    Args:
        url: Public archive URL from :func:`archive_url`.
        raw_dir: Directory (mirroring the archive layout) to store the zip in.
        overwrite: Re-download even if the file already exists.

    Returns:
        Path of the stored zip. Callers verify it with ``data.checksum`` afterwards.
    """
    destination = raw_path(url, raw_dir)
    if destination.exists() and not overwrite:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urlopen(request, timeout=TIMEOUT_SECONDS) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            partial.replace(destination)
            break
        except OSError as exc:
            partial.unlink(missing_ok=True)
            if attempt == ATTEMPTS or not _is_transient(exc):
                raise
            time.sleep(RETRY_WAIT_SECONDS * 2 ** (attempt - 1))
    return destination


def _is_transient(exc: OSError) -> bool:
    """True for errors worth retrying: network failures, HTTP 429 and HTTP 5xx."""
    if isinstance(exc, HTTPError):
        return exc.code == 429 or exc.code >= 500
    return True


def is_missing(exc: BaseException) -> bool:
    """True if the archive answered 404, i.e. it does not publish that file."""
    return isinstance(exc, HTTPError) and exc.code == 404


def month_starts(first: date, last: date) -> list[date]:
    """First day of every calendar month that overlaps ``first``..``last``."""
    months: list[date] = []
    cursor = first.replace(day=1)
    while cursor <= last:
        months.append(cursor)
        cursor = date(cursor.year + cursor.month // 12, cursor.month % 12 + 1, 1)
    return months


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
    if not _SYMBOL.fullmatch(symbol):
        raise ValueError(f"symbol must be upper-case letters and digits, got {symbol!r}")

    times: list[int] = []
    rates: list[float] = []
    cursor = start_ms
    while cursor < end_ms:
        query = urlencode(
            {
                "symbol": symbol,
                "startTime": cursor,
                "endTime": end_ms - 1,  # the endpoint's endTime is inclusive
                "limit": FUNDING_PAGE_LIMIT,
            }
        )
        request = Request(f"{FUNDING_URL}?{query}", headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            page = json.load(response)
        for row in page:
            times.append(int(row["fundingTime"]))
            rates.append(float(row["fundingRate"]))
        if len(page) < FUNDING_PAGE_LIMIT:
            break
        cursor = times[-1] + 1

    return pl.DataFrame(
        {"symbol": [symbol] * len(times), "funding_time_ms": times, "funding_rate": rates},
        schema={"symbol": pl.String, "funding_time_ms": pl.Int64, "funding_rate": pl.Float64},
    )
