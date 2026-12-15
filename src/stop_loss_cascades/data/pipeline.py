"""Stage 1 build steps: raw zips to Parquet, the 1-second table, checks and manifest.

Each step handles one symbol-month and is safe to run again: it finishes by writing a
small manifest part, and a month whose manifest part already exists is skipped. Files
live under one work folder that mirrors the bucket layout::

    raw/futures/<market>/...                                  raw zips, as downloaded
    processed/<market>/trades/symbol=<s>/date=<d>/part.parquet
    processed/<market>/one_second/symbol=<s>/date=<d>/part.parquet
    processed/<market>/klines/symbol=<s>/month=<m>/part.parquet
    processed/<market>/metrics/symbol=<s>/month=<m>/part.parquet
    processed/um/levels/symbol=<s>/levels.parquet
    processed/_quality/<market>/<s>/<m>.parquet               per-day check results
    processed/_manifest/<market>/<dataset>/<s>/<m>.parquet    manifest parts
    processed/manifest.parquet                                all parts joined

With a bucket attached, inputs missing locally are fetched from S3, outputs are
uploaded, and local copies are removed once a month is done.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from stop_loss_cascades.data import parquet, quality, storage
from stop_loss_cascades.data.download import Dataset, Frequency, Market, archive_url, raw_path

PROCESSED = "processed"
RAW = "raw"


@dataclass
class Store:
    """A work folder, optionally backed by the project bucket."""

    root: Path
    client: Any = None
    bucket: str = ""
    prefix: str = ""

    @property
    def remote(self) -> bool:
        return self.client is not None

    def key(self, path: Path) -> str:
        return storage.key_for(path, self.root, self.prefix)

    def exists(self, path: Path) -> bool:
        if path.exists():
            return True
        return self.remote and storage.object_exists(self.client, self.bucket, self.key(path))

    def fetch(self, path: Path) -> Path | None:
        """Return ``path`` if it is available, downloading it from S3 if needed."""
        if path.exists():
            return path
        if self.remote and storage.object_exists(self.client, self.bucket, self.key(path)):
            return storage.download_file(self.client, self.bucket, self.key(path), path)
        return None

    def publish(self, path: Path) -> None:
        if self.remote:
            storage.upload_file(self.client, path, self.bucket, self.key(path))

    def discard(self, *paths: Path) -> None:
        """Remove local copies when the bucket holds the files."""
        if self.remote:
            for path in paths:
                path.unlink(missing_ok=True)

    def list(self, folder: Path) -> list[Path]:
        """Every file under ``folder``, locally and in the bucket."""
        found = {p for p in folder.rglob("*") if p.is_file()} if folder.exists() else set()
        if self.remote:
            base = self.prefix.strip("/") + "/"
            for key in storage.list_keys(self.client, self.bucket, self.key(folder) + "/"):
                found.add(self.root.joinpath(*key.removeprefix(base).split("/")))
        return sorted(found)


def month_label(month: date) -> str:
    return f"{month:%Y-%m}"


def days_in_month(month: date) -> list[date]:
    first = month.replace(day=1)
    following = date(first.year + first.month // 12, first.month % 12 + 1, 1)
    return [first + timedelta(days=n) for n in range((following - first).days)]


def processed_dir(store: Store, market: Market, dataset: str, symbol: str) -> Path:
    return store.root / PROCESSED / market.value / dataset / f"symbol={symbol}"


def manifest_part(store: Store, market: Market, dataset: str, symbol: str, month: date) -> Path:
    name = f"{month_label(month)}.parquet"
    return store.root / PROCESSED / "_manifest" / market.value / dataset / symbol / name


def quality_part(store: Store, market: Market, symbol: str, month: date) -> Path:
    name = f"{month_label(month)}.parquet"
    return store.root / PROCESSED / "_quality" / market.value / symbol / name


def _raw_zip(store: Store, dataset: Dataset, market: Market, symbol: str, day: date,
             frequency: Frequency) -> Path:  # fmt: skip
    url = archive_url(dataset, symbol, day, frequency, market=market)
    return raw_path(url, store.root / RAW)


def _finish(store: Store, part: Path, outputs: list[Path], commit: str) -> None:
    """Upload outputs, write and upload the manifest part, then drop local copies."""
    entries = [parquet.manifest_entry(path, store.key(path), commit) for path in outputs]
    for path in outputs:
        store.publish(path)
    parquet.write_manifest(entries, part)
    store.publish(part)
    store.discard(*outputs)


def build_klines_month(store: Store, market: Market, symbol: str, month: date, commit: str) -> str:
    """Convert one monthly 1m kline zip to Parquet. Returns ``built``/``skipped``/``missing``."""
    part = manifest_part(store, market, "klines", symbol, month)
    if store.exists(part):
        return "skipped"
    zip_local = _raw_zip(store, Dataset.KLINES_1M, market, symbol, month, Frequency.MONTHLY)
    had_zip = zip_local.exists()
    if store.fetch(zip_local) is None:
        return "missing"
    frame = parquet.read_klines_zip(zip_local).sort("open_time_ms")
    out = processed_dir(store, market, "klines", symbol) / f"month={month_label(month)}"
    out = parquet.write_parquet(frame, out / "part.parquet")
    _finish(store, part, [out], commit)
    if not had_zip:
        store.discard(zip_local)
    return "built"


def build_metrics_month(store: Store, market: Market, symbol: str, month: date, commit: str) -> str:
    """Join one month of daily metrics zips into one Parquet file."""
    part = manifest_part(store, market, "metrics", symbol, month)
    if store.exists(part):
        return "skipped"
    frames: list[pl.DataFrame] = []
    for day in days_in_month(month):
        zip_local = _raw_zip(store, Dataset.METRICS, market, symbol, day, Frequency.DAILY)
        had_zip = zip_local.exists()
        if store.fetch(zip_local) is None:
            continue  # the archive has no file for this day
        frames.append(parquet.read_metrics_zip(zip_local))
        if not had_zip:
            store.discard(zip_local)
    if not frames:
        return "missing"
    frame = pl.concat(frames).unique("ts_ms", keep="first").sort("ts_ms")
    out = processed_dir(store, market, "metrics", symbol) / f"month={month_label(month)}"
    out = parquet.write_parquet(frame, out / "part.parquet")
    _finish(store, part, [out], commit)
    return "built"


def load_month_parts(store: Store, market: Market, dataset: str, symbol: str) -> pl.DataFrame:
    """Read every monthly Parquet part of a small dataset (klines, metrics) for a symbol."""
    files = [
        path
        for path in store.list(processed_dir(store, market, dataset, symbol))
        if path.name == "part.parquet"
    ]
    frames = []
    for path in files:
        had = path.exists()
        local = store.fetch(path)
        if local is None:
            continue
        frames.append(pl.read_parquet(local))
        if not had:
            store.discard(local)
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames)


def load_funding(store: Store, symbol: str) -> pl.DataFrame | None:
    """Read the funding history of a USD-M symbol from raw storage, if present."""
    folder = store.root / RAW / "futures" / Market.USD_M.value / "fundingRate" / symbol
    files = [path for path in store.list(folder) if path.suffix == ".parquet"]
    frames = []
    for path in files:
        had = path.exists()
        local = store.fetch(path)
        if local is not None:
            frames.append(pl.read_parquet(local))
            if not had:
                store.discard(local)
    if not frames:
        return None
    return pl.concat(frames).unique("funding_time_ms", keep="first").sort("funding_time_ms")


def previous_carry(
    store: Store, market: Market, symbol: str, month: date
) -> quality.DayCarry | None:
    """The carry from the month before ``month``, read from its quality part."""
    previous = (month.replace(day=1) - timedelta(days=1)).replace(day=1)
    part = quality_part(store, market, symbol, previous)
    had = part.exists()
    local = store.fetch(part)
    if local is None:
        return None
    carry = quality.carry_from(pl.read_parquet(local))
    if not had:
        store.discard(local)
    return carry


def build_trades_month(
    store: Store,
    market: Market,
    symbol: str,
    month: date,
    commit: str,
    *,
    metrics: pl.DataFrame | None,
    funding: pl.DataFrame | None,
    carry: quality.DayCarry | None,
    force: bool = False,
) -> tuple[str, quality.DayCarry | None]:
    """Build trades, the 1-second table and the day checks for one symbol-month.

    Args:
        metrics: All converted metrics for the symbol (for open interest), or None.
        funding: Funding history for the symbol, or None.
        carry: State after the previous month's last trade, if known.
        force: Rebuild the month even if it is already built.

    Returns:
        The status (``built``/``skipped``/``missing``) and the carry for the next month.
    """
    part = manifest_part(store, market, "trades", symbol, month)
    stats_path = quality_part(store, market, symbol, month)
    if store.exists(part) and not force:
        had = stats_path.exists()
        local = store.fetch(stats_path)
        next_carry = quality.carry_from(pl.read_parquet(local)) if local else carry
        if local and not had:
            store.discard(local)
        return "skipped", next_carry

    zip_local = _raw_zip(store, Dataset.AGG_TRADES, market, symbol, month, Frequency.MONTHLY)
    had_zip = zip_local.exists()
    if store.fetch(zip_local) is None:
        return "missing", carry

    trades_dir = processed_dir(store, market, "trades", symbol)
    seconds_dir = processed_dir(store, market, "one_second", symbol)
    day_files = parquet.split_agg_trades_zip(zip_local, trades_dir)
    if not had_zip:
        store.discard(zip_local)
    outside = [day for day in day_files if (day.year, day.month) != (month.year, month.month)]
    if outside:
        raise ValueError(f"{zip_local.name} holds trades outside its month: {outside}")

    rows: list[dict[str, object]] = []
    outputs: list[Path] = []
    for day, trades_path in day_files.items():
        trades, removed = quality.drop_repeated_trades(pl.read_parquet(trades_path), carry)
        if trades.is_empty():
            trades_path.unlink()  # the whole file repeated the day before
            continue
        if removed:
            parquet.write_parquet(trades, trades_path)
        start = parquet.day_start_ms(day)
        rows.append(quality.check_day(trades, symbol, day, start, carry))
        rows[-1]["duplicate_rows_removed"] = removed
        seconds = parquet.build_one_second_table(
            trades,
            metrics,
            funding,
            day=day,
            prev_last_price=carry.last_price if carry else None,
        )
        seconds_path = seconds_dir / f"date={day.isoformat()}" / "part.parquet"
        outputs += [trades_path, parquet.write_parquet(seconds, seconds_path)]
        carry = quality.DayCarry(
            rows[-1]["last_ts_ms"], rows[-1]["last_agg_trade_id"], rows[-1]["last_price"]
        )

    parquet.write_parquet(quality.day_stats_frame(rows), stats_path)
    store.publish(stats_path)
    _finish(store, part, outputs, commit)
    return "built", carry


def build_manifest(store: Store) -> pl.DataFrame:
    """Join every manifest part into ``processed/manifest.parquet`` and upload it."""
    folder = store.root / PROCESSED / "_manifest"
    frames = []
    for path in store.list(folder):
        had = path.exists()
        local = store.fetch(path)
        if local is not None:
            frames.append(pl.read_parquet(local))
            if not had:
                store.discard(local)
    if not frames:
        raise ValueError("no manifest parts found; build some data first")
    manifest = pl.concat(frames).unique("path", keep="last").sort("path")
    target = store.root / PROCESSED / "manifest.parquet"
    parquet.write_parquet(manifest, target)
    store.publish(target)
    return manifest


def load_day_stats(store: Store, market: Market) -> pl.DataFrame:
    """Read every per-day check result for a market."""
    folder = store.root / PROCESSED / "_quality" / market.value
    frames = []
    for path in store.list(folder):
        had = path.exists()
        local = store.fetch(path)
        if local is not None:
            frames.append(quality.with_current_columns(pl.read_parquet(local)))
            if not had:
                store.discard(local)
    if not frames:
        return quality.day_stats_frame([])
    return pl.concat(frames).sort("symbol", "date")


def build_levels_symbol(
    store: Store, symbol: str, commit: str, *, step: float, max_multiple: int | None
) -> pl.DataFrame:
    """Build and store the level table of one USD-M symbol from its converted klines."""
    from stop_loss_cascades.levels.build import ROUND_NUMBER_MAX_MULTIPLE, build_level_table

    klines = load_month_parts(store, Market.USD_M, "klines", symbol)
    if klines.is_empty():
        raise ValueError(f"{symbol}: no converted klines found; run build-parquet first")
    klines = klines.unique("open_time_ms", keep="first").sort("open_time_ms")
    table = build_level_table(
        klines,
        symbol,
        round_number_step=step,
        round_number_max_multiple=max_multiple or ROUND_NUMBER_MAX_MULTIPLE,
    )
    out = processed_dir(store, Market.USD_M, "levels", symbol) / "levels.parquet"
    parquet.write_parquet(table, out)
    part = store.root / PROCESSED / "_manifest" / Market.USD_M.value / "levels" / symbol
    _finish(store, part / "all.parquet", [out], commit)
    return table
