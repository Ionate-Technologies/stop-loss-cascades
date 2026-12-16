"""The released dataset: derived tables only, never raw Binance files (PRD Stage 7)."""

from __future__ import annotations

import shutil
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from stop_loss_cascades.backtest import build as rule_build
from stop_loss_cascades.config import ProjectConfig
from stop_loss_cascades.data import parquet, pipeline
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.data.pipeline import Store
from stop_loss_cascades.events.build import processed_file
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.holdout.store import RESULTS
from stop_loss_cascades.levels.types import LevelType

CARD = Path("docs/dataset_card.md")
PERIODS = ("development", "holdout")


def closed_levels(levels: pl.DataFrame, end: date, swing_watch_days: int) -> pl.DataFrame:
    """Levels that had expired when the study ended, and the fixed round numbers.

    A level still active then could be read as a current one, so it is left out. Swing
    levels carry no expiry in the level table; the study stops watching them after
    ``swing_watch_days``, which is filled in here.
    """
    is_swing = pl.col("level_type") == LevelType.SWING_4H.value
    watched = pl.col("available_from") + swing_watch_days * parquet.DAY_MS
    expiry = pl.when(is_swing).then(pl.min_horizontal("valid_until", watched))
    levels = levels.with_columns(expiry.otherwise(pl.col("valid_until")).alias("valid_until"))
    end_ms = parquet.day_start_ms(end + timedelta(days=1))
    is_round = pl.col("level_type") == LevelType.ROUND_NUMBER.value
    return levels.filter(is_round | (pl.col("valid_until") <= end_ms))


def _read(store: Store, folder: Path) -> pl.DataFrame:
    """Every Parquet file under ``folder``, joined."""
    frames = []
    for path in store.list(folder):
        local = store.fetch(path)
        assert local is not None
        frames.append(pl.read_parquet(local))
    if not frames:
        raise ValueError(f"nothing found under {folder}")
    return pl.concat(frames, how="diagonal_relaxed")


def _both_periods(store: Store, symbols: list[str], dataset: str) -> pl.DataFrame:
    """A per-asset dataset of the development period and the holdout, marked by period."""
    roots = (store.root / pipeline.PROCESSED / Market.USD_M.value, store.root.joinpath(*RESULTS))
    return pl.concat(
        [
            _read(store, root / dataset / f"symbol={symbol}").with_columns(
                pl.lit(period).alias("period")
            )
            for period, root in zip(PERIODS, roots, strict=True)
            for symbol in symbols
        ],
        how="diagonal_relaxed",
    )


def _one_file(store: Store, *parts: str) -> pl.DataFrame:
    frames = []
    for period, path in zip(
        PERIODS,
        (processed_file(store, "um", *parts), store.root.joinpath(*RESULTS, *parts)),
        strict=True,
    ):
        local = store.fetch(path)
        if local is None:
            raise ValueError(f"{path} is missing")
        frames.append(pl.read_parquet(local).with_columns(pl.lit(period).alias("period")))
    return pl.concat(frames, how="diagonal_relaxed")


def tables(store: Store, config: ProjectConfig, runs: Path) -> dict[str, pl.DataFrame]:
    """Every released table by name."""
    symbols = [s.symbol for s in config.assets.symbols]
    events = _both_periods(store, symbols, "events")
    trades = _both_periods(store, symbols, rule_build.DATASET)
    levels = pl.concat(
        _read(store, pipeline.processed_dir(store, Market.USD_M, "levels", s)) for s in symbols
    )
    manifest = store.fetch(store.root / pipeline.PROCESSED / "manifest.parquet")
    if manifest is None:
        raise ValueError("the file manifest is missing; run build-manifest first")
    return {
        # the first version of the rule's trades is left out: `rule_trades` replaces it
        "events": events.select(pl.exclude("^trade_.*$")).sort("symbol", "ts_ms", "event_id"),
        "controls": _both_periods(store, symbols, "controls").sort("symbol", "event_id", "ts_ms"),
        "levels": closed_levels(
            levels,
            config.assets.window.holdout_end,
            EventParams.from_config(config).swing_watch_days,
        ).sort("symbol", "level_type", "available_from", "price"),
        "rule_trades": trades.filter(~pl.col("scenario").str.starts_with("match_")).sort(
            "scenario", "symbol", "ts_ms", "event_id"
        ),
        "predictions": _one_file(store, "classifier_predictions", "predictions.parquet"),
        "policy_episodes": _one_file(store, "policy_results", "episodes.parquet"),
        "runs": pl.read_parquet(runs / "registry.parquet"),
        "manifest": pl.read_parquet(manifest),
    }


def build(
    store: Store, config: ProjectConfig, runs: Path, out: Path, reports: Path, card: Path = CARD
) -> dict[str, int]:
    """Write the dataset folder: one Parquet file per table, the result CSVs and the card.

    Returns:
        Rows per table.
    """
    rows = {}
    for name, table in tables(store, config, runs).items():
        parquet.write_parquet(table, out / "data" / f"{name}.parquet")
        rows[name] = table.height
    for path in sorted(reports.rglob("*.csv")):
        target = out / "results" / path.relative_to(reports)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    shutil.copyfile(card, out / "README.md")
    return rows
