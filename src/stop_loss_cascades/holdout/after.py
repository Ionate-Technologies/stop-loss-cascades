"""After the holdout: robustness splits and the Deflated Sharpe Ratio (PRD Stage 6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.backtest import build as rule_build
from stop_loss_cascades.backtest.flags import HARDENED
from stop_loss_cascades.config import ProjectConfig, load_config
from stop_loss_cascades.data import pipeline
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.data.pipeline import Store
from stop_loss_cascades.eval import regimes, registry, reports, robustness
from stop_loss_cascades.eval.deflated_sharpe import deflate_best
from stop_loss_cascades.eval.folds import Split
from stop_loss_cascades.events import build
from stop_loss_cascades.events.study import ALL
from stop_loss_cascades.holdout.run import Workspace, study_settings
from stop_loss_cascades.rl import evaluate, gap, train

STAGE = "robustness"
TITLES = {
    "effect": ("Move after a break, events minus controls (median bps)", "difference", "n_events"),
    "fixed_rule": ("Fixed rule after costs (mean bps per trade)", "mean_net_bps", "n_trades"),
    "exploit_gap": ("Exploit gap (bps per episode)", "gap_bps", "episodes"),
}


def _controls(store: Store, symbols: list[str]) -> pl.DataFrame:
    frames = []
    for symbol in symbols:
        folder = pipeline.processed_dir(store, Market.USD_M, "controls", symbol)
        local = store.fetch(folder / "controls.parquet")
        if local is None:
            raise ValueError(f"{symbol}: no controls found")
        frames.append(pl.read_parquet(local))
    return pl.concat(frames)


def _episodes(store: Store) -> pl.DataFrame:
    path = build.processed_file(store, "um", "policy_results", "episodes.parquet")
    local = store.fetch(path)
    if local is None:
        raise ValueError("no policy results found; run evaluate and holdout first")
    return pl.read_parquet(local)


def split_tables(
    store: Store, episodes: pl.DataFrame, days: pl.DataFrame, config: ProjectConfig
) -> dict[str, pl.DataFrame]:
    """The three robustness tables of one period."""
    symbols = [s.symbol for s in config.assets.symbols]
    settings, horizon = study_settings(config), config.events.horizons.primary_min
    events = build.load_dataset(store, Market.USD_M, "events", symbols)
    events = regimes.add_regime(events, days)
    trades = build.load_dataset(store, Market.USD_M, rule_build.DATASET, symbols)
    main = episodes.filter(
        pl.col("variant").is_in(["A", "B"])
        & pl.col("mode").is_in([gap.HARDENED_MODE, gap.NAIVE_MODE])
    )
    return {
        "effect": robustness.effect_table(events, _controls(store, symbols), horizon, settings),
        "fixed_rule": robustness.rule_table(events, trades, settings),
        "exploit_gap": robustness.gap_table(regimes.add_regime(main, days)),
    }


def daily_by_run(
    episodes: pl.DataFrame, config: ProjectConfig, split: Split = Split.TEST
) -> dict[str, np.ndarray]:
    """Daily results of every run on the hardened backtester."""
    hard = episodes.filter(pl.col("mode") == gap.HARDENED_MODE)
    return {
        str(run): gap.daily_results(own, config, split)[ALL]
        for (run,), own in hard.group_by("run_id", maintain_order=True)
    }


def tuning_episodes(
    config: ProjectConfig, cache: Path, runs: Path, workers: int, config_dir: Path | None
) -> pl.DataFrame:
    """The tuning runs played again on their validation period."""
    jobs = [
        evaluate.EvalJob(
            s.run_id, s.variant, s.fold, s.seed, Split.TUNE, gap.HARDENED_MODE, HARDENED, cache,
            runs / s.run_id / train.MODEL_FILE,
        )
        for s in train.tuning_runs(config)
    ]  # fmt: skip
    return pl.concat(evaluate.run_jobs(jobs, workers, config_dir), how="vertical_relaxed")


def run(
    store: Store,
    space: Workspace,
    cache: Path,
    runs: Path,
    workers: int,
    out: Path,
    *,
    rehearsal: bool = False,
) -> Path:
    """Write ``reports/robustness/``: the splits of both periods and the DSR.

    In a rehearsal the unseen episodes belong to runs already counted, and they are not
    added to the trials.
    """
    config, unseen = load_config(space.config_dir), space.open()
    window = config.assets.window
    days = pl.concat(
        regimes.label_days(
            pipeline.load_month_parts(store, Market.USD_M, "klines", s.symbol),
            s.symbol,
            window.data_start,
            window.development_end,
        )
        for s in config.assets.symbols
    )
    known, new = _episodes(store), _episodes(unseen)
    tables: dict[str, pl.DataFrame] = {}
    for period, source, episodes in (("development", store, known), ("holdout", unseen, new)):
        for name, table in split_tables(source, episodes, days, config).items():
            part = table.select(pl.lit(period).alias("period"), pl.all())
            tables[name] = pl.concat([tables[name], part]) if name in tables else part

    tuned = tuning_episodes(config, cache, runs, workers, space.config_dir)
    trials = daily_by_run(tuned, config, Split.TUNE) | daily_by_run(known, config)
    if not rehearsal:
        trials |= daily_by_run(new, config)
    logged = registry.read_registry(runs / "registry.parquet")
    if rehearsal:
        logged = logged.filter(pl.col("stage") != "final")
    unmatched = set(logged["run_id"]) ^ set(trials)
    if unmatched:
        raise ValueError(f"runs without a result or not logged: {sorted(unmatched)}")
    deflated = deflate_best(trials)
    tables["deflated_sharpe"] = pl.DataFrame([deflated])
    stage = f"{STAGE}_rehearsal" if rehearsal else STAGE
    for name, table in tables.items():
        reports.write_table(table, stage, name, out)
    return _write(out, stage, tables, deflated)


def _cells(row: dict, value: str, count: str, end: str) -> list[str]:
    found = row[f"{value}{end}"]
    if found is None:
        return ["", "", ""]
    low, high = row[f"ci_lower{end}"], row[f"ci_upper{end}"]
    return [f"{found:+.1f}", f"{low:+.1f} to {high:+.1f}", f"{row[f'{count}{end}']:,}"]


def _write(out: Path, stage: str, tables: dict[str, pl.DataFrame], deflated: dict) -> Path:
    lines = [
        "# Robustness",
        "",
        "Generated by `slc robustness`. Historical research only; not trading advice. The "
        "splits and the regimes were fixed in [docs/decisions.md](../../docs/decisions.md) "
        "before the holdout was run. They are descriptive: the intervals are not corrected for "
        "the number of rows.",
    ]
    for name, (title, value, count) in TITLES.items():
        lines += [
            "",
            f"## {title}",
            "",
            "| Split | Group | Development | 95% CI | n | Holdout | 95% CI | n |",
            "|---|---|---|---|---|---|---|---|",
        ]
        table = tables[name]
        both = table.filter(pl.col("period") == "development").join(
            table.filter(pl.col("period") == "holdout"),
            on=["split", "group"],
            how="left",
            suffix="_new",
            maintain_order="left",
        )
        for r in both.iter_rows(named=True):
            split, group = ("all", "all") if r["split"] == ALL else (r["split"], r["group"])
            cells = [split, group, *_cells(r, value, count, ""), *_cells(r, value, count, "_new")]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Deflated Sharpe Ratio",
        "",
        f"{deflated['trials']} runs were tried. The best on the hardened backtester is "
        f"`{deflated['best_run']}`, with an annual Sharpe ratio of "
        f"{deflated['sharpe_annual']:.2f} over {deflated['days']} days. The best of that many "
        "runs without any skill would be expected to reach "
        f"{deflated['expected_best_by_luck_daily'] * 365**0.5:.2f}. The Deflated Sharpe Ratio, "
        "the probability that the best run's true Sharpe ratio is above that benchmark, is "
        f"**{deflated['deflated_sharpe_ratio']:.3f}**. Without allowing for the number tried, "
        "the probability that it is above zero is "
        f"{deflated['probability_above_zero']:.3f}. Many runs lose steadily, which spreads the "
        "Sharpe ratios and raises the benchmark.",
        "",
    ]
    path = reports.report_dir(stage, out) / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path
