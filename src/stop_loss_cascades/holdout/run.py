"""The whole study on one unseen period (PRD Stage 6).

Runs the development code, unchanged, on the holdout months: events, controls, the fixed
rule, the final classifiers and policies, and every table. The rehearsal runs the same
steps on months whose answers are already known.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import polars as pl

from stop_loss_cascades.backtest import build as rule_build
from stop_loss_cascades.backtest import rule
from stop_loss_cascades.backtest import study as rule_study
from stop_loss_cascades.backtest.costs import CostParams
from stop_loss_cascades.backtest.flags import HARDENED, NAIVE
from stop_loss_cascades.config import HOLDOUT_FOLD, ProjectConfig, load_config
from stop_loss_cascades.data import parquet, pipeline, quality, storage
from stop_loss_cascades.data.download import Market, month_starts
from stop_loss_cascades.eval.folds import Split, in_split
from stop_loss_cascades.events import build, controls, forced_flow, study
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.holdout.store import IsolatedStore
from stop_loss_cascades.models import classifier
from stop_loss_cascades.rl import episode_build, evaluate, gap, results
from stop_loss_cascades.rl.episode_cache import EpisodeCache
from stop_loss_cascades.rl.train import MODEL_FILE

SEED = 0
CACHE = "episode_cache"
REHEARSAL_FOLD = 4
REHEARSAL = (date(2026, 3, 1), date(2026, 5, 31))


@dataclass(frozen=True)
class Plan:
    """One run: the period, and the fold whose training data and models it uses."""

    name: str
    first: date
    last: date
    fold: int

    def run_id(self, variant: str, seed: int) -> str:
        middle = "final" if self.fold == HOLDOUT_FOLD else f"fold{self.fold}"
        return f"{variant}-{middle}-seed{seed}"


def holdout_plan(config: ProjectConfig) -> Plan:
    window = config.folds.holdout
    return Plan("holdout", window.test_start, window.test_end, HOLDOUT_FOLD)


def rehearsal_plan() -> Plan:
    return Plan("rehearsal", *REHEARSAL, REHEARSAL_FOLD)


@dataclass(frozen=True)
class Workspace:
    """How a worker process opens the isolated store."""

    root: Path
    bucket: str = ""
    region: str = ""
    prefix: str = ""
    config_dir: Path | None = None

    def open(self) -> IsolatedStore:
        client = storage.make_client(self.region) if self.bucket else None
        return IsolatedStore(self.root, client, self.bucket, self.prefix)

    def for_rehearsal(self) -> Workspace:
        """The same workspace in a folder of its own."""
        return replace(self, root=self.root / "rehearsal")


def excluded_days(
    store: pipeline.Store, config: ProjectConfig, symbols: list[str], last: date
) -> dict[str, set[date]]:
    """Days up to ``last`` that the quality checks drop or that are missing, per asset.

    Read once by the parent process: the assets share the files with the check results.
    """
    keep = {(k.symbol, k.date): (k.check, k.reason) for k in config.assets.quality.keep_days}
    stats, window = pipeline.load_day_stats(store, Market.USD_M), config.assets.window
    out = {}
    for symbol in symbols:
        checked = quality.day_qualities(
            stats,
            {symbol: (window.data_start, last)},
            gap_rule=config.assets.gap_rule_for("um", symbol),
            keep_days=keep,
        )
        out[symbol] = {r.day for r in checked if r.excluded}
    return out


def build_symbol(
    symbol: str, unusable: set[date], plan: Plan, space: Workspace, commit: str
) -> str:
    """Events, control candidates, fixed-rule trades and episodes of one asset."""
    config, store = load_config(space.config_dir), space.open()
    params = EventParams.from_config(config)
    table = pipeline.processed_dir(store, Market.USD_M, "levels", symbol) / "levels.parquet"
    local = store.fetch(table)
    if local is None:
        raise ValueError(f"{symbol}: no level table found; run build-levels first")
    levels = pl.read_parquet(local)
    funding = pipeline.load_funding(store, symbol)
    klines = pipeline.load_month_parts(store, Market.USD_M, "klines", symbol)
    scenarios, buffer = rule.scenarios(config.costs), params.break_buffer
    for month in month_starts(plan.first, plan.last):
        build.build_events_month(
            store, symbol, month, params, levels, funding, unusable, plan.first, plan.last, commit
        )
        rule_build.build_rule_month(
            store, symbol, month, scenarios, config.events.fixed_rule.chosen_retracement,
            buffer=buffer, horizon_ms=config.events.horizons.primary_min * 60_000,
            funding=funding, unusable=unusable, last_allowed=plan.last, commit=commit,
        )  # fmt: skip
        episode_build.build_episodes_month(
            store, symbol, month, buffer=buffer, costs=CostParams.from_config(config.costs),
            klines=klines, unusable=unusable, last_allowed=plan.last, commit=commit,
        )  # fmt: skip
    return symbol


def draw_all_controls(
    store: IsolatedStore, events: pl.DataFrame, symbols: list[str], params: EventParams
) -> pl.DataFrame:
    """Matched controls of every asset, saved beside the events."""
    drawn = []
    for symbol in symbols:
        own = events.filter(pl.col("symbol") == symbol)
        candidates = pipeline.load_month_parts(store, Market.USD_M, "candidates", symbol)
        drawn.append(controls.draw_controls(own, candidates, SEED, params))
        folder = pipeline.processed_dir(store, Market.USD_M, "controls", symbol)
        parquet.write_parquet(drawn[-1], folder / "controls.parquet")
    return pl.concat(drawn)


def predict(development: Path, unseen: Path, config: ProjectConfig, fold: int) -> pl.DataFrame:
    """Probabilities for the unseen events from classifiers fitted on the fold's training data."""
    known = classifier.break_features(EpisodeCache.open(development))
    inside = in_split(
        known["ts_ms"].to_numpy(), config.folds.fold(fold), Split.TRAIN, config.folds.embargo_days
    )
    train, test = known.filter(inside), classifier.break_features(EpisodeCache.open(unseen))
    return test.select("event_id", "symbol", "ts_ms", "label").with_columns(
        pl.lit(fold).alias("fold"),
        *(
            pl.Series(name, classifier.fit_predict(train, test, name, SEED))
            for name in classifier.MODELS
        ),
    )


def policy_jobs(
    config: ProjectConfig, plan: Plan, cache: Path, runs: Path
) -> list[evaluate.EvalJob]:
    """Variant A on both backtesters and B on the hardened one, every seed."""
    modes = {"A": {"hardened": HARDENED, "naive": NAIVE}, "B": {"hardened": HARDENED}}
    jobs = [
        evaluate.EvalJob(
            plan.run_id(variant, seed), variant, plan.fold, seed, Split.TEST, mode, flaws, cache,
            runs / plan.run_id(variant, seed) / MODEL_FILE,
        )
        for variant, chosen in modes.items()
        for seed in range(config.variants[variant].seeds)
        for mode, flaws in chosen.items()
    ]  # fmt: skip
    missing = sorted({j.run_id for j in jobs if not j.model.exists()})
    if missing:
        raise ValueError(f"not trained yet: {', '.join(missing)}")
    return jobs


def study_settings(config: ProjectConfig) -> study.StudySettings:
    statistics = config.folds.statistics
    fold = config.folds.fold(config.events.fixed_rule.choose_on_fold)
    return study.StudySettings(
        n_resamples=statistics.bootstrap.resamples,
        confidence=statistics.bootstrap.confidence_level,
        fdr=statistics.benjamini_hochberg_fdr,
        seed=SEED,
        rule_train_start=fold.train_start,
        rule_train_end=fold.train_end,
    )


def run(
    plan: Plan, space: Workspace, development: Path, runs: Path, workers: int, draws: int = 100
) -> tuple[dict[str, pl.DataFrame], dict[str, bool]]:
    """Every step of the study on the plan's period.

    Args:
        plan: Period and models.
        space: The isolated work folder.
        development: Episode cache of the development period, to fit the classifiers.
        runs: Folder of trained policies.
        workers: Processes to use.
        draws: Random-entry repetitions.

    Returns:
        The result tables by name, and whether each criterion is met.
    """
    config, store = load_config(space.config_dir), space.open()
    symbols = [s.symbol for s in config.assets.symbols]
    cache, commit, n = space.root / CACHE, parquet.current_commit(), len(symbols)
    jobs = policy_jobs(config, plan, cache, runs)  # a missing model fails before the build

    unusable = excluded_days(store, config, symbols, plan.last)
    with ProcessPoolExecutor(min(workers, n), mp_context=get_context("spawn")) as pool:
        days = [unusable[s] for s in symbols]
        list(pool.map(build_symbol, symbols, days, [plan] * n, [space] * n, [commit] * n))
    params, settings = EventParams.from_config(config), study_settings(config)
    events = build.load_dataset(store, Market.USD_M, "events", symbols).sort("symbol", "ts_ms")
    matched = draw_all_controls(store, events, symbols, params)
    episode_build.write_cache(store, symbols, cache)

    predictions = predict(development, cache, config, plan.fold)
    path = build.processed_file(store, "um", "classifier_predictions", "predictions.parquet")
    parquet.write_parquet(predictions, path)
    played = evaluate.run_jobs(jobs, workers, space.config_dir)
    episodes = pl.concat(played, how="vertical_relaxed")
    path = build.processed_file(store, "um", "policy_results", "episodes.parquet")
    parquet.write_parquet(episodes, path)

    statistics = (settings.n_resamples, settings.confidence, SEED)
    auc, *judged = classifier.auc_table(predictions, *statistics)
    h2, deciding = forced_flow.h2_table(events, *statistics)
    rq1 = study.rq1_table(events, matched, params, settings)
    rq4, avax_btc = study.rq4_table(events, matched, params, settings)
    trades = build.load_dataset(store, Market.USD_M, rule_build.DATASET, symbols)
    trades = trades.filter(~pl.col("scenario").str.starts_with("match_"))
    fixed_rule = rule_study.scenario_table(rule_study.one_position_at_a_time(trades), settings)
    exploit = gap.gap_table(episodes)
    dropped = [
        {"symbol": s, "date": day}
        for s in symbols
        for day in sorted(d for d in unusable[s] if d >= plan.first)
    ]
    tables = {
        "excluded_days": pl.DataFrame(dropped, schema={"symbol": pl.String, "date": pl.Date}),
        "event_counts": study.event_counts(events),
        "labels": study.label_table(events),
        "rq1": rq1,
        "horizons": study.horizon_table(events, matched, params, settings),
        "fixed_rule": fixed_rule,
        "rq2_auc": auc.filter(pl.col("fold") != 0),
        "rq2_auc_by_asset": classifier.asset_table(predictions),
        "h2": h2,
        "rq3_gap": exploit,
        "policies": gap.policy_table(episodes, config),
        "levels": gap.level_table(episodes),
        "baselines": results.baseline_table(store, episodes, cache, config, draws),
        "rq4": rq4,
        "rq4_avax_minus_btc": pl.DataFrame([avax_btc]),
    }
    hardened = (pl.col("scenario") == "hardened") & (pl.col("symbol") == study.ALL)
    verdicts = {
        "rq1_effect": rq1.row(0, named=True)["ci_lower"] > 0,
        "rq1_tradable": fixed_rule.filter(hardened)["mean_net_bps"][0] > 0,
        "rq2": classifier.rq2_passes(*judged),
        "h2": deciding.lower > 0,
        "rq3_gap_above_zero": exploit.row(0, named=True)["ci_lower"] > 0,
        "rq4_avax_above_btc": avax_btc["ci_lower"] > 0,
    }
    return tables, verdicts


def upload_results(space: Workspace, target: pipeline.Store, parts: tuple[str, ...]) -> int:
    """Copy what the run derived (not the trade cache) into the project store."""
    processed = space.root / pipeline.PROCESSED / Market.USD_M.value
    names = ("events", "controls", rule_build.DATASET, "classifier_predictions", "policy_results")
    sent = 0
    for name in names:
        for path in (p for p in (processed / name).rglob("*") if p.is_file()):
            out = target.root.joinpath(*parts, *path.relative_to(processed).parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(path.read_bytes())
            target.publish(out)
            sent += 1
    return sent
