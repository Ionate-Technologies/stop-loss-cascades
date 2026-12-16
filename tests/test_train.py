"""PPO runs, evaluation of policies and the run registry (PRD Stage 5)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from stop_loss_cascades.backtest.flags import HARDENED, NAIVE, Flaw, single_flaw
from stop_loss_cascades.config import load_config
from stop_loss_cascades.data.parquet import day_start_ms
from stop_loss_cascades.eval import registry
from stop_loss_cascades.eval.folds import Split, split_window
from stop_loss_cascades.rl import evaluate, train
from stop_loss_cascades.rl.env import CascadeEnv
from stop_loss_cascades.rl.episode_cache import (
    EVENTS_FILE,
    FUNDING_FILE,
    MARKET_FILE,
    TAPE_FILES,
    EpisodeCache,
)
from test_env import COSTS, FLAT, LONG, SHORT, SHORT_WITH_STOP, cache_of, path, play, random_tape

CONFIG = load_config()


def save(cache: EpisodeCache, folder: Path) -> Path:
    folder.mkdir()
    cache.events.write_parquet(folder / EVENTS_FILE)
    cache.market.tofile(folder / MARKET_FILE)
    for (file, dtype), values in zip(TAPE_FILES.values(), cache.tape, strict=True):
        values.astype(dtype).tofile(folder / file)
    pl.DataFrame({"symbol": ["T"], "ts_ms": [0], "rate": [0.0]}).write_parquet(
        folder / FUNDING_FILE
    )
    return folder


# ----------------------------------------------------------------------- what is run


def test_the_plan_of_runs() -> None:
    runs = train.training_runs(CONFIG)
    assert len(runs) == CONFIG.total_runs + train.CONTROL_RUNS == 64
    assert len({r.run_id for r in runs}) == 64
    assert all(r.split == Split.TRAIN and r.total_steps == 5_000_000 for r in runs)
    assert train.variant_flaws(CONFIG, "A") == NAIVE
    assert train.variant_flaws(CONFIG, "B") == train.variant_flaws(CONFIG, "B20") == HARDENED
    assert train.variant_flaws(CONFIG, "C7") == single_flaw(Flaw.OPTIMISTIC_INTRABAR)
    assert train.variant_universe(CONFIG, "B") is None
    assert train.variant_universe(CONFIG, "C6") is not None


def test_final_runs_train_on_the_development_period_only() -> None:
    runs = train.final_runs(CONFIG)
    assert [r.run_id for r in runs] == [f"{v}-final-seed{s}" for v in "AB" for s in range(5)]
    assert not {r.run_id for r in runs} & {r.run_id for r in train.training_runs(CONFIG)}
    assert all(r.params == train.training_runs(CONFIG)[0].params for r in runs)
    fold = CONFIG.folds.fold(runs[0].fold)
    days = split_window(fold, runs[0].split, CONFIG.folds.embargo_days)
    assert days == (date(2022, 1, 1), date(2026, 5, 30))
    assert split_window(fold, Split.TEST, 1) == (date(2026, 6, 1), date(2026, 11, 30))


def test_tuning_stays_in_the_budget_and_off_the_validation_period() -> None:
    runs = train.tuning_runs(CONFIG)
    assert len(runs) == 20
    assert len({r.params for r in runs}) == 20
    assert runs[0].params == train.Hyperparameters.from_config(CONFIG.ppo)
    assert runs == train.tuning_runs(CONFIG)
    assert {(r.variant, r.fold, r.split) for r in runs} == {("B", 1, Split.TUNE_TRAIN)}


def test_the_plans_configuration_is_kept_on_a_tie() -> None:
    runs = train.tuning_runs(CONFIG)[:3]
    assert train.choose(runs, [0.0, 0.005, -1.0], 0.01) is runs[0]
    assert train.choose(runs, [0.0, 0.5, 2.0], 0.01) is runs[2]


def test_split_cache_holds_the_split_only() -> None:
    days = [date(2023, 6, 29), date(2023, 6, 30), date(2023, 7, 1), date(2024, 1, 1)]
    cache = cache_of(
        *(random_tape(i, 10.0) for i in range(4)), ts_ms=[day_start_ms(d) for d in days]
    )
    sizes = [len(train.split_cache(cache, CONFIG, 1, s)) for s in Split]
    assert dict(zip(Split, sizes, strict=True)) == {
        Split.TRAIN: 3,
        Split.TEST: 1,
        Split.TUNE_TRAIN: 1,
        Split.TUNE: 1,
    }


# ------------------------------------------------------------------------- training


def test_a_run_learns_an_obvious_market_and_is_logged_once(tmp_path) -> None:
    """Price falls 1% in every training episode: a trained policy must end up short."""
    tape = path({0: 100.0, **{m * 60_000: 100.0 - m / 30 for m in range(1, 60)}})
    ts = [day_start_ms(date(2022, 3, 1 + i)) for i in range(4)]
    cache = cache_of(*[tape] * 4, ts_ms=ts, event_id=list("abcd"))
    folder = save(cache, tmp_path / "cache")
    params = replace(train.Hyperparameters.from_config(CONFIG.ppo), reward_scale=0.1)
    spec = train.RunSpec("B", 1, 0, Split.TRAIN, params, 60_000)
    done = list(train.run_all([spec], folder, tmp_path / "runs", workers=1))
    assert done == ["B-fold1-seed0"]
    out = tmp_path / "runs" / spec.run_id
    curve = pl.read_csv(out / train.CURVE_FILE)
    assert curve["net_bps"][-1] > curve["net_bps"][0]
    policy = evaluate.load_policy(out / train.MODEL_FILE)
    result = evaluate.play(policy, EpisodeCache.open(folder), HARDENED)
    assert result["net_bps"].mean() > 100

    log = tmp_path / "registry.parquet"
    for _ in range(2):
        train.register("train", spec, tmp_path / "runs", {"net_bps": 1.0}, log)
    logged = registry.read_registry(log)
    assert logged.height == 1
    row = logged.row(0, named=True)
    assert (row["variant"], row["fold"], row["seed"]) == ("B", 1, 0)
    assert json.loads(row["config_json"])["reward_scale"] == 0.1


def test_a_failed_run_is_reported(tmp_path) -> None:
    spec = train.tuning_runs(CONFIG)[0]
    with pytest.raises(RuntimeError, match="tune-00"):
        list(train.run_all([spec], tmp_path / "missing", tmp_path / "runs", workers=1))


def test_registry_never_replaces_a_run(tmp_path) -> None:
    record = registry.RunRecord("a", "train", "B", "{}", 0, 1, "abc", 5, "{}")
    log = tmp_path / "runs" / "registry.parquet"
    assert registry.read_registry(log).is_empty()
    registry.append_run(record, log)
    registry.append_run(replace(record, run_id="b"), log)
    with pytest.raises(ValueError, match="already"):
        registry.append_run(record, log)
    assert registry.read_registry(log)["run_id"].to_list() == ["a", "b"]


# ----------------------------------------------------------------------- evaluation


def test_events_inside_a_running_episode_of_the_same_asset_are_skipped() -> None:
    minute = 60_000
    events = pl.DataFrame(
        {
            "event_id": list("abcde"),
            "symbol": ["X", "X", "Y", "X", "X"],
            "break_ms": [70 * minute, 0, 30 * minute, 59 * minute, 60 * minute],
        }
    )
    # in time order X has breaks at 0, 59, 60 and 70 minutes: 0 and 60 are played
    assert evaluate.one_at_a_time(events).tolist() == [False, True, True, False, True]


def test_batched_play_equals_one_episode_at_a_time() -> None:
    tapes = [random_tape(i, 300.0) for i in range(3)]
    cache = cache_of(*tapes, ts_ms=[0, 1, 2], event_id=list("abc"), adv=1e6)

    def policy(obs: np.ndarray) -> np.ndarray:
        step = np.round(obs[:, -2] * 240).astype(int)
        return np.select([step < 40, step < 100], [SHORT, LONG], FLAT)

    actions = [SHORT] * 40 + [LONG] * 60 + [FLAT]
    for flaws in (HARDENED, NAIVE):
        table = evaluate.play(policy, cache, flaws)
        assert table["event_id"].to_list() == list("abc")
        for i in range(3):
            _, alone = play(CascadeEnv(cache, flaws), actions, event=i)
            for name in ("net_bps", "gross_bps", "orders"):
                assert table[name][i] == pytest.approx(alone[name])
        assert table["action_2"].to_list() == [40] * 3
        # down-breaks: short is with the break; the flip shows up one step later at most
        assert table["steps_with"].to_list() == pytest.approx([40] * 3, abs=1)
        assert table["steps_against"].to_list() == pytest.approx([60] * 3, abs=1)
        assert table["positions"].to_list() == [2] * 3


def test_stops_are_counted_and_a_trace_follows_the_episode() -> None:
    cache = cache_of(path({0: 100.0, 20_000: 100.2}), ts_ms=[0], event_id=["a"])

    def policy(obs: np.ndarray) -> np.ndarray:
        return np.where(obs[:, -2] < 0.008, SHORT_WITH_STOP, FLAT)

    table = evaluate.play(policy, cache, HARDENED)
    assert table["stopped"][0] == 1
    steps = evaluate.trace(policy, cache, 0, HARDENED)
    assert steps.height == 241
    assert steps["net_bps"][-1] == pytest.approx(table["net_bps"][0])
    assert steps["position"].min() == pytest.approx(-1.0, abs=0.01)
    assert COSTS.taker_fee_bps == 5.0


def test_tuning_command_end_to_end(tmp_path, monkeypatch) -> None:
    """Two short configurations, trained, scored on the validation period and reported."""
    from typer.testing import CliRunner

    from stop_loss_cascades.cli import app

    first_two = train.tuning_runs(CONFIG)[:2]
    monkeypatch.setattr(train, "tuning_runs", lambda config: first_two)
    days = [date(2022, 3, 1), date(2022, 4, 1), date(2023, 8, 1), date(2023, 9, 1)]
    tapes = [random_tape(i, 100.0) for i in range(4)]
    cache = cache_of(*tapes, ts_ms=[day_start_ms(d) for d in days], event_id=list("abcd"))
    folder = save(cache, tmp_path / "cache")
    result = CliRunner().invoke(
        app,
        ["tune-rl", "--cache", str(folder), "--runs", str(tmp_path / "runs"), "--steps", "4096",
         "--workers", "2", "--out", str(tmp_path / "reports")],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    table = pl.read_csv(tmp_path / "reports" / "stage5" / "tuning.csv")
    assert table["run_id"].to_list() == ["tune-00", "tune-01"]
    assert table["chosen"].sum() == 1
    assert table["validation_episodes"].max() <= 2
    assert not (tmp_path / "runs" / "registry.parquet").exists()  # shortened runs do not count
