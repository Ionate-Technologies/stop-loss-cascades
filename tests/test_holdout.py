"""Holdout isolation, the run-once rule, regimes, robustness and the DSR (PRD Stage 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm
from typer.testing import CliRunner

from stop_loss_cascades import cli
from stop_loss_cascades.backtest.flags import HARDENED, NAIVE
from stop_loss_cascades.config import load_config
from stop_loss_cascades.data import storage
from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms
from stop_loss_cascades.data.pipeline import Store
from stop_loss_cascades.eval import deflated_sharpe as dsr
from stop_loss_cascades.eval import regimes, robustness
from stop_loss_cascades.eval.folds import Split
from stop_loss_cascades.holdout import after
from stop_loss_cascades.holdout import run as holdout_run
from stop_loss_cascades.holdout.store import IsolatedStore, RunRecord
from stop_loss_cascades.rl import gap, train
from test_gap import episode_rows

CONFIG = load_config()


@dataclass
class FakeBucket:
    """The three S3 calls the store uses, on a dict."""

    objects: dict[str, bytes] = field(default_factory=dict)

    def attach(self, monkeypatch) -> FakeBucket:
        def download(client, bucket, key, path: Path) -> Path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.objects[key])
            return path

        monkeypatch.setattr(storage, "object_exists", lambda c, b, key: key in self.objects)
        monkeypatch.setattr(storage, "download_file", download)
        monkeypatch.setattr(
            storage, "list_keys", lambda c, b, p: sorted(k for k in self.objects if k.startswith(p))
        )
        monkeypatch.setattr(
            storage, "upload_file", lambda c, p, b, key: self.objects.update({key: p.read_bytes()})
        )
        return self


# ------------------------------------------------------------------------- isolation


def test_the_holdout_store_shares_market_data_and_nothing_else(tmp_path, monkeypatch) -> None:
    bucket = FakeBucket().attach(monkeypatch)
    shared = [
        "raw/futures/um/fundingRate/BTCUSDT/f.parquet",
        "processed/_quality/um/BTCUSDT/2026-06.parquet",
        "processed/um/trades/symbol=BTCUSDT/date=2026-06-01/part.parquet",
        "processed/um/levels/symbol=BTCUSDT/levels.parquet",
    ]
    private = [
        "processed/um/events/symbol=BTCUSDT/month=2026-05/part.parquet",
        "processed/um/policy_results/episodes.parquet",
        "processed/_manifest/um/events/BTCUSDT/2026-05.parquet",
    ]
    for name in shared + private:
        bucket.objects[f"p/{name}"] = b"development"
    store = IsolatedStore(tmp_path, client=object(), bucket="b", prefix="p")
    for name in shared:
        path = tmp_path / name
        assert store.exists(path) and path in store.list(path.parent)
        assert store.fetch(path) == path
        store.discard(path)
        assert not path.exists()
    before = dict(bucket.objects)
    for name in private:
        path = tmp_path / name
        assert not store.exists(path) and store.fetch(path) is None
        assert store.list(path.parent) == []
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"holdout")
        store.publish(path)
        store.discard(path)
        assert store.fetch(path) == path and store.list(path.parent) == [path]
    assert bucket.objects == before  # nothing derived is uploaded by the steps themselves


# -------------------------------------------------------------------------- run once


def test_a_finished_run_cannot_be_repeated_and_a_crash_is_listed(tmp_path, monkeypatch) -> None:
    FakeBucket().attach(monkeypatch)
    first = RunRecord(Store(tmp_path / "one", object(), "b", "p"))
    first.start("aaa")
    assert not first.finished
    other = RunRecord(Store(tmp_path / "two", object(), "b", "p"))  # another machine
    other.start("bbb")
    attempts = other.finish()
    assert [a["commit"] for a in attempts] == ["aaa", "bbb"]
    assert [a["finished_utc_ms"] is None for a in attempts] == [True, False]
    assert first.finished
    with pytest.raises(ValueError, match="already been run"):
        first.start("ccc")
    assert len(first.attempts()) == 2


def test_the_command_runs_once(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "git_tree_is_clean", lambda repo_root=None: True)
    calls = []

    def fake_run(plan, space, cache, runs, workers):
        calls.append((plan.name, space.root))
        return {}, {}

    monkeypatch.setattr(holdout_run, "run", fake_run)
    monkeypatch.setattr(
        "stop_loss_cascades.holdout.report.write", lambda *a: tmp_path / "README.md"
    )
    work = ["--work-dir", str(tmp_path)]
    app = CliRunner()
    for _ in range(2):
        assert app.invoke(cli.app, ["holdout", "--rehearse", *work]).exit_code == 0
    assert app.invoke(cli.app, ["holdout", "--confirm-frozen", *work]).exit_code == 0
    again = app.invoke(cli.app, ["holdout", "--confirm-frozen", *work])
    assert again.exit_code == 1 and "already been run" in again.output
    names = [name for name, _ in calls]
    assert names == ["rehearsal", "rehearsal", "holdout"]
    assert calls[0][1] != calls[2][1]  # a rehearsal never shares the holdout's folder


def test_plans_use_the_right_period_and_models(tmp_path) -> None:
    plan = holdout_run.holdout_plan(CONFIG)
    assert (plan.first, plan.last) == (date(2026, 6, 1), date(2026, 11, 30))
    rehearsal = holdout_run.rehearsal_plan()
    assert rehearsal.last <= CONFIG.assets.window.development_end
    assert rehearsal.first >= CONFIG.folds.fold(rehearsal.fold).test_start  # unseen by its models
    with pytest.raises(ValueError, match="not trained yet"):
        holdout_run.policy_jobs(CONFIG, plan, tmp_path, tmp_path)
    wanted = {r.run_id for r in train.final_runs(CONFIG)}
    for run_id in wanted:
        (tmp_path / run_id).mkdir()
        (tmp_path / run_id / train.MODEL_FILE).touch()
    jobs = holdout_run.policy_jobs(CONFIG, plan, tmp_path, tmp_path)
    assert {j.run_id for j in jobs} == wanted and len(jobs) == 15
    assert all(j.split == Split.TEST and j.fold == plan.fold for j in jobs)
    assert {(j.variant, j.mode, j.flaws) for j in jobs} == {
        ("A", "naive", NAIVE), ("A", "hardened", HARDENED), ("B", "hardened", HARDENED),
    }  # fmt: skip


# --------------------------------------------------------------------------- regimes


def klines_of(closes: np.ndarray, first: date) -> pl.DataFrame:
    """Two minutes a day, the second one at the day's close."""
    start = day_start_ms(first) + np.arange(len(closes)) * DAY_MS
    frames = [
        pl.DataFrame({"open_time_ms": start, "close": closes * 3.0}),
        pl.DataFrame({"open_time_ms": start + DAY_MS - 60_000, "close": closes}),
    ]
    return pl.concat(frames).sample(fraction=1.0, shuffle=True, seed=0)


def test_regime_measures_use_only_earlier_days() -> None:
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 120)))
    first = date(2024, 1, 1)
    table = regimes.daily_measures(klines_of(closes, first))
    at, zero = 50, day_start_ms(first) // DAY_MS
    row = table.filter(pl.col("day") == zero + at).row(0, named=True)
    assert row["return_30d"] == pytest.approx(np.log(closes[at - 1] / closes[at - 31]))
    steps = np.diff(np.log(closes[at - 31 : at]))
    assert row["volatility_30d"] == pytest.approx(steps.std(ddof=1))
    changed = closes.copy()
    changed[at:] *= 5
    again = regimes.daily_measures(klines_of(changed, first))
    assert again.filter(pl.col("day") == zero + at).row(0, named=True) == row
    assert table.filter(pl.col("day") < zero + 31)["return_30d"].null_count() == 31


def test_regime_labels_and_fixed_cut_points() -> None:
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 400) * np.repeat([0.4, 1.8], 200)))
    first = date(2023, 1, 1)
    last = first + timedelta(days=299)
    days = regimes.label_days(klines_of(closes, first), "X", first, last)
    inside = days.filter(pl.col("day") <= day_start_ms(last) // DAY_MS).drop_nulls()
    low, high = np.quantile(inside["return_30d"], [1 / 3, 2 / 3])
    wild = np.quantile(inside["volatility_30d"], 2 / 3)
    for r in days.drop_nulls().iter_rows(named=True):
        if low < r["return_30d"] <= high:
            want = "range"
        elif r["return_30d"] <= low and r["volatility_30d"] > wild:
            want = "crash"
        else:
            want = "trend"
        assert r["regime"] == want
    assert set(days["regime"].drop_nulls()) == {"range", "crash", "trend"}
    # later prices move neither the cut points nor the labels of earlier days
    later = closes.copy()
    later[300:] *= np.linspace(1, 9, 100)
    again = regimes.label_days(klines_of(later, first), "X", first, last)
    early = pl.col("day") <= day_start_ms(last) // DAY_MS
    assert again.filter(early).equals(days.filter(early))


# ------------------------------------------------------------------------ robustness


def test_exploit_gap_by_group() -> None:
    parts = []
    for symbol, regime, naive, hard in (
        ("BTCUSDT", "crash", 30, -10),
        ("AVAXUSDT", "range", 5, -1),
    ):
        for seed in range(3):
            parts += [
                episode_rows(v, mode, seed, [net + seed] * 4, symbol=symbol).with_columns(
                    pl.lit(regime).alias("regime")
                )
                for v, mode, net in (
                    ("A", "naive", naive), ("A", "hardened", hard), ("B", "hardened", -2),
                )
            ]  # fmt: skip
    table = robustness.gap_table(pl.concat(parts))
    found = {(r["split"], r["group"]): r for r in table.iter_rows(named=True)}
    assert found["regime", "crash"]["gap_bps"] == found["asset", "BTCUSDT"]["gap_bps"] == 40
    assert found["regime", "range"]["gap_bps"] == 6
    assert found["ALL", "ALL"]["gap_bps"] == pytest.approx(23)
    assert found["level type", "prev_day"]["episodes"] == 8  # a merged event is in both types
    assert found["level type", "round_number"]["episodes"] == 8
    assert found["asset", "AVAXUSDT"]["b_hardened_bps"] == pytest.approx(-1)


# --------------------------------------------------------------- deflated Sharpe ratio


def test_expected_best_of_many_unskilled_runs_matches_simulation() -> None:
    rng = np.random.default_rng(0)
    best = rng.normal(0, 0.05, (20_000, 94)).max(axis=1).mean()
    assert dsr.expected_max_sharpe(94, 0.05**2) == pytest.approx(best, rel=0.02)
    assert dsr.expected_max_sharpe(1, 1.0) == 0.0


def test_deflated_sharpe_formula() -> None:
    # the numerical example of Bailey and Lopez de Prado (2014): annual SR 2.5, 100 trials with
    # an annual variance of 1/2, 1,250 days, skewness -3, kurtosis 10 -> 0.9004
    found = dsr.deflated_sharpe_ratio(2.5 / 250**0.5, 100, 0.5 / 250, 1250, -3.0, 10.0)
    assert found == pytest.approx(0.9004, abs=5e-4)
    plain = dsr.deflated_sharpe_ratio(0.1, 1, 0.0, 401, 0.0, 3.0)
    assert plain == pytest.approx(norm.cdf(0.1 * 20 / np.sqrt(1 + 0.5 * 0.01)))


def test_the_best_run_is_deflated_and_idle_runs_count() -> None:
    rng = np.random.default_rng(2)
    trials = {f"r{i}": rng.normal(0, 1, 300) for i in range(5)}
    trials["good"] = rng.normal(0.4, 1, 300)
    few = dsr.deflate_best(trials)
    assert few["best_run"] == "good" and few["trials"] == 6
    assert few["deflated_sharpe_ratio"] < few["probability_above_zero"] <= 1
    many = dsr.deflate_best(trials | {f"idle{i}": np.zeros(300) for i in range(5)})
    assert many["trials"] == 11 and many["best_run"] == "good"
    idle = dsr.deflate_best({"a": np.zeros(10), "b": np.zeros(10)})
    assert idle["sharpe_daily"] == 0.0 and idle["deflated_sharpe_ratio"] == pytest.approx(0.5)


def test_daily_results_cover_the_window_of_their_split() -> None:
    holdout = episode_rows("A", "hardened", 0, [1.0, 2.0], fold=5, first=date(2026, 6, 1))
    assert len(gap.daily_results(holdout, CONFIG)["ALL"]) == 183
    tuned = episode_rows("B", "hardened", 0, [1.0, 2.0], fold=1, first=date(2023, 7, 1))
    trials = after.daily_by_run(tuned, CONFIG, Split.TUNE)
    assert [len(d) for d in trials.values()] == [184]
    table = gap.policy_table(holdout, CONFIG)
    assert table["scope"].to_list() == ["holdout"]
