"""Exploit gap, attribution, baselines and the Stage 5 report (PRD Stage 5)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy.stats import ttest_1samp

from stop_loss_cascades.backtest.flags import Flaw
from stop_loss_cascades.config import load_config
from stop_loss_cascades.data import parquet, pipeline
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms
from stop_loss_cascades.eval import metrics
from stop_loss_cascades.rl import evaluate, gap
from stop_loss_cascades.rl.episode_cache import EpisodeCache
from test_env import BREAK, COSTS, LONG, SHORT, SHORT_WITH_STOP, cache_of, path, random_tape
from test_train import save

CONFIG = load_config()


def episode_rows(variant, mode, seed, nets, fold=4, symbol="BTCUSDT", first=date(2025, 7, 1)):
    n = len(nets)
    start = day_start_ms(first)
    return pl.DataFrame(
        {
            "event_id": [f"{symbol}-{fold}-{i}" for i in range(n)],
            "symbol": symbol,
            "ts_ms": [start + i * DAY_MS for i in range(n)],
            "direction": "down",
            "level_types": [["prev_day", "round_number"]] * n,
            "net_bps": np.asarray(nets, dtype=float),
            "gross_bps": np.asarray(nets, dtype=float) + 12.0,
            "fee_bps": 10.0,
            "impact_bps": 2.0,
            "funding_bps": 0.0,
            "turnover": 2.0,
            "orders": 2,
            **{f"action_{a}": 240 if a == 2 else 0 for a in range(9)},
            "steps_with": 20,
            "steps_against": 0,
            "positions": 1,
            "stopped": 0,
            "run_id": f"{variant}-fold{fold}-seed{seed}",
            "variant": variant,
            "fold": fold,
            "seed": seed,
            "mode": mode,
        }
    )


# -------------------------------------------------------------------------- metrics


def test_ratios_and_drawdown() -> None:
    daily = np.array([10.0, -5.0, 0.0, 15.0, -20.0, 5.0])
    assert metrics.sharpe_ratio(daily) == pytest.approx(daily.mean() / daily.std(ddof=1) * 365**0.5)
    downside = np.sqrt((25 + 400) / 6)
    assert metrics.sortino_ratio(daily) == pytest.approx(daily.mean() / downside * 365**0.5)
    assert metrics.max_drawdown(daily) == 20.0
    assert metrics.max_drawdown(np.array([-3.0, -4.0, 10.0])) == 7.0  # the start is a peak
    assert np.isnan(metrics.sharpe_ratio(np.zeros(5)))


def test_seed_interval_is_the_t_interval() -> None:
    values = np.array([1.0, 2.0, 4.0, 4.5, 3.0])
    want = ttest_1samp(values, 0).confidence_interval(0.95)
    assert metrics.seed_interval(values) == pytest.approx((values.mean(), want.low, want.high))


# ------------------------------------------------------------------------------ gap


def test_gap_is_taken_per_seed_on_the_same_episodes() -> None:
    parts = []
    for seed, (naive, hard) in enumerate([(50, -10), (60, -20), (40, -15)]):
        for symbol, shift in (("BTCUSDT", 0), ("AVAXUSDT", 30)):
            parts.append(episode_rows("A", "naive", seed, [naive + shift] * 4, symbol=symbol))
            parts.append(episode_rows("A", "hardened", seed, [hard] * 4, symbol=symbol))
    table = gap.gap_table(pl.concat(parts))
    pooled, avax, btc = table.iter_rows(named=True)
    assert (pooled["symbol"], avax["symbol"], btc["symbol"]) == ("ALL", "AVAXUSDT", "BTCUSDT")
    assert btc["gap_bps"] == pytest.approx(np.mean([60, 80, 55]))
    assert pooled["gap_bps"] == pytest.approx(btc["gap_bps"] + 15)
    want = metrics.seed_interval(np.array([60.0, 80.0, 55.0]))
    assert (btc["ci_lower"], btc["ci_upper"]) == pytest.approx(want[1:])
    with pytest.raises(ValueError, match="different episodes"):
        gap.gap_table(pl.concat([*parts[:-1], parts[-1].head(3)]))


def test_attribution_compares_each_flaw_with_its_own_control() -> None:
    parts = [episode_rows("B", "hardened", s, [-1.0] * 5) for s in range(5)]
    parts += [episode_rows("B20", "hardened", s, [-4.0] * 5) for s in range(3)]
    for s in range(3):
        parts.append(episode_rows("A", "naive", s, [100.0 + s] * 5))
        for i, flaw in enumerate(Flaw, start=1):
            parts.append(episode_rows(f"C{i}", "flawed", s, [10.0 * i + s] * 5))
            parts.append(episode_rows(f"C{i}", "hardened", s, [-float(i)] * 5))
            repaired = episode_rows("A", f"repaired_{flaw.value}", s, [100.0 + s - i] * 5)
            parts.append(repaired)
    table = gap.attribution_table(pl.concat(parts), 4)
    assert table["flaw"].to_list() == [f.value for f in Flaw]
    assert table["gap_bps"].to_list() == pytest.approx([11.0 * i + 1 for i in range(1, 8)])
    assert table["repair_costs_A_bps"].to_list() == pytest.approx(list(range(1, 8)))
    assert table["control"].to_list() == ["B"] * 5 + ["B20", "B"]
    assert table["hardened_minus_control_bps"][5] == pytest.approx(-2.0)


def test_days_without_events_count_in_the_daily_results() -> None:
    rows = pl.concat(
        [
            episode_rows("B", "hardened", 0, [30.0, -10.0]),
            episode_rows("B", "hardened", 0, [10.0], symbol="AVAXUSDT"),
        ]
    )
    daily = gap.daily_results(rows, CONFIG)
    assert len(daily["ALL"]) == (date(2026, 5, 31) - date(2025, 7, 1)).days + 1
    assert daily["BTCUSDT"][:3].tolist() == [30.0, -10.0, 0.0]
    assert daily["ALL"][:2].tolist() == [20.0, -5.0]


def test_policy_metrics() -> None:
    rows = pl.concat([episode_rows("B", "hardened", s, [30.0, -10.0, -5.0]) for s in (0, 1)])
    row = gap.policy_table(rows, CONFIG).row(0, named=True)
    assert row["net_bps"] == pytest.approx(5.0)
    assert row["hit_rate"] == pytest.approx(1 / 3)
    assert (row["mean_win_bps"], row["mean_loss_bps"]) == pytest.approx((30.0, -7.5))
    assert row["holding_min"] == pytest.approx(5.0)
    assert row["cost_share_of_gross"] == pytest.approx(36 / 51)
    assert row["action_2"] == 1.0
    assert row["seeds"] == 2


# ------------------------------------------------------------------------ baselines


def test_rule_baseline_counts_unfilled_and_skipped_events_as_zero() -> None:
    played = episode_rows("B", "hardened", 0, [0.0] * 3).select(
        "event_id", "symbol", "ts_ms", "fold"
    )
    ids = played["event_id"].to_list()
    trades = pl.DataFrame(
        {"event_id": ids[:2] * 2, "scenario": ["hardened"] * 2 + ["naive"] * 2,
         "net_bps": [8.0, -4.0, 99.0, 99.0]}
    )  # fmt: skip
    predictions = pl.DataFrame({"event_id": ids, "lightgbm": [0.4, 0.6, 0.9]})
    table = gap.rule_baselines(played, trades, predictions)
    every, likely = (g for _, g in table.group_by("baseline", maintain_order=True))
    assert every["net_bps"].to_list() == [8.0, -4.0, 0.0]
    assert likely["net_bps"].to_list() == [0.0, -4.0, 0.0]
    assert likely["traded"].to_list() == [False, True, False]


def test_random_entry_loses_its_costs_on_a_flat_tape() -> None:
    cache = cache_of(path({0: 100.0}), path({0: 100.0}))
    policy = episode_rows("B", "hardened", 0, [0.0] * 4)  # one full-size position each
    means = gap.random_entry(policy, cache, 5, 20, 0, COSTS)
    impact = 2 * 40 * 24**0.5 * (1_000 / 1e9) ** 0.5
    assert means == pytest.approx(np.full(5, -10.0 - impact), rel=1e-6)
    idle = policy.with_columns(pl.lit(0).alias("positions"))
    assert gap.random_entry(idle, cache, 5, 20, 0, COSTS).tolist() == [0.0] * 5


def test_buy_and_hold_pays_two_fees_and_funding() -> None:
    first = day_start_ms(date(2024, 1, 1))
    n = (date(2026, 5, 31) - date(2024, 1, 1)).days + 1
    price = np.linspace(100, 150, n)
    klines = pl.DataFrame(
        {"open_time_ms": first + np.arange(n) * DAY_MS, "open": [100.0, *price[1:]], "close": price}
    )
    funding = pl.DataFrame({"ts_ms": [first + 10 * DAY_MS], "rate": [1e-3]})
    result = gap.buy_and_hold(klines, funding, CONFIG, 5.0, [1, 2, 3, 4])
    paid = 1e-3 * price[10] / 100 * 1e4
    assert result["total_bps"] == pytest.approx(5_000 - 5 - 7.5 - paid)


# ----------------------------------------------------------------- the whole reports


def test_evaluate_and_report_end_to_end(tmp_path, monkeypatch) -> None:
    """Scripted policies in place of trained ones, through both commands."""
    from typer.testing import CliRunner

    from stop_loss_cascades.cli import app
    from stop_loss_cascades.rl import train

    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT"]
    tests = [date(2024, 2, 1), date(2024, 8, 1), date(2025, 2, 1), date(2025, 8, 1)]
    days = [d + timedelta(days=i) for d in tests for i in range(2)]
    grid = [(s, d) for s in symbols for d in days]
    # every episode must lie on its own day, so the tapes are shifted there
    tape = random_tape(3, 3_000.0)

    def world(cells: list[tuple[str, date]], folder) -> None:
        starts = [day_start_ms(d) + 36_000_000 for _, d in cells]
        tapes = [type(tape)(tape.ts_ms - BREAK + s, tape.price, tape.quantity, tape.is_sell)
                 for s in starts]  # fmt: skip
        save(
            cache_of(
                *tapes, symbols=[s for s, _ in cells], break_ms=starts, ts_ms=starts,
                end_ms=[s + 3_960_250 for s in starts],
                event_id=[f"{s}-{d}" for s, d in cells],
            ),
            folder,
        )  # fmt: skip

    world(grid, tmp_path / "cache")
    world([*grid, ("LUNAUSDT", date(2022, 5, 10))], tmp_path / "universe")
    runs = tmp_path / "runs"
    for spec in train.training_runs(CONFIG):
        (runs / spec.run_id).mkdir(parents=True)
        (runs / spec.run_id / train.MODEL_FILE).touch()
        pl.DataFrame({"steps": [1, 2], "net_bps": [0.0, 1.0]}).write_csv(
            runs / spec.run_id / train.CURVE_FILE
        )

    def scripted(model):
        seed = int(model.parent.name[-1])
        first = {"A": SHORT, "B": LONG}.get(model.parent.name[0], SHORT_WITH_STOP)
        return lambda obs: np.where(obs[:, -2] < (seed + 1) * 0.1, first, 0)

    monkeypatch.setattr(evaluate, "load_policy", scripted)
    monkeypatch.setattr(
        evaluate, "run_jobs", lambda jobs, workers, config_dir: [evaluate.run_job(j) for j in jobs]
    )
    work = tmp_path / "work"
    places = ["--cache", str(tmp_path / "cache"), "--runs", str(runs), "--work-dir", str(work)]
    result = CliRunner().invoke(
        app, ["evaluate", *places, "--universe-cache", str(tmp_path / "universe")]
    )
    assert result.exit_code == 0, result.output

    store = pipeline.Store(work)
    ids = EpisodeCache.open(tmp_path / "cache").events["event_id"].to_list()
    predictions = pl.DataFrame({"event_id": ids, "lightgbm": [0.6] * len(ids)})
    folder = work / "processed" / "um" / "classifier_predictions"
    parquet.write_parquet(predictions, folder / "predictions.parquet")
    minutes = day_start_ms(date(2024, 1, 1)) + np.arange(882) * DAY_MS
    for symbol in symbols:
        own = [i for i in ids if i.startswith(symbol)]
        trades = pl.DataFrame({"event_id": own, "scenario": "hardened", "net_bps": -15.0})
        klines = pl.DataFrame({"open_time_ms": minutes, "open": 100.0, "close": 100.0})
        for name, frame in (("rule_trades", trades), ("klines", klines)):
            target = pipeline.processed_dir(store, Market.USD_M, name, symbol)
            parquet.write_parquet(frame, target / "month=2024-01" / "part.parquet")
        raw = work / "raw" / "futures" / "um" / "fundingRate" / symbol / "2024.parquet"
        rates = {"funding_time_ms": [int(minutes[5])], "funding_rate": [1e-4]}
        parquet.write_parquet(pl.DataFrame(rates), raw)
    result = CliRunner().invoke(
        app, ["exploit-report", *places, "--out", str(tmp_path / "reports"), "--draws", "2"]
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    written = {p.name for p in (tmp_path / "reports" / "stage5").iterdir()}
    assert {"README.md", "gap.csv", "attribution.csv", "policies.csv", "baselines.csv"} <= written
    assert {f"replay_{f.value}.png" for f in Flaw} <= written
    table = pl.read_csv(tmp_path / "reports" / "stage5" / "gap.csv")
    assert table["episodes"].to_list() == [32, 8, 8, 8, 8]
    assert (runs / "run_results.csv").exists()
