"""The fixed rule on the final engine (PRD Stage 3)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from stop_loss_cascades.backtest import build, reconcile, rule, study
from stop_loss_cascades.backtest.costs import CostParams, MarketState
from stop_loss_cascades.backtest.engine import BacktestEngine, SimOrder
from stop_loss_cascades.backtest.flags import HARDENED, NAIVE, Flaw
from stop_loss_cascades.backtest.tape import Tape
from stop_loss_cascades.config import load_costs
from stop_loss_cascades.data import parquet, pipeline
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.events import fixed_rule
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.events.seconds import chunk_from_days

COSTS = CostParams(taker_fee_bps=5.0)
QUIET = MarketState(sigma_daily=0.0, adv_quantity=1e9)
BIG = 1e7


def tape_of(rows: list[tuple[int, float, float, bool]]) -> Tape:
    schema = {
        "ts_ms": pl.Int64,
        "price": pl.Float64,
        "qty": pl.Float64,
        "is_buyer_maker": pl.Boolean,
    }
    return Tape.from_frame(pl.DataFrame(rows, schema=schema, orient="row"))


def test_break_is_the_first_print_beyond_the_buffer_in_its_second() -> None:
    tape = tape_of(
        [
            (900, 99.0, 1, True),
            (1_100, 99.96, 1, True),
            (1_300, 99.95, 1, True),
            (1_500, 99, 1, True),
        ]
    )
    assert rule.break_time(tape, 1_000, 100.0, down=True, buffer=0.0005) == 1_300


def test_break_that_is_not_on_the_tape_is_an_error() -> None:
    tape = tape_of([(1_100, 100.0, 1, True)])
    with pytest.raises(ValueError, match="no print"):
        rule.break_time(tape, 1_000, 100.0, down=True, buffer=0.0005)


def test_exit_needs_the_retracement_from_the_lowest_print_so_far() -> None:
    """Low 96 is 4 below the level, so a 25% retracement triggers at 97."""
    tape = tape_of(
        [
            (0, 99.0, 1, True),
            (10, 99.5, 1, False),  # beyond 25% of the first leg, but not yet in the trade
            (20, 98.0, 1, True),
            (30, 98.4, 1, False),  # the trigger is 98.5
            (40, 96.0, 1, True),
            (50, 96.9, 1, False),
            (60, 97.2, 1, False),
        ]
    )
    signal = rule.retracement_signal(tape, 0, 15, 1_000, 100.0, down=True, retracement=0.25)
    assert signal == (60, pytest.approx(97.0))
    up = tape_of([(0, 101.0, 1, False), (40, 104.0, 1, False), (60, 102.9, 1, True)])
    signal = rule.retracement_signal(up, 0, 15, 1_000, 100.0, down=False, retracement=0.25)
    assert signal == (60, pytest.approx(103.0))


def test_exit_signal_is_found_far_into_a_long_tape() -> None:
    rows = [(i, 99.0, 1.0, True) for i in range(20_000)] + [(20_000, 99.5, 1.0, False)]
    signal = rule.retracement_signal(
        tape_of(rows), 0, 5, 30_000, 100.0, down=True, retracement=0.25
    )
    assert signal == (20_000, pytest.approx(99.25))


def test_no_retracement_before_the_horizon_gives_no_signal() -> None:
    tape = tape_of([(0, 99.0, 1, True), (500, 98.0, 1, True), (2_000, 99.9, 1, False)])
    assert rule.retracement_signal(tape, 0, 5, 1_000, 100.0, down=True, retracement=0.25) is None


def cascade() -> Tape:
    """Break at 99.95, sells at 99, low at 96, then back up through 97."""
    return tape_of(
        [
            (0, 100.0, BIG, False),
            (1_000, 99.95, BIG, True),
            (1_300, 99.0, BIG, True),
            (5_000, 96.0, BIG, True),
            (6_000, 97.0, BIG, False),
            (6_500, 97.5, BIG, False),
            (4_000_000, 97.5, BIG, False),
        ]
    )


def run(flaws=HARDENED, tape: Tape | None = None, **kwargs):
    return rule.run_rule(
        BacktestEngine(COSTS, flaws), "T", tape or cascade(), 1_000, 100.0,
        down=True, retracement=0.25, market=QUIET, **kwargs,
    )  # fmt: skip


def test_short_enters_after_latency_and_covers_after_the_signal() -> None:
    trade = run()
    assert trade is not None
    entry, cover = trade.result.fills
    quantity = 100_000 / 99.95
    assert (entry.ts_ms, entry.price) == (1_300, pytest.approx(99.0))
    assert (cover.ts_ms, cover.price) == (6_500, pytest.approx(97.5))
    assert trade.result.gross_usd == pytest.approx(1.5 * quantity)
    assert trade.result.fee_usd == pytest.approx((99.0 + 97.5) * quantity * 5e-4)
    assert trade.filled_share == pytest.approx(1.0)


def test_rule_covers_at_the_horizon_without_a_retracement() -> None:
    tape = tape_of(
        [(1_000, 99.95, BIG, True), (1_300, 99.0, BIG, True), (3_601_500, 98.9, BIG, False)]
    )
    trade = run(tape=tape)
    assert trade is not None
    assert trade.result.fills[1].ts_ms == 3_601_500


def test_rest_of_the_cover_is_closed_at_the_last_price_with_costs() -> None:
    order = SimOrder("T", 0, "buy", 10.0, must_complete=True)
    tape = tape_of(
        [(1_000, 100.0, 40.0, False), (200_000, 102.0, 1.0, True), (900_000, 150, 1, True)]
    )
    fill = BacktestEngine(COSTS).submit(order, tape, QUIET)
    assert fill is not None
    assert fill.quantity == 10.0
    assert fill.price == pytest.approx((4 * 100 + 6 * 102) / 10)  # 10% of 40 filled
    assert fill.fee_usd == pytest.approx(fill.notional_usd * 5e-4)
    assert fill.ts_ms == 300_250
    nothing = tape_of([(0, 100.0, 1.0, True)])
    fill = BacktestEngine(COSTS).submit(order, nothing, QUIET)
    assert fill is not None and fill.price == 100.0


def test_unfilled_entry_is_no_trade() -> None:
    assert run(tape=tape_of([(1_000, 99.95, BIG, True), (2_000, 99.0, BIG, False)])) is None


def test_naive_rule_sells_the_level_and_covers_at_the_trigger_for_free() -> None:
    """At the naive touch the short is in at 100 before price has moved against it."""
    trade = run(NAIVE)
    assert trade is not None
    entry, cover = trade.result.fills
    assert (entry.price, cover.price) == (100.0, pytest.approx(97.0))
    assert trade.result.net_usd == trade.result.gross_usd > 0


def test_scenarios_cover_the_sensitivities_and_the_flaws_the_rule_can_meet() -> None:
    scenarios = {s.name: s for s in rule.scenarios(load_costs())}
    assert list(scenarios) == [
        "hardened", "fee_x0.5", "fee_x2", "latency_100ms", "latency_500ms",
        "impact_y0.5", "impact_y2", "fill_at_touch", "no_size_slippage", "no_costs",
        "bar_close_exec", "naive",
    ]  # fmt: skip
    assert scenarios["fee_x2"].costs.taker_fee_bps == 10.0
    assert scenarios["latency_500ms"].costs.latency_ms == 500
    assert scenarios["impact_y0.5"].costs.impact_y == 0.5
    assert scenarios["bar_close_exec"].flaws == {Flaw.BAR_CLOSE_EXEC}
    assert scenarios["naive"].flaws == NAIVE


# --------------------------------------------------------------------- from files


def write_day(store: pipeline.Store, day: date, rows: list[tuple[int, float, float, bool]]) -> None:
    start = parquet.day_start_ms(day)
    frame = pl.DataFrame(
        {
            "agg_trade_id": range(len(rows)),
            "price": [float(r[1]) for r in rows],
            "qty": [float(r[2]) for r in rows],
            "first_trade_id": range(len(rows)),
            "last_trade_id": range(len(rows)),
            "ts_ms": [start + r[0] for r in rows],
            "is_buyer_maker": [r[3] for r in rows],
        },
        schema=parquet.AGG_TRADES_SCHEMA,
    )
    folder = pipeline.processed_dir(store, Market.USD_M, "trades", "TESTUSDT")
    parquet.write_parquet(frame, folder / f"date={day.isoformat()}" / "part.parquet")


def write_events(store: pipeline.Store, ts_ms: int) -> None:
    events = pl.DataFrame(
        {
            "event_id": ["e1"],
            "symbol": ["TESTUSDT"],
            "ts_ms": [ts_ms],
            "direction": ["down"],
            "level_price": [100.0],
            "sigma_bps": [50.0],
        }
    )
    folder = pipeline.processed_dir(store, Market.USD_M, "events", "TESTUSDT")
    parquet.write_parquet(events, folder / "month=2022-01" / "part.parquet")


def build_month(store: pipeline.Store, unusable=frozenset(), last=date(2022, 5, 31)) -> str:
    return build.build_rule_month(
        store, "TESTUSDT", date(2022, 1, 1), rule.scenarios(load_costs()), 0.25,
        buffer=0.0005, horizon_ms=3_600_000, funding=None, unusable=set(unusable),
        last_allowed=last, commit="test",
    )  # fmt: skip


def test_month_replays_across_midnight_with_the_24_hour_volume(tmp_path) -> None:
    """A break at 23:59:59 exits on the next day's trades."""
    store = pipeline.Store(tmp_path)
    late = 86_399_000
    write_day(store, date(2022, 1, 9), [(0, 100.0, 5e6, True), (late + 500, 100.0, 4e6, True)])
    write_day(
        store, date(2022, 1, 10),
        [(1_000, 100.0, 6e6, False), (late, 99.95, BIG, True), (late + 400, 99.0, BIG, True)],
    )  # fmt: skip
    write_day(store, date(2022, 1, 11), [(0, 96.0, BIG, True), (900, 97.5, BIG, False),
                                         (2_000, 97.5, BIG, False)])  # fmt: skip
    write_events(store, parquet.day_start_ms(date(2022, 1, 10)) + late)
    assert build_month(store) == "built"
    assert build_month(store) == "skipped"
    out = pipeline.load_month_parts(store, Market.USD_M, "rule_trades", "TESTUSDT")
    assert out.height == len(rule.scenarios(load_costs())) + len(reconcile.Step)
    row = out.row(by_predicate=pl.col("scenario") == "hardened", named=True)
    quantity = 100_000 / 99.95
    assert row["exit_ts_ms"] == parquet.day_start_ms(date(2022, 1, 11)) + 2_000
    assert row["gross_bps"] == pytest.approx(1.5 * quantity / 10)
    # previous 24 hours: the trade half a second after 23:59:59 on the 9th, and the 10th
    volume = 4e6 + 6e6
    impact = 0.005 * 24**0.5 * (quantity / volume) ** 0.5
    assert row["impact_bps"] == pytest.approx((99.0 + 97.5) * quantity * impact / 10)


def test_holdout_and_unusable_days_are_never_opened(tmp_path, monkeypatch) -> None:
    store = pipeline.Store(tmp_path)
    late = 86_399_000
    write_day(store, date(2022, 1, 9), [(late + 500, 100.0, 5e6, True)])
    write_day(store, date(2022, 1, 10), [(late, 99.95, BIG, True), (late + 400, 99.0, BIG, True)])
    write_day(store, date(2022, 1, 11), [(0, 1.0, BIG, False)])
    write_events(store, parquet.day_start_ms(date(2022, 1, 10)) + late)
    opened: list[str] = []
    fetch = pipeline.Store.fetch
    monkeypatch.setattr(
        pipeline.Store, "fetch", lambda self, p: (opened.append(str(p)), fetch(self, p))[1]
    )
    build_month(store, last=date(2022, 1, 10))
    assert not [p for p in opened if "2022-01-11" in p]


# ---------------------------------------------------------------------- statistics


def test_summary_sequences_trades_per_scenario() -> None:
    """The second event starts while the slow scenario is still in its first trade."""
    trades = pl.DataFrame(
        {
            "event_id": ["a", "b", "a", "b"],
            "symbol": ["TESTUSDT"] * 4,
            "ts_ms": [0, 1_000, 0, 1_000],
            "scenario": ["fast", "fast", "slow", "slow"],
            "exit_ts_ms": [500, 1_500, 2_000, 2_500],
            "net_bps": [1.0, 3.0, 1.0, 3.0],
        }
    )
    kept = study.one_position_at_a_time(trades)
    assert kept.group_by("scenario").len().sort("scenario")["len"].to_list() == [2, 1]


def test_summary_does_not_depend_on_the_order_of_tied_events() -> None:
    trades = pl.DataFrame(
        {
            "event_id": ["a", "b", "c"],
            "symbol": ["TESTUSDT"] * 3,
            "ts_ms": [0, 0, 2_000],
            "scenario": ["x"] * 3,
            "exit_ts_ms": [5_000, 1_000, 3_000],
        }
    )
    for order in ([0, 1, 2], [1, 0, 2], [2, 1, 0]):
        assert study.one_position_at_a_time(trades[order])["event_id"].to_list() == ["a"]


# ------------------------------------------------------- the walk back to Stage 2


def random_day(seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 60_000
    ts = np.sort(rng.integers(0, 2 * 3_600_000, n))
    ts = ts[(ts // 1_000) % 7 != 3]  # leave some seconds without a trade
    n = len(ts)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 4e-5, n)))
    return pl.DataFrame(
        {
            "agg_trade_id": range(n),
            "price": price,
            "qty": rng.exponential(60, n),
            "first_trade_id": range(n),
            "last_trade_id": range(n),
            "ts_ms": ts + parquet.day_start_ms(date(2022, 1, 1)),
            "is_buyer_maker": rng.random(n) < 0.5,
        },
        schema=parquet.AGG_TRADES_SCHEMA,
    )


@pytest.mark.parametrize("seed", range(6))
def test_last_matching_step_is_the_stage_two_trade(seed: int) -> None:
    """With orders, signals and prices on the 1-second grid the engine is Stage 2."""
    trades = random_day(seed)
    day = date(2022, 1, 1)
    frame = parquet.build_one_second_table(trades, None, None, day=day, prev_last_price=None)
    chunk = chunk_from_days("T", day, [frame])
    tape = Tape.from_frame(trades)
    down = seed % 2 == 0
    second = 3_000
    price = tape.price_at(chunk.ts_of(second))
    level = price * (1.0004 if down else 0.9996)
    old = fixed_rule.simulate_trade(
        chunk, second, level, down, 50.0, 0.25, EventParams(), np.array([]), np.array([])
    )
    new = reconcile.run_step(
        reconcile.Step.SECOND_PRICES, COSTS, "T", tape.between(chunk.ts_of(second), 2**60),
        chunk.ts_of(second), level, down=down, retracement=0.25,
        market=MarketState(0.005 * 24**0.5, 1e6),
    )  # fmt: skip
    assert old is not None and new is not None
    entry, cover = new.result.fills
    assert entry.ts_ms == chunk.ts_of(int(old["entry_index"]))
    assert cover.ts_ms == chunk.ts_of(int(old["exit_index"]))
    sign = 1 if down else -1
    gross = sign * (entry.price - cover.price) / entry.price * 10_000
    assert gross == pytest.approx(old["gross_bps"] / old["filled_share"], abs=1e-6)
    assert new.filled_share == pytest.approx(old["filled_share"])


def test_steps_change_one_thing_at_a_time() -> None:
    """Orders wait for the next second first; the signal moves to the grid after that."""
    tape = tape_of(
        [
            (1_100, 99.95, BIG, True),
            (1_400, 99.0, BIG, True),  # the engine sells here, Stage 2 a second later
            (2_000, 98.0, BIG, True),
            (2_100, 96.0, BIG, True),
            (3_200, 96.5, BIG, False),
            (3_300, 97.5, BIG, False),
            (4_000, 98.0, BIG, False),
        ]
    )
    args = {"down": True, "retracement": 0.25, "market": QUIET}
    step = reconcile.run_step(reconcile.Step.NEXT_SECOND, COSTS, "T", tape, 1_000, 100.0, **args)
    assert step is not None
    entry, cover = step.result.fills
    assert (entry.ts_ms, entry.price) == (2_000, pytest.approx(98.0))
    assert (cover.ts_ms, cover.price) == (4_000, pytest.approx(98.0))


def test_backtest_commands_end_to_end(tmp_path) -> None:
    """Events from Stage 2, trades rebuilt from the same 1-second tape, then the report."""
    from typer.testing import CliRunner

    from stop_loss_cascades.cli import app
    from test_event_study import study_config, write_study_inputs

    work = tmp_path / "work"
    write_study_inputs(work, n_days=10)
    common = ["--work-dir", str(work), "--config-dir", str(study_config(tmp_path))]
    period = ["--start", "2022-01-01", "--end", "2022-01-09"]
    runner = CliRunner()
    assert runner.invoke(app, ["detect-events", *period, *common]).exit_code == 0
    seconds = work / "processed" / "um" / "one_second" / "symbol=TESTUSDT"
    for path in sorted(seconds.rglob("part.parquet")):
        day = pl.read_parquet(path).filter(pl.col("high_price").is_finite())
        prints = pl.concat(
            day.select(
                (pl.col("ts_ms") + offset).alias("ts_ms"),
                pl.col(column).alias("price"),
                (pl.col("buy_volume") + pl.col("sell_volume")).alias("qty"),
                pl.lit(maker).alias("is_buyer_maker"),
            )
            for offset, (column, maker) in enumerate(
                (c, m) for c in ("high_price", "low_price", "last_price") for m in (True, False)
            )
        ).sort("ts_ms")
        parquet.write_parquet(
            prints, work / "processed" / "um" / "trades" / "symbol=TESTUSDT" / path.parent.name
            / "part.parquet",
        )  # fmt: skip

    built = runner.invoke(app, ["backtest", *period, *common])
    assert built.exit_code == 0, built.output
    assert "built TESTUSDT rule trades 2022-01" in built.output

    out = tmp_path / "reports"
    made = runner.invoke(app, ["backtest-report", "--resamples", "200", "--out", str(out), *common])
    assert made.exit_code == 0, made.output
    stage = out / "stage3"
    table = pl.read_csv(stage / "scenarios.csv")
    assert table["scenario"].n_unique() == 12
    walk = pl.read_csv(stage / "stage2_walk.csv")
    steps = walk.filter(pl.col("symbol") == "ALL")["step"].to_list()
    assert steps == ["hardened", *reconcile.Step]
    pooled = {r["scenario"]: r for r in table.filter(pl.col("symbol") == "ALL").to_dicts()}
    assert pooled["fee_x2"]["mean_net_bps"] < pooled["hardened"]["mean_net_bps"]
    assert pooled["impact_y2"]["mean_net_bps"] < pooled["hardened"]["mean_net_bps"]
    assert pooled["naive"]["mean_net_bps"] > 0 == pooled["naive"]["mean_fee_bps"]
    assert (stage / "stage2_comparison.csv").exists()
    assert (stage / "scenarios.png").exists()
    assert "within 5%" in (stage / "README.md").read_text(encoding="utf-8")


def test_backtest_refuses_the_holdout(tmp_path) -> None:
    from typer.testing import CliRunner

    from stop_loss_cascades.cli import app

    result = CliRunner().invoke(
        app, ["backtest", "--end", "2026-06-01", "--work-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "holdout" in result.output
