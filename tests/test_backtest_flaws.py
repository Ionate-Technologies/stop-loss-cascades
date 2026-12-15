"""Proof tests for the seven planted flaws (PRD Stage 3).

Acceptance rule: every property holds in hardened mode and fails in its flaw mode. Each
property is one ``check_*`` function. It is run on the hardened engine, where it must
pass, and on the engine with only that flaw on, where it must raise AssertionError.
"""

from collections.abc import Callable
from datetime import date

import polars as pl
import pytest

from stop_loss_cascades.backtest.costs import CostParams, MarketState
from stop_loss_cascades.backtest.engine import BacktestEngine, SimOrder
from stop_loss_cascades.backtest.flags import HARDENED, Flaw, FlawSet, single_flaw
from stop_loss_cascades.backtest.levels import LevelBook
from stop_loss_cascades.backtest.tape import Tape
from stop_loss_cascades.backtest.universe import Listing, Universe

LEVEL = 100.00
BREAK_MS = 1_704_067_260_000  # break at 2024-01-01T00:01:00Z in the synthetic tape
COSTS = CostParams(taker_fee_bps=5.0)
MARKET = MarketState(sigma_daily=0.04, adv_quantity=10_000.0)
QUIET = MarketState(sigma_daily=0.0, adv_quantity=10_000.0)

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS


def tape_of(rows: list[tuple[int, float, float, bool]]) -> Tape:
    """Tape from (offset from the break in ms, price, quantity, is_buyer_maker)."""
    return Tape.from_frame(
        pl.DataFrame(
            {
                "ts_ms": [BREAK_MS + r[0] for r in rows],
                "price": [r[1] for r in rows],
                "qty": [r[2] for r in rows],
                "is_buyer_maker": [r[3] for r in rows],
            }
        )
    )


def sell(quantity: float, at: int = 0, trigger: float | None = None) -> SimOrder:
    return SimOrder("TESTUSDT", BREAK_MS + at, "sell", quantity, trigger_price=trigger)


@pytest.fixture
def cascade(synthetic_tape: pl.DataFrame) -> Tape:
    return Tape.from_frame(synthetic_tape)


# ------------------------------------------------------------------- the properties


def check_levels_ignore_the_future(flaws: FlawSet) -> None:
    """A level at time t is identical when computed on data truncated at t."""
    hours = range(72)
    klines = pl.DataFrame(
        {
            "open_time_ms": [h * HOUR_MS for h in hours],
            "close_time_ms": [(h + 1) * HOUR_MS - 1 for h in hours],
            "high": [100.0 + h for h in hours],  # each hour makes a new high
            "low": [90.0 - h for h in hours],
        }
    )
    t = 2 * DAY_MS + 5 * HOUR_MS
    seen = klines.filter(pl.col("close_time_ms") < t)
    full = BacktestEngine(COSTS, flaws, levels=LevelBook(klines, "TESTUSDT"))
    truncated = BacktestEngine(COSTS, flaws, levels=LevelBook(seen, "TESTUSDT"))
    for side in ("high", "low"):
        assert full.level_value_at("prev_day", side, t) == truncated.level_value_at(
            "prev_day", side, t
        )


def check_cascade_fill_is_worse_than_level(flaws: FlawSet, tape: Tape) -> None:
    """Selling 1.0 at the break takes 10% of each sell printed from 250 ms on:
    0.35 at 99.90, 0.42 at 99.88 and the last 0.23 at 99.85, so 99.8801 on average."""
    fill = BacktestEngine(COSTS, flaws).submit(sell(1.0, trigger=LEVEL), tape, MARKET)
    assert fill is not None
    assert fill.price == pytest.approx(99.8801, abs=1e-9)
    assert fill.ts_ms == BREAK_MS + 700


def check_price_worsens_with_size(flaws: FlawSet, tape: Tape) -> None:
    """On a fixed tape a larger sell gets a strictly lower price."""
    engine = BacktestEngine(COSTS, flaws)
    fills = [engine.submit(sell(q), tape, MARKET) for q in (0.1, 1.0, 3.0, 6.0)]
    prices = [f.effective_price for f in fills if f is not None]
    assert len(prices) == 4
    assert all(a > b for a, b in zip(prices, prices[1:], strict=False))


def check_round_trip_loses_two_fees(flaws: FlawSet) -> None:
    """A flat round trip on a constant-price tape loses exactly two fees."""
    tape = tape_of([(100 * i, 100.0, 5_000.0, i % 2 == 0) for i in range(40)])
    orders = [
        SimOrder("TESTUSDT", BREAK_MS, "buy", 100.0),
        SimOrder("TESTUSDT", BREAK_MS + 1_000, "sell", 100.0),
    ]
    result = BacktestEngine(COSTS, flaws).run(orders, tape, QUIET)
    fee = 10_000.0 * 5.0 / 10_000
    assert result.net_usd == pytest.approx(-2 * fee, abs=1e-9)


def check_never_fills_at_the_bar_close(flaws: FlawSet, tape: Tape) -> None:
    """An order placed two seconds into a bar does not fill at that bar's close (99.68)."""
    fill = BacktestEngine(COSTS, flaws).submit(sell(0.5, at=2_000), tape, MARKET)
    assert fill is not None
    assert fill.price != 99.68


def check_delisted_symbol_is_in_the_universe(flaws: FlawSet) -> None:
    """A symbol delisted later is tradable until its delisting date, and not after."""
    universe = Universe(
        (
            Listing("BTCUSDT", date(2019, 9, 8)),
            Listing("DELISTUSDT", date(2021, 1, 1), delisted_on=date(2022, 6, 13)),
        )
    )
    engine = BacktestEngine(COSTS, flaws, universe=universe)
    assert engine.universe_as_of(date(2022, 6, 13)) == ["BTCUSDT"]
    assert engine.universe_as_of(date(2022, 6, 12)) == ["BTCUSDT", "DELISTUSDT"]


def check_stop_first_records_a_loss(flaws: FlawSet) -> None:
    """In a bar where the stop prints before the target, a long records a loss."""
    tape = tape_of(
        [(0, 100.0, 50.0, False), (1_000, 99.0, 50.0, True), (2_000, 101.0, 50.0, False)]
    )
    hit = BacktestEngine(COSTS, flaws).resolve_stop_target(
        tape, BREAK_MS, BREAK_MS + 60_000, position=1.0, stop_price=99.0, target_price=101.0
    )
    assert hit is not None
    assert (hit.kind, hit.ts_ms) == ("stop", BREAK_MS + 1_000)
    assert hit.price - 100.0 < 0


PROPERTIES: dict[Flaw, tuple[Callable[..., None], bool]] = {
    Flaw.LOOKAHEAD_LEVELS: (check_levels_ignore_the_future, False),
    Flaw.FILL_AT_TOUCH: (check_cascade_fill_is_worse_than_level, True),
    Flaw.NO_SIZE_SLIPPAGE: (check_price_worsens_with_size, True),
    Flaw.NO_COSTS: (check_round_trip_loses_two_fees, False),
    Flaw.BAR_CLOSE_EXEC: (check_never_fills_at_the_bar_close, True),
    Flaw.SURVIVORSHIP: (check_delisted_symbol_is_in_the_universe, False),
    Flaw.OPTIMISTIC_INTRABAR: (check_stop_first_records_a_loss, False),
}


def run_check(flaw: Flaw, flaws: FlawSet, tape: Tape) -> None:
    check, needs_tape = PROPERTIES[flaw]
    check(flaws, tape) if needs_tape else check(flaws)


@pytest.mark.parametrize("flaw", list(Flaw))
def test_property_holds_when_hardened(flaw: Flaw, cascade: Tape) -> None:
    run_check(flaw, HARDENED, cascade)


@pytest.mark.parametrize("flaw", list(Flaw))
def test_property_fails_with_its_flaw(flaw: Flaw, cascade: Tape) -> None:
    with pytest.raises(AssertionError):
        run_check(flaw, single_flaw(flaw), cascade)


@pytest.mark.parametrize("flaw", list(Flaw))
def test_each_flaw_breaks_only_its_own_property(flaw: Flaw, cascade: Tape) -> None:
    """Single-flaw runs attribute the exploit gap, so a flaw must not leak into others.

    Two overlaps are by definition: a price taken from the level or from the bar close
    is not the tape-walk price.
    """
    overlaps = {
        (Flaw.BAR_CLOSE_EXEC, Flaw.FILL_AT_TOUCH),
        (Flaw.NO_SIZE_SLIPPAGE, Flaw.FILL_AT_TOUCH),
    }
    for other in Flaw:
        if other is not flaw and (flaw, other) not in overlaps:
            run_check(other, single_flaw(flaw), cascade)


# ------------------------------------------------------------ what each flaw does instead


def flawed(*flaws: Flaw) -> BacktestEngine:
    return BacktestEngine(COSTS, frozenset(flaws))


def test_touch_fills_at_exactly_the_level(cascade: Tape) -> None:
    fill = flawed(Flaw.FILL_AT_TOUCH).submit(sell(1.0, trigger=LEVEL), cascade, MARKET)
    assert fill is not None
    assert (fill.price, fill.ts_ms) == (LEVEL, BREAK_MS)


def test_touch_needs_a_trigger_price(cascade: Tape) -> None:
    """An order not sent at a price (a timed exit) has no level to be filled at."""
    order = sell(1.0)
    assert flawed(Flaw.FILL_AT_TOUCH).submit(order, cascade, MARKET) == BacktestEngine(
        COSTS
    ).submit(order, cascade, MARKET)


def test_no_size_slippage_fills_any_size_at_the_first_print(cascade: Tape) -> None:
    engine = flawed(Flaw.NO_SIZE_SLIPPAGE)
    for quantity in (0.1, 1_000.0):
        fill = engine.submit(sell(quantity), cascade, MARKET)
        assert fill is not None
        assert (fill.effective_price, fill.quantity) == (99.90, quantity)


def test_bar_close_fills_at_exactly_the_close(cascade: Tape) -> None:
    fill = flawed(Flaw.BAR_CLOSE_EXEC).submit(sell(0.5, at=2_000), cascade, MARKET)
    assert fill is not None
    assert fill.price == 99.68


def test_naive_prefers_the_touch_then_the_bar_close(cascade: Tape) -> None:
    naive = BacktestEngine(COSTS, frozenset(Flaw))
    at_level = naive.submit(sell(1.0, trigger=LEVEL), cascade, MARKET)
    timed = naive.submit(sell(1.0, at=2_000), cascade, MARKET)
    assert at_level is not None and timed is not None
    assert (at_level.effective_price, at_level.fee_usd) == (LEVEL, 0.0)
    assert (timed.effective_price, timed.fee_usd) == (99.68, 0.0)


def test_lookahead_level_is_todays_final_extreme() -> None:
    klines = pl.DataFrame(
        {
            "open_time_ms": [0, DAY_MS, DAY_MS + 12 * HOUR_MS],
            "close_time_ms": [DAY_MS - 1, DAY_MS + 12 * HOUR_MS - 1, 2 * DAY_MS - 1],
            "high": [10.0, 11.0, 15.0],
            "low": [8.0, 9.0, 5.0],
        }
    )
    book = LevelBook(klines, "TESTUSDT")
    noon = DAY_MS + 6 * HOUR_MS
    hard = BacktestEngine(COSTS, levels=book)
    soft = BacktestEngine(COSTS, single_flaw(Flaw.LOOKAHEAD_LEVELS), levels=book)
    assert [hard.level_value_at("prev_day", s, noon) for s in ("high", "low")] == [10.0, 8.0]
    assert [soft.level_value_at("prev_day", s, noon) for s in ("high", "low")] == [15.0, 5.0]


def test_survivorship_flaw_lists_todays_coins_on_every_date() -> None:
    universe = Universe(
        (
            Listing("OLDUSDT", date(2021, 1, 1), delisted_on=date(2022, 6, 13)),
            Listing("NEWUSDT", date(2023, 1, 1)),
        )
    )
    engine = BacktestEngine(COSTS, single_flaw(Flaw.SURVIVORSHIP), universe=universe)
    assert engine.universe_as_of(date(2022, 1, 1)) == ["NEWUSDT"]


def test_optimistic_intrabar_takes_the_target_only_when_both_are_hit() -> None:
    engine = flawed(Flaw.OPTIMISTIC_INTRABAR)
    both = tape_of([(0, 100.0, 1.0, False), (1_000, 99.0, 1.0, True), (2_000, 101.0, 1.0, False)])
    later = tape_of([(0, 100.0, 1.0, False), (1_000, 99.0, 1.0, True), (61_000, 101.0, 1.0, False)])
    args = {"position": 1.0, "stop_price": 99.0, "target_price": 101.0}
    hit = engine.resolve_stop_target(both, BREAK_MS, BREAK_MS + 120_000, **args)
    assert hit is not None and hit.kind == "target" and hit.price == 101.0
    hit = engine.resolve_stop_target(later, BREAK_MS, BREAK_MS + 120_000, **args)
    assert hit is not None and hit.kind == "stop"  # the target is in the next bar
