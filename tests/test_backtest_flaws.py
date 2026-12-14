"""Proof tests for the seven planted flaws (PRD Stage 3).

Stage 3 acceptance rule: every test passes in hardened mode and fails in its flaw mode.
Each test builds the hardened engine and its single-flaw twin and asserts the difference.
All are expected failures until the engine is implemented.
"""

from datetime import date

import polars as pl
import pytest

from stop_loss_cascades.backtest.costs import CostParams
from stop_loss_cascades.backtest.engine import BacktestEngine, SimOrder
from stop_loss_cascades.backtest.flags import HARDENED, Flaw, single_flaw

LEVEL = 100.00
DECISION_TS_MS = 1_704_067_260_000  # break at 2024-01-01T00:01:00Z in the synthetic tape

# Placeholder test value, not the real fee schedule (set in Stage 0).
COSTS = CostParams(taker_fee_bps=5.0)


def _engines(flaw: Flaw) -> tuple[BacktestEngine, BacktestEngine]:
    return BacktestEngine(COSTS, flaws=HARDENED), BacktestEngine(COSTS, flaws=single_flaw(flaw))


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Stage 3: lookahead_levels")
def test_lookahead_levels() -> None:
    """A level's value at time t is identical when computed on data truncated at t (hardened).

    With the flag on, today's final high/low is visible intraday and the two differ.
    """
    hardened, flawed = _engines(Flaw.LOOKAHEAD_LEVELS)
    t = DECISION_TS_MS
    assert hardened.level_value_at("prev_day_high", "TESTUSDT", t) == hardened.level_value_at(
        "prev_day_high", "TESTUSDT", t
    )
    assert flawed.level_value_at("day_high", "TESTUSDT", t) != hardened.level_value_at(
        "day_high", "TESTUSDT", t
    )


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Stage 3: fill_at_touch")
def test_fill_at_touch(synthetic_tape: pl.DataFrame) -> None:
    """On the synthetic cascade tape a sell decided at the break fills, after 250 ms latency
    and a tape walk, at a price worse than the level by the expected amount (the tape VWAP
    over the walked trades); with the flag on the fill price equals the level exactly.
    """
    hardened, flawed = _engines(Flaw.FILL_AT_TOUCH)
    order = SimOrder("TESTUSDT", DECISION_TS_MS, "sell", 10_000.0)
    fill = hardened.submit(order, synthetic_tape)
    expected_vwap = 99.80  # placeholder: recompute from the walked trades when implemented
    assert fill.price < LEVEL
    assert fill.price == pytest.approx(expected_vwap)
    assert flawed.submit(order, synthetic_tape).price == LEVEL


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Stage 3: no_size_slippage")
def test_no_size_slippage(synthetic_tape: pl.DataFrame) -> None:
    """On a fixed tape, fill price worsens monotonically with order size (participation cap
    plus square-root impact); with the flag on, fill price is identical for every size.
    """
    hardened, flawed = _engines(Flaw.NO_SIZE_SLIPPAGE)
    sizes = [1_000.0, 10_000.0, 100_000.0]
    orders = [SimOrder("TESTUSDT", DECISION_TS_MS, "sell", s) for s in sizes]
    prices = [hardened.submit(o, synthetic_tape).price for o in orders]
    assert prices == sorted(prices, reverse=True)
    assert len(set(prices)) == len(prices)
    flawed_prices = {flawed.submit(o, synthetic_tape).price for o in orders}
    assert len(flawed_prices) == 1


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Stage 3: no_costs")
def test_no_costs() -> None:
    """A flat round trip (buy then sell the same quantity) on a constant-price tape loses
    exactly 2 taker fees; with the flag on it loses exactly 0.
    """
    hardened, flawed = _engines(Flaw.NO_COSTS)
    tape = pl.DataFrame(
        {
            "price": [100.0] * 20,
            "quantity": [1_000.0] * 20,
            "transact_time": [DECISION_TS_MS + 100 * i for i in range(20)],
            "is_buyer_maker": [i % 2 == 0 for i in range(20)],
        }
    )
    orders = [
        SimOrder("TESTUSDT", DECISION_TS_MS, "buy", 10_000.0),
        SimOrder("TESTUSDT", DECISION_TS_MS + 1_000, "sell", 10_000.0),
    ]
    fee = 10_000.0 * 5.0 / 10_000
    assert hardened.run(orders, tape).net_return_bps == pytest.approx(
        -2 * fee / COSTS.reference_capital_usd * 10_000
    )
    assert flawed.run(orders, tape).net_return_bps == 0.0


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Stage 3: bar_close_exec")
def test_bar_close_exec(synthetic_tape: pl.DataFrame) -> None:
    """An order placed mid-bar never fills at that bar's close price (it fills from the ticks
    after decision time + latency); with the flag on it fills at exactly the 1-minute bar close.
    """
    hardened, flawed = _engines(Flaw.BAR_CLOSE_EXEC)
    order = SimOrder("TESTUSDT", DECISION_TS_MS + 2_000, "sell", 5_000.0)
    bar_close = 99.45  # placeholder: the close of the bar containing the decision
    assert hardened.submit(order, synthetic_tape).price != bar_close
    assert flawed.submit(order, synthetic_tape).price == bar_close


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Stage 3: survivorship")
def test_survivorship() -> None:
    """An injected delisted symbol appears in the universe for dates before its delisting date;
    with the flag on it is absent for every date.
    """
    hardened, flawed = _engines(Flaw.SURVIVORSHIP)
    before_delisting = date(2022, 6, 1)  # injected symbol "DELISTUSDT" delists later
    assert "DELISTUSDT" in hardened.universe_as_of(before_delisting)
    assert "DELISTUSDT" not in flawed.universe_as_of(before_delisting)
    assert "DELISTUSDT" not in flawed.universe_as_of(date(2024, 1, 1))


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Stage 3: optimistic_intrabar")
def test_optimistic_intrabar() -> None:
    """On a synthetic bar where the stop prints before the target, the trade records a loss;
    with the flag on it records the target's win.
    """
    hardened, flawed = _engines(Flaw.OPTIMISTIC_INTRABAR)
    ticks = pl.DataFrame(
        {
            "price": [100.0, 99.0, 101.0],  # stop at 99.0 prints before target at 101.0
            "quantity": [1.0, 1.0, 1.0],
            "transact_time": [DECISION_TS_MS, DECISION_TS_MS + 1_000, DECISION_TS_MS + 2_000],
        }
    )
    bar = pl.DataFrame({"open": [100.0], "high": [101.0], "low": [99.0], "close": [101.0]})
    assert hardened.resolve_stop_target(bar, ticks, stop_price=99.0, target_price=101.0) == "stop"
    assert flawed.resolve_stop_target(bar, ticks, stop_price=99.0, target_price=101.0) == "target"
