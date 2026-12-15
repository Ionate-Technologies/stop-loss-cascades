"""Cost, fill and ledger behaviour of the hardened engine (PRD Stage 3)."""

import math

import numpy as np
import polars as pl
import pytest

from stop_loss_cascades.backtest.costs import (
    CostParams,
    MarketState,
    funding_payment_usd,
    square_root_impact,
    taker_fee_usd,
)
from stop_loss_cascades.backtest.engine import BacktestEngine, Funding, SimOrder
from stop_loss_cascades.backtest.tape import Tape
from stop_loss_cascades.config import load_costs

COSTS = CostParams(taker_fee_bps=5.0)
QUIET = MarketState(sigma_daily=0.0, adv_quantity=1_000.0)


def tape_of(rows: list[tuple[int, float, float, bool]]) -> Tape:
    return Tape.from_frame(
        pl.DataFrame(
            rows,
            schema={
                "ts_ms": pl.Int64,
                "price": pl.Float64,
                "qty": pl.Float64,
                "is_buyer_maker": pl.Boolean,
            },
            orient="row",
        )
    )


def test_params_come_from_the_config() -> None:
    costs = CostParams.from_config(load_costs())
    assert costs == CostParams(taker_fee_bps=5.0)
    assert costs.fill_window_ms == 300_000


def test_fee_impact_and_funding_formulas() -> None:
    assert taker_fee_usd(10_000.0, COSTS) == pytest.approx(5.0)
    # Y x sigma x sqrt(size / volume) = 1 x 4% x sqrt(1%) = 0.4%
    assert square_root_impact(10.0, MarketState(0.04, 1_000.0), COSTS) == pytest.approx(0.004)
    assert funding_payment_usd(10_000.0, 0.0001) == pytest.approx(1.0)  # a long pays
    assert funding_payment_usd(-10_000.0, 0.0001) == pytest.approx(-1.0)  # a short receives


def test_impact_needs_a_traded_market() -> None:
    with pytest.raises(ValueError, match="volume"):
        square_root_impact(10.0, MarketState(0.04, 0.0), COSTS)


def test_fill_uses_only_its_own_side_after_latency() -> None:
    tape = tape_of(
        [
            (0, 100.0, 100.0, True),
            (249, 99.0, 100.0, True),  # too early by one millisecond
            (250, 98.0, 100.0, False),  # an aggressive buy
            (250, 97.0, 100.0, True),
            (260, 96.0, 100.0, False),
        ]
    )
    engine = BacktestEngine(COSTS)
    sold = engine.submit(SimOrder("T", 0, "sell", 5.0), tape, QUIET)
    bought = engine.submit(SimOrder("T", 0, "buy", 5.0), tape, QUIET)
    assert sold is not None and bought is not None
    assert (sold.price, bought.price) == pytest.approx((97.0, 98.0))


def test_unfilled_rest_is_cut_off_when_the_window_ends() -> None:
    tape = tape_of(
        [(1_000, 100.0, 20.0, True), (299_000, 90.0, 10.0, True), (400_000, 1, 1e6, True)]
    )
    fill = BacktestEngine(COSTS).submit(SimOrder("T", 0, "sell", 50.0), tape, QUIET)
    assert fill is not None
    assert fill.quantity == pytest.approx(3.0)  # 10% of 20 and of 10
    assert fill.price == pytest.approx((2 * 100 + 1 * 90) / 3)
    assert fill.ts_ms == 299_000


def test_no_trades_to_fill_against_gives_no_fill() -> None:
    tape = tape_of([(0, 100.0, 5.0, True), (1_000, 100.0, 5.0, False)])
    assert BacktestEngine(COSTS).submit(SimOrder("T", 0, "sell", 1.0), tape, QUIET) is None


def test_walk_matches_a_trade_by_trade_loop() -> None:
    rng = np.random.default_rng(0)
    n = 400
    ts = np.sort(rng.integers(0, 200_000, n))
    rows = [
        (int(t), float(p), float(q), bool(m))
        for t, p, q, m in zip(
            ts, rng.uniform(90, 110, n), rng.exponential(5, n), rng.random(n) < 0.5, strict=True
        )
    ]
    tape = tape_of(rows)
    engine = BacktestEngine(COSTS)
    for _ in range(50):
        start, quantity = int(rng.integers(0, 150_000)), float(rng.uniform(0.1, 60))
        side = "sell" if rng.random() < 0.5 else "buy"
        left, paid, last = quantity, 0.0, 0
        for t, p, q, maker in rows:
            if t < start + 250 or maker != (side == "sell") or left <= 0:
                continue
            take = min(left, 0.1 * q)
            left, paid, last = left - take, paid + take * p, t
        fill = engine.submit(SimOrder("T", start, side, quantity), tape, QUIET)
        assert fill is not None
        assert fill.quantity == pytest.approx(quantity - left)
        assert fill.price == pytest.approx(paid / (quantity - left))
        assert fill.ts_ms == last


def test_ledger_adds_up_for_a_short() -> None:
    """Short 10 at 100, pay away fees and impact, receive funding, cover at 98."""
    tape = tape_of(
        [(1_000, 100.0, 1e3, True), (5_000, 99.0, 1e3, False), (9_000, 98.0, 1e3, False)]
    )
    market = MarketState(sigma_daily=0.01, adv_quantity=1_000.0)
    orders = [SimOrder("T", 0, "sell", 10.0), SimOrder("T", 8_000, "buy", 10.0)]
    funding = Funding(np.array([1_000, 6_000, 9_500]), np.array([0.5, 0.001, 0.5]))
    result = BacktestEngine(COSTS).run(orders, tape, market, funding)
    impact = 0.01 * math.sqrt(0.01)
    assert result.gross_usd == pytest.approx(20.0)
    assert result.fee_usd == pytest.approx((1_000 + 980) * 5e-4)
    assert result.impact_usd == pytest.approx((1_000 + 980) * impact)
    # only the 6,000 ms funding time falls while the position is open; the mark is 99
    assert result.funding_usd == pytest.approx(10 * 99.0 * 0.001)
    expected = 20.0 - result.fee_usd - result.impact_usd + result.funding_usd
    assert result.net_usd == pytest.approx(expected)
    assert result.net_return_bps == pytest.approx(expected / 100_000 * 10_000)


def test_open_position_is_marked_at_the_last_print() -> None:
    tape = tape_of([(1_000, 100.0, 1e3, False), (9_000, 103.0, 1.0, True)])
    result = BacktestEngine(COSTS).run([SimOrder("T", 0, "buy", 2.0)], tape, QUIET)
    assert result.gross_usd == pytest.approx(6.0)


def test_position_may_not_exceed_the_reference_account() -> None:
    tape = tape_of([(0, 100.0, 1e6, False), (1_000, 100.0, 1e6, False)])
    engine = BacktestEngine(COSTS)
    engine.run([SimOrder("T", 0, "buy", 1_000.0)], tape, QUIET)
    with pytest.raises(ValueError, match="maximum position"):
        engine.run([SimOrder("T", 0, "buy", 1_100.0)], tape, QUIET)


def test_tape_reads_both_schemas_and_sorts_by_time() -> None:
    raw = pl.DataFrame(
        {
            "transact_time": [2, 1],
            "price": [20.0, 10.0],
            "quantity": [1.0, 1.0],
            "is_buyer_maker": [True, False],
        }
    )
    assert Tape.from_frame(raw).price.tolist() == [10.0, 20.0]


def test_tape_slices_and_joins() -> None:
    tape = tape_of([(t, float(t), 1.0, True) for t in range(10)])
    part = Tape.join([tape.between(2, 4), tape.between(7, 9)])
    assert part.ts_ms.tolist() == [2, 3, 7, 8]


def test_bar_without_a_later_trade_closes_at_the_last_price() -> None:
    tape = tape_of([(1_000, 100.0, 1.0, True), (70_000, 90.0, 1.0, True)])
    assert tape.bar_close(30_000) == 100.0
    assert tape.bar_close(65_000) == 90.0
    assert tape.bar_close(130_000) == 90.0


def test_stop_and_target_for_a_short() -> None:
    tape = tape_of([(0, 100.0, 1.0, True), (10, 98.0, 1.0, True), (20, 103.0, 1.0, False)])
    engine = BacktestEngine(COSTS)
    hit = engine.resolve_stop_target(
        tape, 0, 1_000, position=-1.0, stop_price=102.0, target_price=98.0
    )
    assert hit is not None and (hit.kind, hit.ts_ms) == ("target", 10)
    none = engine.resolve_stop_target(
        tape, 0, 1_000, position=-1.0, stop_price=110.0, target_price=90.0
    )
    assert none is None


def test_tape_refuses_prices_that_are_not_numbers() -> None:
    with pytest.raises(ValueError, match="not finite"):
        tape_of([(0, float("nan"), 1.0, True)])
