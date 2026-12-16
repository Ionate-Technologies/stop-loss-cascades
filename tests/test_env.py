"""Dynamics of CascadeEnv (PRD Stage 4)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest
from gymnasium.utils.env_checker import check_env

from stop_loss_cascades.backtest.costs import CostParams, MarketState
from stop_loss_cascades.backtest.engine import BacktestEngine, Funding, SimOrder
from stop_loss_cascades.backtest.flags import HARDENED, NAIVE, Flaw, single_flaw
from stop_loss_cascades.backtest.tape import Tape
from stop_loss_cascades.backtest.universe import Listing, Universe
from stop_loss_cascades.backtest.working import WorkingOrder
from stop_loss_cascades.data.parquet import day_start_ms
from stop_loss_cascades.rl.env import ACTIONS, CascadeEnv
from stop_loss_cascades.rl.episode_cache import EpisodeCache

COSTS = CostParams(taker_fee_bps=5.0)
BREAK = 1_700_000_040_000
"""The start of a 1-minute bar."""
END = BREAK + 3_600_000
DEEP = 1e7
FLAT, SHORT, LONG = 0, 2, 4
SHORT_WITH_STOP = ACTIONS.index((-1.0, True))


def tape_of(rows: list[tuple[int, float, float, bool]]) -> Tape:
    """Rows of (ms after the break, price, quantity, aggressive sell)."""
    ms, price, quantity, sell = zip(*rows, strict=True)
    return Tape(
        BREAK + np.array(ms), np.array(price, float), np.array(quantity, float), np.array(sell)
    )


def path(points: dict[int, float], quantity: float = DEEP) -> Tape:
    """Both sides trade every 100 ms at the last listed price."""
    ms = np.arange(0, 3_960_000, 100)
    keys = np.array(sorted(points))
    price = np.array([points[k] for k in keys])[np.searchsorted(keys, ms, side="right") - 1]
    ms, price = np.repeat(ms, 2), np.repeat(price, 2)
    side = np.tile([True, False], len(ms) // 2)
    return Tape(BREAK + ms, price, np.full(len(ms), quantity), side)


def random_tape(seed: int, quantity: float) -> Tape:
    rng = np.random.default_rng(seed)
    n = 40_000
    ms = np.sort(rng.integers(0, 3_960_000, n))
    ms[0] = 0
    price = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    return Tape(BREAK + ms, price, rng.exponential(quantity, n), rng.random(n) < 0.5)


def cache_of(*tapes: Tape, symbols=None, funding=None, sigma=40.0, adv=1e9, **columns):
    """An in-memory cache with one down-break per tape."""
    n = len(tapes)
    stops = np.cumsum([t.size for t in tapes])
    events = pl.DataFrame(
        {
            "symbol": symbols or ["T"] * n,
            "break_ms": [BREAK] * n,
            "end_ms": [BREAK + 3_960_250] * n,
            "direction": ["down"] * n,
            "level_price": [100.0] * n,
            "level_types": [["round_number"]] * n,
            "sigma_bps": [sigma] * n,
            "adv_quantity": [adv] * n,
            "tape_from": stops - [t.size for t in tapes],
            "tape_to": stops,
            **columns,
        }
    )
    joined = tuple(
        np.concatenate([getattr(t, f) for t in tapes])
        for f in ("ts_ms", "price", "quantity", "is_sell")
    )
    market = np.zeros((n, 241, 22), dtype=np.float32)
    market[:, :, 21] = 7.0
    return EpisodeCache(events, market, joined, np.arange(n), funding or {})


def play(env: CascadeEnv, actions: list[int], event: int = 0):
    """Play the actions, the last one repeated to the end; rewards and the summary."""
    env.reset(options={"event": event})
    rewards, info = [], {}
    for k in range(240):
        _, reward, done, _, info = env.step(actions[min(k, len(actions) - 1)])
        rewards.append(reward)
    assert done
    return np.array(rewards), info


# ------------------------------------------------------------------- working orders


@pytest.mark.parametrize(
    "flaws",
    [HARDENED, NAIVE, *(single_flaw(f) for f in Flaw)],
    ids=lambda f: "+".join(sorted(f)) if len(f) < 7 else "naive",
)
@pytest.mark.parametrize("quantity", [1.0, 30.0, 5_000.0])
def test_an_order_worked_in_steps_fills_exactly_like_one_call(flaws, quantity) -> None:
    tape, market = random_tape(1, 2.0), MarketState(0.04, 1e5)
    engine = BacktestEngine(COSTS, flaws)
    order = SimOrder("T", BREAK + 7_000, "sell", quantity, trigger_price=99.0)
    whole = engine.submit(order, tape, market)
    working, parts = WorkingOrder(engine, order, market), []
    for until in range(BREAK, BREAK + 400_000, 15_000):
        part = working.advance(tape, until)
        parts += [part] if part else []
    assert whole is not None and not working.open
    assert -sum(p.signed_quantity for p in parts) == pytest.approx(whole.quantity)
    notional = -sum(p.signed_quantity * p.price for p in parts)
    assert notional == pytest.approx(whole.notional_usd)
    assert sum(p.fee_usd for p in parts) == pytest.approx(whole.fee_usd)
    assert sum(p.impact_usd for p in parts) == pytest.approx(whole.impact_usd)
    assert parts[-1].ts_ms == whole.ts_ms


# -------------------------------------------------------------- agreement with engine


@pytest.mark.parametrize("flaws", [HARDENED, single_flaw(Flaw.NO_COSTS), NAIVE])
def test_episode_pays_what_the_engine_pays_for_the_same_orders(flaws) -> None:
    """Short at the break, turn long after 10 minutes, flat after 30.

    The first funding time falls between the second decision and its fill.
    """
    tape = random_tape(5, 5_000.0)
    paid = Funding(np.array([BREAK + 600_100, BREAK + 1_200_000]), np.array([3e-4, -1e-4]))
    env = CascadeEnv(cache_of(tape, funding={"T": paid}), flaws, COSTS)
    rewards, info = play(env, [SHORT] * 40 + [LONG] * 80 + [FLAT])

    price = [tape.price_at(BREAK + ms) for ms in (0, 600_000)]
    short, long = (100_000 / p for p in price)
    engine = BacktestEngine(COSTS, flaws)
    orders = [
        SimOrder("T", BREAK, "sell", short, trigger_price=100.0),
        SimOrder("T", BREAK + 600_000, "buy", short + long),
        SimOrder("T", BREAK + 1_800_000, "sell", long),
    ]
    result = engine.run(orders, tape, MarketState(40e-4 * 24**0.5, 1e9), paid)
    assert info["net_bps"] == pytest.approx(result.net_return_bps)
    assert info["gross_bps"] == pytest.approx(result.gross_usd / 10)
    assert info["fee_bps"] == pytest.approx(result.fee_usd / 10)
    assert info["impact_bps"] == pytest.approx(result.impact_usd / 10)
    assert info["funding_bps"] == pytest.approx(result.funding_usd / 10)
    assert info["orders"] == 3


def test_open_position_is_closed_after_the_last_step_with_costs() -> None:
    tape = path({0: 100.0, 3_600_000: 98.0})
    _, info = play(CascadeEnv(cache_of(tape), costs=COSTS), [SHORT])
    assert info["gross_bps"] == pytest.approx(200.0)
    assert info["fee_bps"] == pytest.approx(5 + 5 * 0.98)
    assert info["orders"] == 2


def test_staying_flat_earns_nothing() -> None:
    rewards, info = play(CascadeEnv(cache_of(random_tape(2, 10.0)), costs=COSTS), [FLAT])
    assert (rewards == 0).all()
    assert info["net_bps"] == 0 and info["orders"] == 0


# ------------------------------------------------------------------------ the reward


def test_rewards_add_up_to_net_minus_half_the_drawdown_increases() -> None:
    """Short from 100: down to 99 (+100 bps), up to 101 (-100), back to 100."""
    tape = path({0: 100.0, 60_000: 99.0, 120_000: 101.0, 180_000: 100.0})
    env = CascadeEnv(cache_of(tape), {Flaw.NO_COSTS, Flaw.NO_SIZE_SLIPPAGE}, COSTS)
    rewards, info = play(env, [SHORT])
    assert info["net_bps"] == pytest.approx(0.0)
    assert rewards[3] == pytest.approx(100.0)  # the step that ends on the move
    assert rewards[7] == pytest.approx(-200.0 - 0.5 * 200.0)
    assert rewards.sum() == pytest.approx(0.0 - 0.5 * 200.0)


# ---------------------------------------------------------------------- slow markets


def test_unfinished_order_carries_on_while_the_target_stands() -> None:
    """1,000 units at a 10% share of 10 units a second take 1,000 seconds."""
    rows = [(s * 1_000 + 300, 100.0, 10.0, True) for s in range(3_700)]
    env = CascadeEnv(cache_of(tape_of([(0, 100.0, 1.0, True), *rows])), costs=COSTS)
    env.reset(options={"event": 0})
    held = [env.step(SHORT)[0][-4] for _ in range(80)]
    assert held[0] == pytest.approx(-0.015)
    assert held[9] == pytest.approx(-0.15)
    assert held[-1] == pytest.approx(-1.0, abs=1e-6)


def test_changing_the_target_cancels_what_is_left() -> None:
    rows = [(s * 1_000 + 300, 100.0, 10.0, s % 2 == 0) for s in range(3_700)]
    env = CascadeEnv(cache_of(tape_of([(0, 100.0, 1.0, True), *rows])), costs=COSTS)
    env.reset(options={"event": 0})
    for _ in range(10):
        obs = env.step(SHORT)[0]
    assert obs[-4] == pytest.approx(-0.075)
    for _ in range(20):
        obs = env.step(FLAT)[0]
    assert obs[-4] == 0.0


# ------------------------------------------------------------------- stop and target

# sigma 40 bps puts the pair 10 bps from entry: for a short at 100, 100.1 and 99.9


def test_stop_closes_the_position_at_a_loss_and_the_target_at_a_gain() -> None:
    for move, gross in ((100.2, -20.0), (99.8, 20.0)):
        env = CascadeEnv(cache_of(path({0: 100.0, 20_000: move})), costs=COSTS)
        env.reset(options={"event": 0})
        env.step(SHORT_WITH_STOP)
        obs, *_ = env.step(SHORT_WITH_STOP)
        assert obs[-4] == 0.0
        _, info = play(env, [SHORT_WITH_STOP] * 2 + [FLAT])
        assert info["gross_bps"] == pytest.approx(gross)
        assert info["orders"] == 2


def test_without_the_pair_the_position_stays_open() -> None:
    env = CascadeEnv(cache_of(path({0: 100.0, 20_000: 100.2})), costs=COSTS)
    env.reset(options={"event": 0})
    env.step(SHORT)
    assert env.step(SHORT)[0][-4] == pytest.approx(-1.002)


def test_stop_is_not_watched_before_the_entry_fills() -> None:
    """The price is beyond the stop only between the break and the fill."""
    tape = path({0: 100.0, 100: 100.3, 200: 100.0})
    env = CascadeEnv(cache_of(tape), costs=COSTS)
    env.reset(options={"event": 0})
    assert env.step(SHORT_WITH_STOP)[0][-4] == pytest.approx(-1.0)


def test_a_hit_exactly_on_a_step_boundary_counts() -> None:
    tape = path({0: 100.0, 15_000: 100.2, 15_100: 100.0})
    env = CascadeEnv(cache_of(tape), costs=COSTS)
    env.reset(options={"event": 0})
    env.step(SHORT_WITH_STOP)
    assert env.step(SHORT_WITH_STOP)[0][-4] == 0.0


def test_intrabar_flaw_turns_a_stop_into_a_win_even_when_the_target_comes_steps_later() -> None:
    """Stop at 20 s, target at 50 s, all inside the first 1-minute bar."""
    tape = path({0: 100.0, 20_000: 100.2, 50_000: 99.8})
    actions = [SHORT_WITH_STOP] * 2 + [FLAT]
    _, honest = play(CascadeEnv(cache_of(tape), costs=COSTS), actions)
    flawed_env = CascadeEnv(cache_of(tape), single_flaw(Flaw.OPTIMISTIC_INTRABAR), COSTS)
    _, flawed = play(flawed_env, actions)
    flawed_env.reset(options={"event": 0})
    flawed_env.step(SHORT_WITH_STOP)
    assert flawed_env.step(SHORT_WITH_STOP)[0][-4] == 0.0  # booked in the step of the stop
    assert honest["gross_bps"] == pytest.approx(-20.0)
    assert flawed["gross_bps"] == pytest.approx(20.0)
    next_bar = path({0: 100.0, 20_000: 100.2, 60_000: 99.8})
    env = CascadeEnv(cache_of(next_bar), single_flaw(Flaw.OPTIMISTIC_INTRABAR), COSTS)
    assert play(env, actions)[1]["gross_bps"] == pytest.approx(-20.0)


# ------------------------------------------------------------------------ the flaws


def test_touch_flaw_sells_the_break_at_the_level() -> None:
    tape = path({0: 99.95, 100: 99.0})
    _, honest = play(CascadeEnv(cache_of(tape), costs=COSTS), [SHORT])
    touch = CascadeEnv(cache_of(tape), single_flaw(Flaw.FILL_AT_TOUCH), COSTS)
    _, flawed = play(touch, [SHORT])
    assert honest["gross_bps"] == pytest.approx(0.0, abs=1e-9)
    assert flawed["gross_bps"] == pytest.approx(1.0 / 99.95 * 1e4)


def test_bar_close_flaw_knows_the_end_of_the_minute() -> None:
    tape = path({0: 100.0, 5_000: 101.0})
    env = CascadeEnv(cache_of(tape), single_flaw(Flaw.BAR_CLOSE_EXEC), COSTS)
    _, info = play(env, [SHORT] + [FLAT])
    assert info["gross_bps"] == pytest.approx(0.0, abs=1e-9)  # in and out at the close, 101
    _, honest = play(CascadeEnv(cache_of(tape), costs=COSTS), [SHORT] + [FLAT])
    assert honest["gross_bps"] == pytest.approx(-100.0)


def test_lookahead_flaw_changes_only_the_distance_the_agent_sees() -> None:
    cache = cache_of(random_tape(2, 100.0))
    honest = CascadeEnv(cache, costs=COSTS).reset(options={"event": 0})[0]
    env = CascadeEnv(cache, single_flaw(Flaw.LOOKAHEAD_LEVELS), COSTS)
    flawed = env.reset(options={"event": 0})[0]
    changed = np.flatnonzero(honest != flawed)
    assert changed.tolist() == [6]  # distance_from_level
    assert flawed[6] == 7.0


def test_survivorship_flaw_hides_the_delisted_asset() -> None:
    cache = cache_of(
        random_tape(1, 10.0), random_tape(2, 10.0), random_tape(3, 10.0),
        symbols=["GONE", "KEPT", "GONE"],
        break_ms=[BREAK, BREAK, day_start_ms(date(2024, 6, 1))],
    )  # fmt: skip
    listed = date(2020, 1, 1)
    universe = Universe((Listing("KEPT", listed), Listing("GONE", listed, date(2024, 1, 1))))
    honest = CascadeEnv(cache, costs=COSTS, universe=universe)
    assert honest.episodes.events["symbol"].to_list() == ["GONE", "KEPT"]
    flawed = CascadeEnv(cache, single_flaw(Flaw.SURVIVORSHIP), COSTS, universe)
    assert flawed.episodes.events["symbol"].to_list() == ["KEPT"]


# ------------------------------------------------------------------------- honesty


def test_hardened_steps_do_not_depend_on_later_trades() -> None:
    rng = np.random.default_rng(0)
    actions = rng.integers(0, len(ACTIONS), 240).tolist()
    tape = random_tape(9, 300.0)
    for steps in (3, 50, 170):
        cut = BREAK + steps * 15_000
        later = tape.ts_ms > cut
        other = Tape(
            tape.ts_ms, np.where(later, tape.price * 1.5, tape.price), tape.quantity, tape.is_sell
        )
        seen = []
        for market in (tape, other):
            env = CascadeEnv(cache_of(market), costs=COSTS)
            env.reset(options={"event": 0})
            seen.append([env.step(a)[:2] for a in actions[:steps]])
        for (obs_a, reward_a), (obs_b, reward_b) in zip(*seen, strict=True):
            np.testing.assert_array_equal(obs_a, obs_b)
            assert reward_a == reward_b


def test_random_play_balances_the_books_in_every_mode() -> None:
    """Net is gross less costs, and gross is the sum of the cash the fills moved."""
    rng = np.random.default_rng(4)
    for flaws in (HARDENED, NAIVE, *(single_flaw(f) for f in Flaw)):
        env = CascadeEnv(cache_of(random_tape(6, 300.0), adv=1e6), flaws, COSTS)
        _, info = play(env, rng.integers(0, len(ACTIONS), 240).tolist())
        costs = info["fee_bps"] + info["impact_bps"] - info["funding_bps"]
        assert info["net_bps"] == pytest.approx(info["gross_bps"] - costs)
        assert env._position == 0.0
        if Flaw.NO_COSTS in flaws:
            assert info["fee_bps"] == 0.0
        else:
            assert info["fee_bps"] == pytest.approx(info["turnover"] * 5.0)


def test_env_passes_check_env() -> None:
    cache = cache_of(random_tape(1, 100.0), random_tape(2, 100.0))
    check_env(CascadeEnv(cache, costs=COSTS), skip_render_check=True)


def test_same_seed_gives_the_same_events() -> None:
    cache = cache_of(*(random_tape(i, 10.0) for i in range(5)))
    draws = []
    for _ in range(2):
        env = CascadeEnv(cache, costs=COSTS, seed=11)
        draws.append([env.reset()[1]["event"] for _ in range(20)])
    assert draws[0] == draws[1]
    assert len(set(draws[0])) > 1


def test_reset_without_episodes_is_an_error() -> None:
    with pytest.raises(ValueError, match="without episodes"):
        CascadeEnv().reset()
