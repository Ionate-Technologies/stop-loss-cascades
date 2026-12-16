"""Gymnasium environment wrapping the backtester (PRD Stage 4).

`CascadeEnv` plays one break event per episode: 60 minutes in 15-second steps (240 steps).
The backtester mode (naive, hardened or a single flaw) is a constructor argument, so every
training variant uses the same environment code, and every fill comes from the Stage 3
engine on the event's own trades. Orders are simulated orders over historical data only.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from stop_loss_cascades.backtest.costs import CostParams, MarketState, funding_payment_usd
from stop_loss_cascades.backtest.engine import BacktestEngine, SimOrder, StopTargetHit
from stop_loss_cascades.backtest.flags import HARDENED, Flaw, FlawSet
from stop_loss_cascades.backtest.universe import Universe
from stop_loss_cascades.backtest.working import Part, WorkingOrder
from stop_loss_cascades.config import load_costs
from stop_loss_cascades.data.parquet import day_of
from stop_loss_cascades.features.build import BPS, CLIP, MARKET_FIELDS
from stop_loss_cascades.rl.episode_cache import (
    EPISODE_STEPS,
    STEP_TIMES_MS,
    Episode,
    EpisodeCache,
)

TARGET_POSITIONS: tuple[float, ...] = (0.0, -0.5, -1.0, 0.5, 1.0)
"""Flat, short 50%, short 100%, long 50%, long 100% of the reference notional."""

ACTIONS: tuple[tuple[float, bool], ...] = (
    *((target, False) for target in TARGET_POSITIONS),
    *((target, True) for target in TARGET_POSITIONS if target),
)
"""Target position, and whether a stop and a target are attached to it."""

STOP_TARGET_SIGMA = 0.25
"""Distance of the stop and of the target from the average entry price."""

AGENT_FIELDS: tuple[str, ...] = (
    "position",
    "unrealised_pnl",
    "time_since_break",
    "time_in_position",
)
OBS_FIELDS: tuple[str, ...] = (*MARKET_FIELDS, *AGENT_FIELDS)
OBS_DIM = len(OBS_FIELDS)
DRAWDOWN_PENALTY = 0.5

_DISTANCE = MARKET_FIELDS.index("distance_from_level")
_HOUR_MS = 3_600_000
_DUST = 1e-9
"""Positions and order sizes below this share of a full position count as zero."""


class CascadeEnv(gym.Env[np.ndarray, int]):
    """One episode per break event, 60 minutes in 15-second steps.

    Actions are target positions (see `ACTIONS`). Asking for a target again keeps it, and
    an order the market has not finished filling carries on; asking for another target
    cancels what is left. With a stop and target attached, the first of the two that
    trades closes the position. They are watched from the moment the entry has filled, or
    from the next step if it is still filling then. After a hit the agent is flat and may
    enter again at its next step.

    Reward: the step's change in account equity after costs, in basis points of reference
    capital, minus 0.5 x any increase in drawdown from the episode's equity peak. Whatever
    is open after the last step is closed with costs charged, and the episode terminates:
    nothing follows it, so there is no value to bootstrap.

    Args:
        episodes: Events to draw from.
        flaws: Backtester mode.
        costs: Cost parameters; configs/costs.yaml if omitted.
        universe: If given, only events of assets in the universe on their day are used:
            as of that day, or today's survivors with the SURVIVORSHIP flaw.
        seed: Seed of the event draws when `reset` gets none.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        episodes: EpisodeCache | None = None,
        flaws: FlawSet = HARDENED,
        costs: CostParams | None = None,
        universe: Universe | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.costs = costs or CostParams.from_config(load_costs())
        self.engine = BacktestEngine(self.costs, flaws, universe=universe)
        self.flaws = flaws
        self.episodes = episodes
        if episodes is not None and universe is not None:
            pairs = episodes.events.select("symbol", "break_ms").iter_rows()
            allowed = [s in self.engine.universe_as_of(day_of(ms)) for s, ms in pairs]
            self.episodes = episodes.subset(np.array(allowed, dtype=bool))
        self._first_seed = seed
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-CLIP, CLIP, shape=(OBS_DIM,), dtype=np.float32)

    # ------------------------------------------------------------------ gymnasium API

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode at a drawn event, or at ``options["event"]``."""
        if self.episodes is None:
            raise ValueError("this environment was built without episodes")
        if seed is None:
            seed, self._first_seed = self._first_seed, None
        super().reset(seed=seed)
        chosen = (options or {}).get("event")
        self.event = int(chosen) if chosen is not None else self.episodes.sample(self.np_random)
        self._start(self.episodes.episode(self.event))
        return self._observe(), {"event": self.event}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Move towards the action's target for 15 seconds."""
        begin, end = int(self._times[self._k]), int(self._times[self._k + 1])
        target, bracket = ACTIONS[int(action)]
        held, parts = self._position, []
        self._aim(target, begin)
        self._trade(target, bracket, begin, end, parts)
        self._k += 1
        done = self._k == EPISODE_STEPS
        if done and self._position:
            close = self._send(-self._position, end)
            self._book_all(close.complete(self._tape), parts)
        until = max(end, parts[-1].ts_ms) if done and parts else end
        self._pay_funding(begin, until, held, parts)

        equity = self._cash + self._position * self._prices[self._k]
        change = (equity - self._equity) / self.costs.reference_capital_usd * BPS
        self._equity = equity
        self._peak = max(self._peak, equity)
        drawdown = (self._peak - equity) / self.costs.reference_capital_usd * BPS
        reward = change - DRAWDOWN_PENALTY * max(drawdown - self._drawdown, 0.0)
        self._drawdown = drawdown
        info = self._summary() if done else {}
        return self._observe(), float(reward), done, False, info

    @property
    def price(self) -> float:
        """Last trade price at the current step."""
        return float(self._prices[self._k])

    @property
    def net_bps(self) -> float:
        """Net result so far, open position marked at the last price."""
        return self._equity / self.costs.reference_capital_usd * BPS

    # ---------------------------------------------------------------------- episode

    def _start(self, episode: Episode) -> None:
        self._episode = episode
        self._tape = episode.tape
        self._times = episode.break_ms + STEP_TIMES_MS
        index = np.searchsorted(self._tape.ts_ms, self._times, side="right") - 1
        self._prices = self._tape.price[np.clip(index, 0, None)]
        self._market = episode.market
        if Flaw.LOOKAHEAD_LEVELS in self.flaws:
            self._market = episode.market.copy()
            self._market[:, _DISTANCE] = episode.lookahead_distance
        self._state = MarketState(
            sigma_daily=episode.sigma_bps / BPS * 24**0.5, adv_quantity=episode.adv_quantity
        )
        self._dust = _DUST * self.costs.reference_capital_usd / self._prices[0]
        self._k = 0
        self._cash = self._position = self._entry_price = 0.0
        self._opened_ms = 0
        self._order: WorkingOrder | None = None
        self._target, self._goal = 0.0, 0.0
        self._equity = self._peak = self._drawdown = 0.0
        self._fee = self._impact = self._funding = self._turnover = 0.0
        self._orders = 0

    def _aim(self, target: float, now: int) -> None:
        """Set the position to reach and send or replace the order for it."""
        if target != self._target:
            notional = self.costs.reference_capital_usd * self.costs.max_position_multiple
            self._target, self._goal = target, target * notional / self._prices[self._k]
            self._order = None
        if self._order is None and abs(self._goal - self._position) > self._dust:
            level = self._episode.level_price if self._k == 0 else None
            self._order = self._send(self._goal - self._position, now, level)

    def _send(self, quantity: float, at: int, trigger: float | None = None) -> WorkingOrder:
        side = "buy" if quantity > 0 else "sell"
        order = SimOrder(self._episode.symbol, at, side, abs(quantity), trigger)
        self._orders += 1
        return WorkingOrder(self.engine, order, self._state)

    def _trade(self, target: float, bracket: bool, begin: int, end: int, parts: list[Part]) -> None:
        """Fill the open order and watch the stop and target until ``end``."""
        hit = None
        watching = bracket and self._position * target > 0
        if watching:
            hit = self._first_hit(begin - 1, end)
        self._fill(hit.ts_ms if hit else end, parts)
        if bracket and not watching and self._order is None and self._position * target > 0:
            hit = self._first_hit(parts[-1].ts_ms, end)
        if hit is None:
            return
        self._target = self._goal = 0.0
        self._order = self._send(-self._position, hit.ts_ms, hit.price)
        if hit.ts_ms >= end:  # only the intrabar flaw looks past the step: book it at once
            self._book_all(self._order.complete(self._tape), parts)
            self._order = None
        else:
            self._fill(end, parts)

    def _first_hit(self, after: int, until: int) -> StopTargetHit | None:
        """First print at the stop or the target after ``after`` and before ``until``."""
        if after >= until - 1:
            return None
        width = STOP_TARGET_SIGMA * self._episode.sigma_bps / BPS * self._entry_price
        sign = 1.0 if self._position > 0 else -1.0
        return self.engine.resolve_stop_target(
            self._tape, after, until - 1,
            position=self._position,
            stop_price=self._entry_price - sign * width,
            target_price=self._entry_price + sign * width,
        )  # fmt: skip

    def _fill(self, until: int, parts: list[Part]) -> None:
        if self._order is None:
            return
        part = self._order.advance(self._tape, until)
        if part is not None:
            self._book_all([part], parts)
        if not self._order.open:
            self._order = None

    def _book_all(self, new: list[Part], parts: list[Part]) -> None:
        for part in new:
            before, after = self._position, self._position + part.signed_quantity
            if abs(after) <= self._dust:
                after = 0.0
            if before * after <= 0:  # opened, closed or turned round
                self._entry_price, self._opened_ms = part.price, part.ts_ms
            elif abs(after) > abs(before):
                added = part.signed_quantity * part.price
                self._entry_price = (before * self._entry_price + added) / after
            self._position = after
            notional = part.signed_quantity * part.price
            self._cash -= notional + part.fee_usd + part.impact_usd
            self._fee += part.fee_usd
            self._impact += part.impact_usd
            self._turnover += abs(notional)
            parts.append(part)

    def _pay_funding(self, begin: int, end: int, held: float, parts: list[Part]) -> None:
        """Funding on the position held going into each settlement in ``(begin, end]``."""
        funding = self._episode.funding
        if Flaw.NO_COSTS in self.flaws or not len(funding.ts_ms):
            return
        lo, hi = np.searchsorted(funding.ts_ms, (begin, end), side="right")
        for at, rate in zip(funding.ts_ms[lo:hi], funding.rate[lo:hi], strict=True):
            position = held + sum(p.signed_quantity for p in parts if p.ts_ms < at)
            value = position * self._tape.price_at(int(at))
            paid = funding_payment_usd(value, float(rate))
            self._cash -= paid
            self._funding -= paid

    def _observe(self) -> np.ndarray:
        obs = np.empty(OBS_DIM, dtype=np.float32)
        obs[: len(MARKET_FIELDS)] = self._market[self._k]
        price, capital = self._prices[self._k], self.costs.reference_capital_usd
        held_ms = self._times[self._k] - self._opened_ms if self._position else 0
        profit = self._position * (price - self._entry_price) / capital * BPS
        obs[-4] = self._position * price / capital
        obs[-3] = np.clip(profit / self._episode.sigma_bps, -CLIP, CLIP)
        obs[-2] = self._k / EPISODE_STEPS
        obs[-1] = max(held_ms, 0) / _HOUR_MS
        return obs

    def _summary(self) -> dict[str, Any]:
        """P&L of the finished episode in basis points of reference capital."""
        scale = BPS / self.costs.reference_capital_usd
        net = self.net_bps
        return {
            "event": self.event,
            "net_bps": net,
            "gross_bps": net + (self._fee + self._impact - self._funding) * scale,
            "fee_bps": self._fee * scale,
            "impact_bps": self._impact * scale,
            "funding_bps": self._funding * scale,
            "turnover": self._turnover / self.costs.reference_capital_usd,
            "orders": self._orders,
        }
