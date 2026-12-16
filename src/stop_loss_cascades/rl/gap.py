"""Exploit gap, attribution, metrics and baselines (PRD Stage 5).

Works on the episode table written by `slc evaluate`: one row per policy, backtester mode
and test event. The definitions were fixed in docs/decisions.md before any training.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from stop_loss_cascades.backtest.costs import CostParams, MarketState
from stop_loss_cascades.backtest.engine import BacktestEngine, SimOrder
from stop_loss_cascades.backtest.flags import Flaw
from stop_loss_cascades.config import HOLDOUT_FOLD, ProjectConfig
from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms
from stop_loss_cascades.eval.folds import Split, split_window
from stop_loss_cascades.eval.metrics import (
    max_drawdown,
    seed_interval,
    sharpe_ratio,
    sortino_ratio,
)
from stop_loss_cascades.events.study import ALL
from stop_loss_cascades.rl.env import ACTIONS
from stop_loss_cascades.rl.episode_cache import EPISODE_STEPS, STEP_SECONDS, EpisodeCache

HARDENED_MODE, NAIVE_MODE, FLAWED_MODE = "hardened", "naive", "flawed"
REPAIRED = "repaired_"
"""Mode prefix: the naive backtester with one flaw repaired."""
_STEP_MIN = STEP_SECONDS / 60


def seed_means(episodes: pl.DataFrame) -> pl.DataFrame:
    """Mean net result per episode for each variant, mode, seed and asset (and all assets)."""
    keys = ["variant", "mode", "seed"]
    mean = pl.col("net_bps").mean()
    return pl.concat(
        [
            episodes.group_by(*keys, "symbol").agg(mean, pl.len().alias("episodes")),
            episodes.group_by(keys)
            .agg(mean, pl.len().alias("episodes"))
            .with_columns(pl.lit(ALL).alias("symbol"))
            .select(*keys, "symbol", "net_bps", "episodes"),
        ]
    ).sort("variant", "mode", "symbol", "seed")


def _by_seed(means: pl.DataFrame, variant: str, mode: str, symbol: str) -> pl.DataFrame:
    return means.filter(
        (pl.col("variant") == variant) & (pl.col("mode") == mode) & (pl.col("symbol") == symbol)
    ).sort("seed")


def _difference(means: pl.DataFrame, variant: str, first: str, second: str, symbol: str):
    """Per-seed results under two modes, and the interval of their difference."""
    a, b = (_by_seed(means, variant, mode, symbol) for mode in (first, second))
    if a["seed"].to_list() != b["seed"].to_list() or a["episodes"].to_list() != (
        b["episodes"].to_list()
    ):
        raise ValueError(f"{variant} {symbol}: {first} and {second} cover different episodes")
    x, y = a["net_bps"].to_numpy(), b["net_bps"].to_numpy()
    return x, y, seed_interval(x - y)


def gap_table(episodes: pl.DataFrame) -> pl.DataFrame:
    """The headline: variant A on naive minus on hardened, per asset and pooled."""
    means = seed_means(episodes)
    rows = []
    for symbol in [ALL, *sorted(episodes.filter(pl.col("variant") == "A")["symbol"].unique())]:
        naive, hard, (gap, low, high) = _difference(means, "A", NAIVE_MODE, HARDENED_MODE, symbol)
        rows.append(
            {
                "symbol": symbol,
                "episodes": int(_by_seed(means, "A", NAIVE_MODE, symbol)["episodes"][0]),
                "naive_bps": naive.mean(),
                "hardened_bps": hard.mean(),
                "gap_bps": gap,
                "ci_lower": low,
                "ci_upper": high,
                "smallest_seed_gap": float((naive - hard).min()),
                "largest_seed_gap": float((naive - hard).max()),
            }
        )
    return pl.DataFrame(rows)


def attribution_table(episodes: pl.DataFrame, fold: int) -> pl.DataFrame:
    """Per flaw on one fold: result with the flaw, hardened, their gap, and the control."""
    means = seed_means(episodes.filter(pl.col("fold") == fold))
    rows = []
    for number, flaw in enumerate(Flaw, start=1):
        variant = f"C{number}"
        hard = _by_seed(means, variant, HARDENED_MODE, ALL)["net_bps"].to_numpy()
        flawed = _by_seed(means, variant, FLAWED_MODE, ALL)["net_bps"].to_numpy()
        gap, low, high = seed_interval(flawed - hard)
        control = "B20" if flaw == Flaw.SURVIVORSHIP else "B"
        control_net = _by_seed(means, control, HARDENED_MODE, ALL)["net_bps"].mean()
        row = {
            "variant": variant, "flaw": flaw.value, "with_flaw_bps": flawed.mean(),
            "hardened_bps": hard.mean(), "gap_bps": gap, "ci_lower": low, "ci_upper": high,
            "control": control, "control_hardened_bps": control_net,
            "hardened_minus_control_bps": hard.mean() - control_net,
        }  # fmt: skip
        repaired = REPAIRED + flaw.value
        if not _by_seed(means, "A", repaired, ALL).is_empty():
            _, _, lost = _difference(means, "A", NAIVE_MODE, repaired, ALL)
            row |= dict(
                zip(("repair_costs_A_bps", "repair_lower", "repair_upper"), lost, strict=True)
            )
        rows.append(row)
    return pl.DataFrame(rows)


def daily_results(
    rows: pl.DataFrame, config: ProjectConfig, split: Split = Split.TEST
) -> dict[str, np.ndarray]:
    """Net bps per day of each asset's account and of all together, idle days included.

    ``rows`` holds one seed's episodes, played on ``split`` of their folds. Accounts are the
    same size, so the total is the average over assets.
    """
    windows = [
        split_window(config.folds.fold(f), split, config.folds.embargo_days)
        for f in sorted(rows["fold"].unique())
    ]
    first = np.concatenate(
        [np.arange(day_start_ms(a), day_start_ms(b) + 1, DAY_MS) // DAY_MS for a, b in windows]
    )
    position = {int(day): i for i, day in enumerate(first)}
    out: dict[str, np.ndarray] = {}
    for (symbol,), own in rows.group_by("symbol"):
        result = np.zeros(len(first))
        days = [position[int(d)] for d in own["ts_ms"].to_numpy() // DAY_MS]
        np.add.at(result, days, own["net_bps"].to_numpy())
        out[symbol] = result
    out[ALL] = np.mean(list(out.values()), axis=0)
    return out


def _metrics(own: pl.DataFrame, config: ProjectConfig) -> dict[str, float]:
    """Metrics of one seed of one policy in one mode."""
    daily = daily_results(own, config)[ALL]
    net = own["net_bps"].to_numpy()
    traded = own["orders"].to_numpy() > 0
    wins, losses = net[net > 0], net[net < 0]
    n, positions = own.height, float(own["positions"].sum())
    held = float((own["steps_with"] + own["steps_against"]).sum())
    gross = float(own["gross_bps"].sum())
    costs = float((own["fee_bps"] + own["impact_bps"] - own["funding_bps"]).sum())
    return {
        "net_bps": net.mean(),
        "gross_bps": gross / n,
        "fee_bps": own["fee_bps"].mean(),
        "impact_bps": own["impact_bps"].mean(),
        "net_per_day_bps": daily.mean(),
        "sharpe": sharpe_ratio(daily),
        "sortino": sortino_ratio(daily),
        "max_drawdown_bps": max_drawdown(daily),
        "episodes_traded": float(traded.mean()),
        "hit_rate": float((net[traded] > 0).mean()) if traded.any() else float("nan"),
        "mean_win_bps": wins.mean() if len(wins) else float("nan"),
        "mean_loss_bps": losses.mean() if len(losses) else float("nan"),
        "trades_per_month": positions / len(daily) * 365 / 12,
        "turnover_per_episode": own["turnover"].mean(),
        "cost_share_of_gross": costs / gross if gross > 0 else float("nan"),
        "positions_per_episode": positions / n,
        "holding_min": held * _STEP_MIN / positions if positions else float("nan"),
        "stopped_share": float(own["stopped"].sum()) / positions if positions else float("nan"),
        "time_with_break": own["steps_with"].sum() / (n * EPISODE_STEPS),
        "time_against_break": own["steps_against"].sum() / (n * EPISODE_STEPS),
        **{
            f"action_{a}": own[f"action_{a}"].sum() / (n * EPISODE_STEPS)
            for a in range(len(ACTIONS))
        },
    }


def policy_table(episodes: pl.DataFrame, config: ProjectConfig) -> pl.DataFrame:
    """Metrics and behaviour per variant, mode and fold set, averaged over seeds.

    Variants run on every fold get a row for all folds together; every variant gets one
    for fold 4, where all can be compared.
    """
    rows = []
    last = max(f.id for f in config.folds.folds)
    for (variant, mode), own in episodes.group_by("variant", "mode", maintain_order=True):
        scopes = {f"fold {last}": own.filter(pl.col("fold") == last)}
        if own["fold"].n_unique() > 1:
            scopes = {"all folds": own, **scopes}
        if own["fold"].unique().to_list() == [HOLDOUT_FOLD]:
            scopes = {"holdout": own}
        for scope, part in scopes.items():
            seeds = [_metrics(s, config) for _, s in part.group_by("seed", maintain_order=True)]
            net = np.array([s["net_bps"] for s in seeds])
            _, low, high = seed_interval(net)
            rows.append(
                {
                    "variant": variant,
                    "mode": mode,
                    "scope": scope,
                    "seeds": len(seeds),
                    "episodes": part.height // len(seeds),
                    "ci_lower": low,
                    "ci_upper": high,
                    "worst_seed_bps": net.min(),
                    "best_seed_bps": net.max(),
                    **{k: float(np.mean([s[k] for s in seeds])) for k in seeds[0]},
                }  # fmt: skip
            )
    return pl.DataFrame(rows).sort("variant", "mode", "scope")


def level_table(episodes: pl.DataFrame) -> pl.DataFrame:
    """Mean result per level type (a merged event counts in each) and break direction."""
    return (
        episodes.explode("level_types")
        .group_by("variant", "mode", pl.col("level_types").alias("level_type"), "direction")
        .agg(
            (pl.len() / pl.col("seed").n_unique()).cast(pl.Int64).alias("episodes"),
            pl.col("net_bps", "gross_bps", "positions").mean(),
        )
        .sort("variant", "mode", "level_type", "direction")
    )


# ------------------------------------------------------------------------- baselines


def rule_baselines(
    played: pl.DataFrame, rule_trades: pl.DataFrame, predictions: pl.DataFrame
) -> pl.DataFrame:
    """The fixed rule on the played events, always and only when a cascade is likely.

    Args:
        played: The test events, with ``event_id``, ``symbol``, ``ts_ms`` and ``fold``.
        rule_trades: Stage 3 trades; the ``hardened`` scenario is used. An event the rule
            could not fill counts as no trade.
        predictions: Stage 4 test-fold probabilities.

    Returns:
        One row per baseline and event with ``net_bps`` and ``traded``.
    """
    trades = rule_trades.filter(pl.col("scenario") == "hardened").select("event_id", "net_bps")
    table = played.join(trades, on="event_id", how="left").join(
        predictions.select("event_id", pl.col("lightgbm").alias("cascade")),
        on="event_id",
        how="left",
    )
    if table["cascade"].null_count():
        raise ValueError("a played event has no classifier probability")
    out = []
    for name, keep in (
        ("fixed rule", pl.lit(True)),
        ("fixed rule, cascade likely", pl.col("cascade") >= 0.5),
    ):
        traded = keep & pl.col("net_bps").is_not_null()
        out.append(
            table.select(
                pl.lit(name).alias("baseline"),
                "event_id",
                "symbol",
                "ts_ms",
                "fold",
                pl.when(traded).then(pl.col("net_bps")).otherwise(0.0).alias("net_bps"),
                traded.alias("traded"),
            )  # fmt: skip
        )
    return pl.concat(out)


def random_entry(
    policy: pl.DataFrame, cache: EpisodeCache, draws: int, trades: int, seed: int,
    costs: CostParams,
) -> np.ndarray:  # fmt: skip
    """Mean net bps per episode of random trades shaped like a policy's, one per draw.

    Args:
        policy: The policy's hardened episodes, all seeds; gives the positions per
            episode, their size, direction and holding times.
        cache: The played events.
        draws: Number of repetitions.
        trades: Random trades per repetition.
        seed: Seed of the draws.
        costs: Cost parameters of the hardened engine.
    """
    active = policy.filter(pl.col("positions") > 0)
    if active.is_empty():
        return np.zeros(draws)
    rng, engine = np.random.default_rng(seed), BacktestEngine(costs)
    positions = active["positions"].to_numpy()
    steps = (active["steps_with"] + active["steps_against"]).to_numpy()
    holding = np.clip(np.round(steps / positions), 1, EPISODE_STEPS - 1).astype(int)
    size = float(np.clip((active["turnover"].sum() / positions.sum()) / 2, 0.0, 1.0))
    with_break = active["steps_with"].sum() / steps.sum()

    n = draws * trades
    which = rng.integers(len(cache), size=n)
    held = rng.choice(holding, size=n, p=positions / positions.sum())
    start = np.floor(rng.random(n) * (EPISODE_STEPS - held)).astype(int)
    follow = rng.random(n) < with_break
    result = np.empty(n)
    order = np.argsort(which, kind="stable")
    episode, loaded = None, -1
    for i in order:
        if which[i] != loaded:
            episode, loaded = cache.episode(int(which[i])), int(which[i])
        assert episode is not None
        enter = episode.break_ms + int(start[i]) * STEP_SECONDS * 1_000
        leave = enter + int(held[i]) * STEP_SECONDS * 1_000
        sell = bool(follow[i]) == episode.down
        quantity = size * costs.reference_capital_usd / episode.tape.price_at(enter)
        state = MarketState(episode.sigma_bps / 1e4 * 24**0.5, episode.adv_quantity)
        sides = ("sell", "buy") if sell else ("buy", "sell")
        entry = engine.submit(
            SimOrder(episode.symbol, enter, sides[0], quantity), episode.tape, state
        )
        if entry is None:
            result[i] = 0.0
            continue
        close = SimOrder(
            episode.symbol, max(leave, entry.ts_ms), sides[1], entry.quantity, None, True
        )
        out = engine.submit(close, episode.tape, state)
        assert out is not None
        result[i] = engine.settle([entry, out], episode.tape, episode.funding).net_return_bps
    per_trade = result.reshape(draws, trades).mean(axis=1)
    return per_trade * positions.sum() / policy.height


def buy_and_hold(
    klines: pl.DataFrame,
    funding: pl.DataFrame,
    config: ProjectConfig,
    fee_bps: float,
    folds: list[int],
) -> dict[str, float]:
    """One unit of capital held long over the test windows of ``folds``, with fees and funding.

    The position is the reference capital at the first price and is not resized.
    """
    start = day_start_ms(config.folds.fold(min(folds)).test_start)
    end = day_start_ms(config.folds.fold(max(folds)).test_end) + DAY_MS
    used = klines.filter(pl.col("open_time_ms").is_between(start, end, closed="left"))
    used = used.sort("open_time_ms")
    first = float(used["open"][0])
    days = used.group_by(pl.col("open_time_ms") // DAY_MS, maintain_order=True)
    value = days.agg(pl.col("close").last())["close"].to_numpy() / first * 1e4
    daily = np.diff(np.concatenate(([1e4], value)))
    paid = funding.filter(pl.col("ts_ms").is_between(start, end, closed="right")).sort("ts_ms")
    marks = used.select(pl.col("open_time_ms").alias("ts_ms"), "open")
    marked = paid.join_asof(marks, on="ts_ms")
    cost = (marked["rate"] * marked["open"] / first * 1e4).to_numpy()
    index = np.clip((marked["ts_ms"].to_numpy() - 1 - start) // DAY_MS, 0, len(daily) - 1)
    np.subtract.at(daily, index, cost)
    daily[0] -= fee_bps
    daily[-1] -= fee_bps * value[-1] / 1e4
    return {
        "net_per_day_bps": daily.mean(),
        "total_bps": daily.sum(),
        "sharpe": sharpe_ratio(daily),
        "sortino": sortino_ratio(daily),
        "max_drawdown_bps": max_drawdown(daily),
    }
