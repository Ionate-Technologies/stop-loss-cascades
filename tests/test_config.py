"""The loaded config carries the decisions fixed in the research plan."""

import shutil
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from stop_loss_cascades.backtest.flags import Flaw
from stop_loss_cascades.config import (
    DEFAULT_CONFIG_DIR,
    ProjectConfig,
    load_config,
    load_variant,
)


@pytest.fixture(scope="module")
def cfg() -> ProjectConfig:
    return load_config()


def test_assets(cfg: ProjectConfig) -> None:
    assert cfg.assets.round_number_steps == {
        "BTCUSDT": 1000,
        "ETHUSDT": 100,
        "SOLUSDT": 10,
        "AVAXUSDT": 1,
    }
    w = cfg.assets.window
    assert w.kline_seed_start == date(2021, 1, 1)
    assert w.data_start == date(2022, 1, 1)
    assert w.data_end == date(2026, 11, 30)
    assert w.development_end == date(2026, 5, 31)
    assert (w.holdout_start, w.holdout_end) == (date(2026, 6, 1), date(2026, 11, 30))
    liq = cfg.assets.datasets.liquidation_snapshot
    assert (liq.start, liq.archive_end) == (date(2023, 6, 25), date(2024, 10, 14))
    assert liq.path == "futures/cm"
    assert liq.validation_only
    assert cfg.assets.datasets.klines.interval == "1m"
    assert len(cfg.assets.survivorship_universe) == 20
    assert cfg.assets.quality.gap_rule == {
        "um": True,
        "cm": False,
        "supplementary": False,
    }
    assert cfg.assets.gap_rule_for("um", "BTCUSDT")
    assert not cfg.assets.gap_rule_for("um", "LUNAUSDT")
    steps = cfg.assets.all_round_number_steps
    assert set(steps) == {x.symbol for x in cfg.assets.survivorship_universe}
    assert (steps["BTCUSDT"], steps["AVAXUSDT"], steps["BTCBUSD"]) == (1000, 1, 1000)
    assert steps["LUNAUSDT"] == 1
    kept = cfg.assets.quality.keep_days[0]
    assert (kept.symbol, kept.date, kept.check) == (
        "AVAXUSDT",
        date(2025, 10, 10),
        "price_outliers",
    )
    assert cfg.assets.storage.s3.region == "us-east-2"
    assert cfg.assets.storage.s3.bucket_env == "SLC_S3_BUCKET"
    assert cfg.assets.storage.hf_dataset_repo == "Ionate-Technologies/stop-loss-cascades"


def test_levels(cfg: ProjectConfig) -> None:
    levels = cfg.levels.levels
    assert set(type(levels).model_fields) == {
        "prev_day",
        "prev_week",
        "week_52",
        "swing_4h",
        "round_number",
    }
    assert [s.value for s in cfg.levels.sides] == ["high", "low"]
    assert levels.week_52.lookback_days == 365
    assert levels.swing_4h.bar == "4h"
    assert levels.swing_4h.bars_each_side == 5
    assert levels.round_number.available_from == "always"
    assert levels.round_number.max_multiple == 1000


def test_events(cfg: ProjectConfig) -> None:
    e = cfg.events
    assert e.break_event.threshold_bps == 5
    assert e.break_event.prior_side_lookback_min == 60
    assert e.dedup.cooldown_min == 30
    assert e.dedup.merge_distance_bps == 10
    assert e.horizons.primary_min == 60
    assert e.horizons.sensitivity_min == (5, 15, 240)
    assert e.sigma.window_min == 60
    assert e.labels.cascade.min_continuation_sigma == 1.0
    assert e.labels.reversal.max_continuation_sigma == 0.5
    assert e.labels.reversal.back_through_level_within_min == 15
    assert e.matched_controls.max_per_event == 5
    assert e.matched_controls.min_level_distance_bps == 50
    proxy = e.liquidation_proxy
    assert proxy.bucket_seconds == 1
    assert proxy.peak_window_seconds == 60
    assert proxy.validation.min_rho == 0.5
    assert (proxy.validation.start, proxy.validation.end) == (date(2023, 6, 25), date(2024, 10, 14))
    assert proxy.validation.market == "coin_margined"
    assert proxy.validation.contracts == {
        "BTCUSDT": "BTCUSD_PERP",
        "ETHUSDT": "ETHUSD_PERP",
        "SOLUSDT": "SOLUSD_PERP",
        "AVAXUSDT": "AVAXUSD_PERP",
    }
    assert proxy.validation.fallback == "open_interest_drop"


def test_costs(cfg: ProjectConfig) -> None:
    c = cfg.costs
    assert c.taker_fee_bps == 5.0
    assert c.taker_fee_source is not None and c.taker_fee_source.startswith("https://")
    assert c.latency_ms == 250
    assert c.fill.participation_cap == 0.10
    assert c.impact.y == 1.0
    assert c.account.reference_capital_usd == 100_000
    assert c.sensitivity.fee_multipliers == (0.5, 2.0)
    assert c.sensitivity.latency_ms == (100, 500)
    assert c.sensitivity.impact_y == (0.5, 2.0)


def test_folds(cfg: ProjectConfig) -> None:
    f = cfg.folds
    assert f.scheme == "expanding"
    assert f.embargo_days == 1
    assert [x.id for x in f.folds] == [1, 2, 3, 4]
    f1, f4 = f.fold(1), f.fold(4)
    assert (f1.train_start, f1.train_end) == (date(2022, 1, 1), date(2023, 12, 31))
    assert (f1.tune_start, f1.tune_end) == (date(2023, 7, 1), date(2023, 12, 31))
    assert (f1.test_start, f1.test_end) == (date(2024, 1, 1), date(2024, 6, 30))
    assert f.fold(2).test_end == date(2024, 12, 31)
    assert f.fold(3).test_start == date(2025, 1, 1)
    assert f4.train_end == date(2025, 6, 30)
    assert (f4.test_start, f4.test_end) == (date(2025, 7, 1), date(2026, 5, 31))
    assert f.holdout.train_end == date(2026, 5, 31)
    assert (f.holdout.test_start, f.holdout.test_end) == (date(2026, 6, 1), date(2026, 11, 30))
    assert f.holdout.run_once
    assert f.statistics.bootstrap.resamples == 10_000
    assert f.statistics.benjamini_hochberg_fdr == 0.10
    assert f.statistics.registry_path == Path("runs/registry.parquet")


def test_ppo(cfg: ProjectConfig) -> None:
    p = cfg.ppo
    assert (p.algorithm, p.policy, p.net_arch) == ("PPO", "MlpPolicy", (256, 256))
    assert p.learning_rate == 3e-4
    assert (p.n_steps, p.batch_size, p.total_timesteps) == (2048, 256, 5_000_000)
    assert (p.gamma, p.gae_lambda, p.ent_coef) == (0.99, 0.95, 0.01)
    assert p.tuning.budget_configurations == 20
    assert (p.n_envs, p.reward_scale) == (8, 1.0)
    assert p.device == "cpu"
    env = p.env
    assert (env.episode_minutes, env.step_seconds, env.episode_steps) == (60, 15, 240)
    assert env.observation_dim == 25
    assert env.target_positions == (0.0, -0.5, -1.0, 0.5, 1.0)
    assert env.stop_target_sigma == 0.25
    assert env.reward.drawdown_penalty == 0.5


def test_variants(cfg: ProjectConfig) -> None:
    v = cfg.variants
    assert sorted(v) == ["A", "B", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    assert set(v["A"].train_flaws) == set(Flaw)
    assert [m.value for m in v["A"].eval_modes] == ["naive", "hardened"]
    assert (v["A"].seeds, v["A"].folds) == (5, (1, 2, 3, 4))
    assert v["B"].train_flaws == ()
    assert [m.value for m in v["B"].eval_modes] == ["hardened"]
    for i, flaw in enumerate(Flaw, start=1):
        c = v[f"C{i}"]
        assert c.train_flaws == (flaw,)
        assert [m.value for m in c.eval_modes] == ["hardened"]
        assert (c.seeds, c.folds) == (3, (4,))
    assert v["C1"].train_flaws == (Flaw.LOOKAHEAD_LEVELS,)
    assert v["C7"].train_flaws == (Flaw.OPTIMISTIC_INTRABAR,)
    assert [v[k].runs for k in ("A", "B", "C1")] == [20, 20, 3]
    assert cfg.total_runs == 61


def test_unknown_key_rejected(tmp_path: Path) -> None:
    copy = tmp_path / "configs"
    shutil.copytree(DEFAULT_CONFIG_DIR, copy)
    assert load_config(copy).total_runs == 61
    ppo = copy / "ppo.yaml"
    ppo.write_text(ppo.read_text(encoding="utf-8") + "surprise: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(copy)


def test_variant_flaw_mismatch_rejected(tmp_path: Path) -> None:
    copy = tmp_path / "configs"
    shutil.copytree(DEFAULT_CONFIG_DIR, copy)
    path = copy / "variants" / "C2.yaml"
    path.write_text(
        path.read_text(encoding="utf-8").replace("fill_at_touch", "no_costs"), encoding="utf-8"
    )
    with pytest.raises(ValidationError):
        load_variant("C2", copy)


def test_survivorship_universe_knows_when_coins_died() -> None:
    from datetime import date

    from stop_loss_cascades.backtest.universe import Universe

    universe = Universe.from_config(load_config().assets)
    assert len(universe.as_of(date(2022, 1, 1))) == 20
    assert "LUNAUSDT" in universe.as_of(date(2022, 5, 12))
    assert "LUNAUSDT" not in universe.as_of(date(2022, 5, 13))
    assert len(universe.survivors()) == 15
