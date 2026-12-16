"""Cross-stage configuration (PRD Stage 0).

Every tunable value lives in a YAML file under ``configs/``. This module loads those
files into frozen, strictly validated pydantic models so that a typo in a key fails
loudly instead of being ignored. Set ``SLC_CONFIG_DIR`` to read from another directory.
"""

from __future__ import annotations

import os
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from stop_loss_cascades.backtest.flags import Flaw

DEFAULT_CONFIG_DIR = Path(
    os.environ.get("SLC_CONFIG_DIR") or Path(__file__).resolve().parents[2] / "configs"
)
"""Repo-root ``configs/`` directory, overridable with the ``SLC_CONFIG_DIR`` env var."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _ordered(*dates: date, what: str) -> None:
    if any(a > b for a, b in zip(dates, dates[1:], strict=False)):
        raise ValueError(f"{what}: dates out of order: {dates}")


# --------------------------------------------------------------------------- assets


class SymbolConfig(_Model):
    symbol: str
    round_number_step: float


class WindowConfig(_Model):
    kline_seed_start: date
    data_start: date
    data_end: date
    development_end: date
    holdout_start: date
    holdout_end: date

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        _ordered(
            self.kline_seed_start,
            self.data_start,
            self.development_end,
            self.holdout_start,
            self.holdout_end,
            what="window",
        )
        _ordered(self.data_start, self.data_end, what="window")
        return self


class DatasetConfig(_Model):
    source: str
    path: str | None = None
    endpoint: str | None = None
    interval: str | None = None
    start: date | None = None
    archive_end: date | None = None
    validation_only: bool = False


class DatasetsConfig(_Model):
    agg_trades: DatasetConfig
    klines: DatasetConfig
    metrics: DatasetConfig
    liquidation_snapshot: DatasetConfig
    funding: DatasetConfig


class S3Config(_Model):
    region: str
    bucket_env: str
    prefix: str


class StorageConfig(_Model):
    s3: S3Config
    hf_dataset_repo: str


class KeepDayConfig(_Model):
    symbol: str
    date: date
    check: Literal["gaps_over_60s", "duplicate_trade_ids", "price_outliers"]
    reason: str


class QualityConfig(_Model):
    gap_rule: dict[Literal["um", "cm", "supplementary"], bool]
    keep_days: tuple[KeepDayConfig, ...] = ()


class ListingConfig(_Model):
    symbol: str
    listed_on: date
    delisted_on: date | None = None
    round_number_step: float | None = None
    """Set for coins outside the main set, whose steps are under ``symbols``."""


class AssetsConfig(_Model):
    symbols: tuple[SymbolConfig, ...]
    window: WindowConfig
    datasets: DatasetsConfig
    survivorship_universe: tuple[ListingConfig, ...]
    quality: QualityConfig
    storage: StorageConfig

    @property
    def round_number_steps(self) -> dict[str, float]:
        """Steps of the main assets."""
        return {s.symbol: s.round_number_step for s in self.symbols}

    @property
    def all_round_number_steps(self) -> dict[str, float]:
        """Steps of the main assets and of the survivorship universe."""
        extra = {
            x.symbol: x.round_number_step
            for x in self.survivorship_universe
            if x.round_number_step is not None
        }
        return {**extra, **self.round_number_steps}

    def gap_rule_for(self, market: str, symbol: str) -> bool:
        """Whether a silence over 60 seconds excludes a day of this symbol."""
        main = symbol in self.round_number_steps
        group = "supplementary" if market == "um" and not main else market
        return self.quality.gap_rule.get(group, True)


# --------------------------------------------------------------------------- levels


class Side(StrEnum):
    HIGH = "high"
    LOW = "low"


class AvailableFrom(StrEnum):
    DAY_OPEN_UTC = "day_open_utc"
    WEEK_OPEN_UTC = "week_open_utc"
    AFTER_CONFIRMATION = "after_confirmation"
    ALWAYS = "always"


class LevelSpec(_Model):
    description: str
    available_from: AvailableFrom
    lookback_days: int | None = None
    lookback_weeks: int | None = None
    bar: str | None = None
    bars_each_side: int | None = None
    confirmation_bars: int | None = None
    watch_days: int | None = None
    max_multiple: int | None = None


class LevelTypes(_Model):
    prev_day: LevelSpec
    prev_week: LevelSpec
    week_52: LevelSpec
    swing_4h: LevelSpec
    round_number: LevelSpec


class LevelsConfig(_Model):
    sides: tuple[Side, ...]
    levels: LevelTypes


# --------------------------------------------------------------------------- events


class BreakConfig(_Model):
    threshold_bps: float
    prior_side_lookback_min: int


class DedupConfig(_Model):
    one_event_per_level_per_day: bool
    cooldown_min: int
    merge_distance_bps: float


class HorizonsConfig(_Model):
    primary_min: int
    sensitivity_min: tuple[int, ...]


class SigmaConfig(_Model):
    window_min: int


class CascadeLabel(_Model):
    min_continuation_sigma: float
    still_beyond_level_at_horizon: bool


class ReversalLabel(_Model):
    back_through_level_within_min: int
    max_continuation_sigma: float


class LabelsConfig(_Model):
    cascade: CascadeLabel
    reversal: ReversalLabel
    ambiguous: Literal["rest"]


class MatchedControlsConfig(_Model):
    max_per_event: int
    same_asset: bool
    same_hour_of_day: bool
    same_sigma_tercile: bool
    move_lookback_min: int
    move_tolerance: float
    move_tolerance_bps: float
    event_exclusion_min: int
    min_level_distance_bps: float


class ProxyValidationConfig(_Model):
    method: Literal["spearman"]
    min_rho: float
    window_min: int
    market: Literal["coin_margined"]
    contracts: dict[str, str]
    start: date
    end: date
    fallback: Literal["open_interest_drop"]

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        _ordered(self.start, self.end, what="proxy validation")
        return self


class LiquidationProxyConfig(_Model):
    bucket_seconds: int
    zscore_lookback_hours: int
    peak_window_seconds: int
    require_open_interest_drop: bool
    open_interest_interval_min: int
    validation: ProxyValidationConfig


class FixedRuleConfig(_Model):
    retracement_grid: tuple[float, ...]
    choose_on_fold: int
    chosen_retracement: float
    """The exit Stage 2 chose on that fold; later stages use it and do not re-tune it."""


class EventsConfig(_Model):
    break_event: BreakConfig
    dedup: DedupConfig
    horizons: HorizonsConfig
    sigma: SigmaConfig
    labels: LabelsConfig
    matched_controls: MatchedControlsConfig
    fixed_rule: FixedRuleConfig
    liquidation_proxy: LiquidationProxyConfig


# --------------------------------------------------------------------------- costs


class FillConfig(_Model):
    model: Literal["tape_walk"]
    participation_cap: float
    window_seconds: int


class ImpactConfig(_Model):
    model: Literal["square_root"]
    y: float


class AccountConfig(_Model):
    reference_capital_usd: float
    max_position_notional_multiple: float
    max_positions_per_asset: int


class CostSensitivityConfig(_Model):
    fee_multipliers: tuple[float, ...]
    latency_ms: tuple[int, ...]
    impact_y: tuple[float, ...]


class CostsConfig(_Model):
    taker_fee_bps: float | None = None
    taker_fee_source: str | None = None
    order_type: Literal["taker"]
    latency_ms: int
    fill: FillConfig
    impact: ImpactConfig
    funding: Literal["actual"]
    account: AccountConfig
    sensitivity: CostSensitivityConfig


# --------------------------------------------------------------------------- folds


class FoldConfig(_Model):
    id: int
    train_start: date
    train_end: date
    tune_start: date | None = None
    tune_end: date | None = None
    test_start: date
    test_end: date

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        _ordered(self.train_start, self.train_end, self.test_start, self.test_end, what="fold")
        if (self.tune_start is None) != (self.tune_end is None):
            raise ValueError("tune_start and tune_end must be given together")
        if self.tune_start and self.tune_end:
            _ordered(self.train_start, self.tune_start, self.tune_end, self.train_end, what="tune")
        return self


HOLDOUT_FOLD = 5
"""Fold number of the final models: trained on the whole development period."""


class HoldoutConfig(_Model):
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    run_once: bool

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        _ordered(self.train_start, self.train_end, self.test_start, self.test_end, what="holdout")
        return self


class BootstrapConfig(_Model):
    method: Literal["day_block"]
    resamples: int
    confidence_level: float


class StatisticsConfig(_Model):
    bootstrap: BootstrapConfig
    benjamini_hochberg_fdr: float
    deflated_sharpe: bool
    registry_path: Path


class FoldsConfig(_Model):
    scheme: Literal["expanding"]
    embargo_days: int
    folds: tuple[FoldConfig, ...]
    holdout: HoldoutConfig
    statistics: StatisticsConfig

    @model_validator(mode="after")
    def _check_expanding(self) -> Self:
        for prev, cur in zip(self.folds, self.folds[1:], strict=False):
            if cur.train_start != prev.train_start or cur.train_end < prev.train_end:
                raise ValueError(f"fold {cur.id}: training window does not expand")
            if cur.test_start <= prev.test_end:
                raise ValueError(f"fold {cur.id}: test window overlaps fold {prev.id}")
        return self

    def fold(self, fold_id: int) -> FoldConfig:
        """A walk-forward fold, or with `HOLDOUT_FOLD` the final training and holdout windows."""
        if fold_id == HOLDOUT_FOLD:
            windows = self.holdout.model_dump(exclude={"run_once"})
            return FoldConfig(id=HOLDOUT_FOLD, **windows)
        return next(f for f in self.folds if f.id == fold_id)


# --------------------------------------------------------------------------- ppo


class TuningGrid(_Model):
    learning_rate: tuple[float, ...]
    n_steps: tuple[int, ...]
    batch_size: tuple[int, ...]
    ent_coef: tuple[float, ...]
    gamma: tuple[float, ...]
    reward_scale: tuple[float, ...]


class TuningConfig(_Model):
    budget_configurations: int
    fold: int
    data: Literal["validation_only"]
    seed: int
    tie_bps: float
    grid: TuningGrid


class RewardConfig(_Model):
    drawdown_penalty: float


class EnvConfig(_Model):
    episode_minutes: int
    step_seconds: int
    episode_steps: int
    observation_dim: int
    target_positions: tuple[float, ...]
    stop_target_sigma: float
    reward: RewardConfig

    @model_validator(mode="after")
    def _check_steps(self) -> Self:
        if self.episode_steps * self.step_seconds != self.episode_minutes * 60:
            raise ValueError("episode_steps must equal episode_minutes * 60 / step_seconds")
        return self


class PPOConfig(_Model):
    algorithm: Literal["PPO"]
    policy: str
    net_arch: tuple[int, ...]
    learning_rate: float
    n_steps: int
    n_envs: int
    batch_size: int
    gamma: float
    gae_lambda: float
    ent_coef: float
    reward_scale: float
    total_timesteps: int
    device: str
    tuning: TuningConfig
    env: EnvConfig


# --------------------------------------------------------------------------- variants


class EvalMode(StrEnum):
    NAIVE = "naive"
    HARDENED = "hardened"


class VariantConfig(_Model):
    name: str
    description: str
    train_flaws: tuple[Flaw, ...]
    eval_modes: tuple[EvalMode, ...]
    seeds: int
    folds: tuple[int, ...]

    @property
    def key(self) -> str:
        """Short variant key: ``A``, ``B`` or ``C1`` to ``C7``."""
        return self.name.split("_")[0]

    @property
    def runs(self) -> int:
        return self.seeds * len(self.folds)

    @model_validator(mode="after")
    def _check_flaws(self) -> Self:
        flaws = set(self.train_flaws)
        if len(flaws) != len(self.train_flaws):
            raise ValueError(f"{self.name}: duplicate flaws")
        if self.key == "A":
            expected = set(Flaw)
        elif self.key == "B":
            expected = set()
        elif self.key.startswith("C") and self.key[1:].isdigit():
            expected = {list(Flaw)[int(self.key[1:]) - 1]}
        else:
            return self
        if flaws != expected:
            raise ValueError(f"{self.name}: train_flaws must be {sorted(expected)}")
        return self


# --------------------------------------------------------------------------- project


class ProjectConfig(_Model):
    assets: AssetsConfig
    levels: LevelsConfig
    events: EventsConfig
    costs: CostsConfig
    folds: FoldsConfig
    ppo: PPOConfig
    variants: dict[str, VariantConfig]

    @property
    def total_runs(self) -> int:
        return sum(v.runs for v in self.variants.values())


# --------------------------------------------------------------------------- loaders


def _dir(config_dir: Path | None) -> Path:
    return Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR


def load_yaml(path: Path) -> dict[str, Any]:
    """Read one YAML file into a plain dict."""
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def load_assets(config_dir: Path | None = None) -> AssetsConfig:
    return AssetsConfig(**load_yaml(_dir(config_dir) / "assets.yaml"))


def load_levels(config_dir: Path | None = None) -> LevelsConfig:
    return LevelsConfig(**load_yaml(_dir(config_dir) / "levels.yaml"))


def load_events(config_dir: Path | None = None) -> EventsConfig:
    return EventsConfig(**load_yaml(_dir(config_dir) / "events.yaml"))


def load_costs(config_dir: Path | None = None) -> CostsConfig:
    return CostsConfig(**load_yaml(_dir(config_dir) / "costs.yaml"))


def load_folds(config_dir: Path | None = None) -> FoldsConfig:
    return FoldsConfig(**load_yaml(_dir(config_dir) / "folds.yaml"))


def load_ppo(config_dir: Path | None = None) -> PPOConfig:
    return PPOConfig(**load_yaml(_dir(config_dir) / "ppo.yaml"))


def load_variant(name: str, config_dir: Path | None = None) -> VariantConfig:
    return VariantConfig(**load_yaml(_dir(config_dir) / "variants" / f"{name}.yaml"))


def load_variants(config_dir: Path | None = None) -> dict[str, VariantConfig]:
    """Load every ``variants/*.yaml``, keyed by file stem (``A``, ``B``, ``C1`` ...)."""
    paths = sorted((_dir(config_dir) / "variants").glob("*.yaml"))
    return {p.stem: load_variant(p.stem, config_dir) for p in paths}


def load_config(config_dir: Path | None = None) -> ProjectConfig:
    """Load and validate every config file into one :class:`ProjectConfig`."""
    return ProjectConfig(
        assets=load_assets(config_dir),
        levels=load_levels(config_dir),
        events=load_events(config_dir),
        costs=load_costs(config_dir),
        folds=load_folds(config_dir),
        ppo=load_ppo(config_dir),
        variants=load_variants(config_dir),
    )
