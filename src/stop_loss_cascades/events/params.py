"""Parameters of the event study, gathered from the configs (PRD Stage 2)."""

from __future__ import annotations

from dataclasses import dataclass

from stop_loss_cascades.config import ProjectConfig


@dataclass(frozen=True)
class EventParams:
    """Every number the event study needs, in the units the code works in."""

    break_buffer: float = 0.0005
    """A trade must print this fraction beyond the level (0.05%)."""
    lookback_s: int = 3600
    """Price must have traded on the other side of the level within this window."""
    cooldown_s: int = 1800
    merge_tolerance: float = 0.001
    primary_horizon_min: int = 60
    sensitivity_horizons_min: tuple[int, ...] = (5, 15, 240)
    sigma_window_min: int = 60
    cascade_min_sigma: float = 1.0
    reversal_max_sigma: float = 0.5
    reversal_within_min: int = 15
    max_controls: int = 5
    control_min_level_distance: float = 0.005
    control_move_tolerance: float = 0.20
    """A control's look-back move must be within this share of the event's move ..."""
    control_move_tolerance_bps: float = 5.0
    """... or within this many basis points, whichever is wider."""
    control_event_exclusion_s: int = 3600
    """A control may not sit within this long of an event on the same asset."""
    swing_watch_days: int = 7
    """How long a swing level stays watched after it becomes available."""
    proxy_z_lookback_s: int = 86_400
    proxy_peak_window_s: int = 60
    oi_interval_s: int = 300
    # fixed-rule trade (first version of the hardened cost model)
    taker_fee_bps: float = 5.0
    latency_ms: int = 250
    participation_cap: float = 0.10
    impact_y: float = 1.0
    capital_usd: float = 100_000.0
    fill_window_s: int = 300
    """An order that has not filled within this long is cut off."""
    retracement_grid: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    """Candidate retracement exits; "hold to the horizon" is always tried as well."""

    @property
    def horizons_min(self) -> tuple[int, ...]:
        """All horizons, shortest first."""
        return tuple(sorted({self.primary_horizon_min, *self.sensitivity_horizons_min}))

    @classmethod
    def from_config(cls, config: ProjectConfig) -> EventParams:
        events, costs, levels = config.events, config.costs, config.levels.levels
        controls = events.matched_controls
        proxy = events.liquidation_proxy
        if costs.taker_fee_bps is None:
            raise ValueError("configs/costs.yaml has no taker fee")
        return cls(
            break_buffer=events.break_event.threshold_bps / 10_000,
            lookback_s=events.break_event.prior_side_lookback_min * 60,
            cooldown_s=events.dedup.cooldown_min * 60,
            merge_tolerance=events.dedup.merge_distance_bps / 10_000,
            primary_horizon_min=events.horizons.primary_min,
            sensitivity_horizons_min=events.horizons.sensitivity_min,
            sigma_window_min=events.sigma.window_min,
            cascade_min_sigma=events.labels.cascade.min_continuation_sigma,
            reversal_max_sigma=events.labels.reversal.max_continuation_sigma,
            reversal_within_min=events.labels.reversal.back_through_level_within_min,
            max_controls=controls.max_per_event,
            control_min_level_distance=controls.min_level_distance_bps / 10_000,
            control_move_tolerance=controls.move_tolerance,
            control_move_tolerance_bps=controls.move_tolerance_bps,
            control_event_exclusion_s=controls.event_exclusion_min * 60,
            swing_watch_days=levels.swing_4h.watch_days or 7,
            proxy_z_lookback_s=proxy.zscore_lookback_hours * 3600,
            proxy_peak_window_s=proxy.peak_window_seconds,
            oi_interval_s=proxy.open_interest_interval_min * 60,
            taker_fee_bps=costs.taker_fee_bps,
            latency_ms=costs.latency_ms,
            participation_cap=costs.fill.participation_cap,
            impact_y=costs.impact.y,
            capital_usd=costs.account.reference_capital_usd,
            fill_window_s=costs.fill.window_seconds,
            retracement_grid=config.events.fixed_rule.retracement_grid,
        )
