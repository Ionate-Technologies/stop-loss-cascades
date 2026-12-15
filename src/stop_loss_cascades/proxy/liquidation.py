"""Liquidation proxy (PRD Stage 2).

The free archive has no liquidation history for USD-M futures, so forced flow is
estimated for the whole window: aggressive volume in the break direction in 1-second buckets as a
z-score against the previous 24 hours; the open-interest change over the 5-minute
metrics interval containing the break; proxy = peak 1-second z-score in the 60 seconds
after the break, counted only when open interest fell. Validated against snapshots
of the matching coin-margined perpetuals (25 Jun 2023 - 14 Oct 2024) by Spearman
rho: rho >= 0.5 uses the proxy, otherwise H2 uses the open-interest drop alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import polars as pl

RHO_THRESHOLD = 0.5
Z_SCORE_WINDOW_HOURS = 24
PROXY_WINDOW_SECONDS = 60


class H2Input(StrEnum):
    """Which forced-flow measure H2 uses, decided by the validation rule."""

    PROXY = "proxy"
    OI_DROP = "oi_drop"


@dataclass(frozen=True, slots=True)
class ProxyValidation:
    """Outcome of validating the proxy against liquidation snapshots."""

    spearman_rho: float
    n_windows: int
    h2_input: H2Input


def aggressive_volume_zscore(one_second: pl.LazyFrame, direction: str) -> pl.LazyFrame:
    """1-second aggressive volume in the break direction as a z-score vs the previous 24 hours.

    Args:
        one_second: 1-second aggregate table.
        direction: ``"down"`` uses aggressive sell volume; ``"up"`` aggressive buy volume.

    Returns:
        Lazy frame with ``ts_ms`` and ``volume_z``; the baseline excludes the current second.
    """
    raise NotImplementedError("TODO(Stage 2): 1 s aggressive-volume z-score vs previous 24 h")


def open_interest_change(events: pl.DataFrame, metrics: pl.LazyFrame) -> pl.DataFrame:
    """Change in open interest across the 5-minute metrics interval containing each break."""
    raise NotImplementedError("TODO(Stage 2): OI change over the 5-minute interval of the break")


def liquidation_proxy(
    events: pl.DataFrame, zscores: pl.LazyFrame, oi_change: pl.DataFrame
) -> pl.DataFrame:
    """Proxy per event.

    Peak 1-second z-score in the 60 seconds after the break, counted only when open
    interest fell over the interval (otherwise the proxy is 0).
    """
    raise NotImplementedError("TODO(Stage 2): peak z-score in 60 s after break if OI fell")


def validate_proxy(proxy_windows: pl.DataFrame, snapshots: pl.LazyFrame) -> ProxyValidation:
    """Spearman-validate the proxy against liquidation-snapshot totals over 5-minute windows.

    Covers 25 Jun 2023 - 14 Oct 2024 on the coin-margined validation contracts. The
    snapshot feed is sampled, so ranks are compared.
    If rho >= 0.5 the result selects ``H2Input.PROXY``; otherwise ``H2Input.OI_DROP``
    and the write-up states the limitation.
    """
    raise NotImplementedError("TODO(Stage 2): Spearman rho vs snapshots and the rho >= 0.5 rule")
