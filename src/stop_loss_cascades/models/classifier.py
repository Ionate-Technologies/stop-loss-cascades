"""Cascade-vs-reversal classifiers (PRD Stage 4, RQ2).

Per walk-forward fold: logistic regression and LightGBM on cascade vs reversal
labels (ambiguous excluded), plus a LightGBM using volatility and time of day only
as the comparison model. Reports ROC AUC, Brier score and reliability curve, SHAP
importance for LightGBM, and a classifier thresholded at 0.5 as a trading baseline.
RQ2 passes at walk-forward AUC >= 0.55 beating the volatility-and-time model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    import numpy as np

AUC_PASS_THRESHOLD = 0.55
VOL_TIME_FEATURES: tuple[str, ...] = ("sigma", "tod_sin", "tod_cos")
"""Features available to the comparison model."""


@dataclass(frozen=True, slots=True)
class FoldScores:
    """Classifier metrics on one test fold."""

    fold: int
    model: str
    auc: float
    brier: float


def fit_predict_fold(train: pl.DataFrame, test: pl.DataFrame, model: str, seed: int) -> np.ndarray:
    """Train on a fold's training events and predict cascade probability on its test events.

    Args:
        train: Feature table with ``label`` (cascade/reversal only).
        test: Feature table for the test window.
        model: ``"logistic"``, ``"lightgbm"`` or ``"vol_time"`` (volatility and
            time of day only, LightGBM).
        seed: Random seed.

    Returns:
        Predicted probabilities aligned to ``test`` rows.
    """
    raise NotImplementedError("TODO(Stage 4): logistic / LightGBM / vol-time model per fold")


def score_fold(y_true: np.ndarray, y_prob: np.ndarray, fold: int, model: str) -> FoldScores:
    """ROC AUC and Brier score for one fold."""
    raise NotImplementedError("TODO(Stage 4): AUC and Brier for a fold")


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pl.DataFrame:
    """Reliability (calibration) curve: mean predicted vs observed frequency per bin."""
    raise NotImplementedError("TODO(Stage 4): reliability curve")


def shap_importance(train: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Mean absolute SHAP value per feature for the LightGBM model."""
    raise NotImplementedError("TODO(Stage 4): SHAP feature importance for LightGBM")


def thresholded_signals(y_prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Trading baseline: take the cascade trade when probability >= threshold (0.5).

    Returns:
        Boolean array of events to trade on the hardened backtester.
    """
    raise NotImplementedError("TODO(Stage 4): thresholded-classifier trading baseline signals")
