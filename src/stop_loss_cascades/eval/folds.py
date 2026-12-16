"""Walk-forward folds (PRD evaluation protocol).

Windows come from configs/folds.yaml. The 1-day embargo is taken off the end of each
training window, so test windows stay exactly as written. Fold 1 also has a tuning
window (Jul-Dec 2023): while tuning, the model trains on what comes before it.
"""

from __future__ import annotations

from datetime import date, timedelta
from enum import StrEnum

import numpy as np

from stop_loss_cascades.config import FoldConfig
from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms


class Split(StrEnum):
    TRAIN = "train"
    TEST = "test"
    TUNE_TRAIN = "tune_train"
    """Training data while tuning: everything before the tuning window."""
    TUNE = "tune"


def split_window(fold: FoldConfig, split: Split, embargo_days: int) -> tuple[date, date]:
    """First and last UTC day of a split, both inclusive."""
    embargo = timedelta(days=embargo_days)
    if split == Split.TRAIN:
        return fold.train_start, fold.train_end - embargo
    if split == Split.TEST:
        return fold.test_start, fold.test_end
    if fold.tune_start is None or fold.tune_end is None:
        raise ValueError(f"fold {fold.id} has no tuning window")
    if split == Split.TUNE:
        return fold.tune_start, fold.tune_end
    return fold.train_start, fold.tune_start - timedelta(days=1) - embargo


def in_split(ts_ms: np.ndarray, fold: FoldConfig, split: Split, embargo_days: int) -> np.ndarray:
    """True for each event time that falls in the split."""
    first, last = split_window(fold, split, embargo_days)
    ts_ms = np.asarray(ts_ms)
    return (ts_ms >= day_start_ms(first)) & (ts_ms < day_start_ms(last) + DAY_MS)
