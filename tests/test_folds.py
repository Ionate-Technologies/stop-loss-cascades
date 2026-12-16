"""Walk-forward splits (PRD evaluation protocol)."""

from datetime import date

import numpy as np
import pytest

from stop_loss_cascades.config import load_folds
from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms
from stop_loss_cascades.eval.folds import Split, in_split, split_window

FOLDS = load_folds()


def test_embargo_comes_off_the_end_of_training_only() -> None:
    fold = FOLDS.fold(1)
    assert split_window(fold, Split.TRAIN, 1) == (date(2022, 1, 1), date(2023, 12, 30))
    assert split_window(fold, Split.TEST, 1) == (date(2024, 1, 1), date(2024, 6, 30))
    assert split_window(fold, Split.TUNE_TRAIN, 1) == (date(2022, 1, 1), date(2023, 6, 29))
    assert split_window(fold, Split.TUNE, 1) == (date(2023, 7, 1), date(2023, 12, 31))


def test_only_fold_one_has_a_tuning_window() -> None:
    with pytest.raises(ValueError, match="no tuning window"):
        split_window(FOLDS.fold(2), Split.TUNE, 1)


def test_days_split_at_midnight_and_the_embargo_day_belongs_to_neither() -> None:
    fold = FOLDS.fold(1)
    ends = [date(2023, 12, 30), date(2023, 12, 31), date(2024, 1, 1), date(2024, 6, 30)]
    ts = np.array([day_start_ms(d) + DAY_MS - 1 for d in ends])
    assert in_split(ts, fold, Split.TRAIN, 1).tolist() == [True, False, False, False]
    assert in_split(ts, fold, Split.TEST, 1).tolist() == [False, False, True, True]


def test_no_development_split_reaches_the_holdout() -> None:
    for fold in FOLDS.folds:
        assert split_window(fold, Split.TEST, 1)[1] < FOLDS.holdout.test_start
