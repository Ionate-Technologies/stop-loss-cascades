"""Walk-forward folds (PRD Stage 2, first needed for the fold-1 exit choice).

Expanding training window with a 1-day embargo between training and test. Folds:
1 train Jan 2022 - Dec 2023 (Jul-Dec 2023 held out for tuning), test Jan-Jun 2024;
2 test Jul-Dec 2024; 3 test Jan-Jun 2025; 4 test Jul 2025 - May 2026. Locked holdout
1 Jun - 30 Nov 2026, evaluated once in Stage 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

EMBARGO = timedelta(days=1)


@dataclass(frozen=True, slots=True)
class Fold:
    """One walk-forward fold; ends are inclusive UTC dates."""

    number: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date


def walk_forward_folds(embargo: timedelta = EMBARGO) -> list[Fold]:
    """The four development folds with the training end pulled back by the embargo."""
    raise NotImplementedError("TODO(Stage 2): four walk-forward folds with 1-day embargo")


def split_by_fold(event_days: list[date], fold: Fold) -> tuple[list[int], list[int]]:
    """Indices of events falling in the fold's training and test windows.

    Returns:
        ``(train_idx, test_idx)``; no training event may fall inside the embargo.
    """
    raise NotImplementedError("TODO(Stage 2): split event indices into train and test by fold")
