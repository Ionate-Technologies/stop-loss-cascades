"""Multiple-testing correction (PRD Stage 2).

Benjamini-Hochberg false-discovery control at 10% across the RQ1 grid of asset x
level type x direction.
"""

from __future__ import annotations

import numpy as np

FDR_LEVEL = 0.10


def benjamini_hochberg(p_values: np.ndarray, fdr: float = FDR_LEVEL) -> np.ndarray:
    """Benjamini-Hochberg step-up procedure.

    Args:
        p_values: One p-value per cell of the asset x level type x direction grid.
            NaN entries are never rejected and do not count as tests.
        fdr: Target false-discovery rate (10%).

    Returns:
        Boolean array, True where the null is rejected, in the input order.
    """
    p_values = np.asarray(p_values, dtype=float)
    rejected = np.zeros(len(p_values), dtype=bool)
    tested = np.flatnonzero(np.isfinite(p_values))
    if len(tested) == 0:
        return rejected
    order = tested[np.argsort(p_values[tested], kind="stable")]
    ranks = np.arange(1, len(order) + 1)
    passing = np.flatnonzero(p_values[order] <= fdr * ranks / len(order))
    if len(passing):
        rejected[order[: passing[-1] + 1]] = True
    return rejected
