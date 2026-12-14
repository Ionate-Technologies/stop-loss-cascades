"""Multiple-testing correction (PRD Stage 2).

Benjamini-Hochberg false-discovery control at 10% across the RQ1 grid of asset x
level type x direction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

FDR_LEVEL = 0.10


def benjamini_hochberg(p_values: np.ndarray, fdr: float = FDR_LEVEL) -> np.ndarray:
    """Benjamini-Hochberg step-up procedure.

    Args:
        p_values: One p-value per cell of the asset x level type x direction grid.
        fdr: Target false-discovery rate (10%).

    Returns:
        Boolean array, True where the null is rejected, in the input order.
    """
    raise NotImplementedError("TODO(Stage 2): Benjamini-Hochberg at 10%")
