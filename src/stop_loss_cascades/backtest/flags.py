"""Planted-flaw flags for the backtester (PRD Stage 3).

One engine runs every mode. Each flaw is a separate flag: the naive backtester
is all seven flags on, the hardened backtester is all seven off, and a
single-flaw run (variants C1-C7) turns on exactly one.
"""

from enum import StrEnum


class Flaw(StrEnum):
    """The seven planted flaws. Declaration order defines variants C1-C7."""

    LOOKAHEAD_LEVELS = "lookahead_levels"
    """Today's final high/low is used as a level intraday."""

    FILL_AT_TOUCH = "fill_at_touch"
    """Orders fill at the exact level price."""

    NO_SIZE_SLIPPAGE = "no_size_slippage"
    """Fill price is independent of order size."""

    NO_COSTS = "no_costs"
    """No fees and no funding."""

    BAR_CLOSE_EXEC = "bar_close_exec"
    """Orders execute at the 1-minute bar close."""

    SURVIVORSHIP = "survivorship"
    """The asset universe is the set of coins listed today."""

    OPTIMISTIC_INTRABAR = "optimistic_intrabar"
    """When stop and target fall inside one bar, the target is assumed hit first."""


type FlawSet = frozenset[Flaw]

HARDENED: FlawSet = frozenset()
"""Hardened mode: every flaw off."""

NAIVE: FlawSet = frozenset(Flaw)
"""Naive mode: every flaw on."""


def single_flaw(flaw: Flaw) -> FlawSet:
    """Return the flag set for a single-flaw ablation (hardened plus one flaw)."""
    return frozenset({flaw})
