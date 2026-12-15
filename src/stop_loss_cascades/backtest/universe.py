"""Tradable universe as of a date (PRD Stage 3, flaw: survivorship)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Listing:
    """Trading life of one perpetual."""

    symbol: str
    listed_on: date
    delisted_on: date | None = None
    """First date without trading; None while still listed."""

    def trades_on(self, day: date) -> bool:
        return self.listed_on <= day and (self.delisted_on is None or day < self.delisted_on)


@dataclass(frozen=True)
class Universe:
    """A set of perpetuals, including those delisted since."""

    listings: tuple[Listing, ...]

    def as_of(self, day: date) -> list[str]:
        """Symbols tradable on ``day``."""
        return [x.symbol for x in self.listings if x.trades_on(day)]

    def survivors(self) -> list[str]:
        """Symbols still listed today, whatever the date asked about (the flaw)."""
        return [x.symbol for x in self.listings if x.delisted_on is None]
