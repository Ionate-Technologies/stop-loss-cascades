"""Where the holdout run reads and writes (PRD Stage 6).

The run shares the converted market data with the rest of the project and keeps everything
it derives in its own folder, so no development command can read a holdout event or result
and the holdout run cannot pick up a development one.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from stop_loss_cascades.data.pipeline import PROCESSED, RAW, Store

SHARED = frozenset({"trades", "one_second", "klines", "metrics", "levels"})
"""Datasets made from market data alone, before any event is detected."""
RESULTS = (PROCESSED, "_holdout")
_MARKET = "um"


@dataclass
class IsolatedStore(Store):
    """A work folder that reads shared market data from the bucket and uploads nothing."""

    def _shared(self, path: Path) -> bool:
        parts = path.relative_to(self.root).parts
        if parts[0] == RAW or parts[:2] == (PROCESSED, "_quality"):
            return True
        return parts[:2] == (PROCESSED, _MARKET) and len(parts) > 2 and parts[2] in SHARED

    def exists(self, path: Path) -> bool:
        return super().exists(path) if self._shared(path) else path.exists()

    def fetch(self, path: Path) -> Path | None:
        if self._shared(path):
            return super().fetch(path)
        return path if path.exists() else None

    def list(self, folder: Path) -> list[Path]:
        if self._shared(folder):
            return super().list(folder)
        return sorted(p for p in folder.rglob("*") if p.is_file()) if folder.exists() else []

    def publish(self, path: Path) -> None:
        return None

    def discard(self, *paths: Path) -> None:
        super().discard(*(p for p in paths if self._shared(p)))


class RunRecord:
    """The list of attempts at the holdout, kept in the project store."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.path = store.root.joinpath(*RESULTS, "run.json")

    def attempts(self) -> list[dict[str, object]]:
        self.store.discard(self.path)  # the bucket's copy is the one that counts
        local = self.store.fetch(self.path)
        return json.loads(local.read_text(encoding="utf-8")) if local else []

    @property
    def finished(self) -> bool:
        return any(a["finished_utc_ms"] for a in self.attempts())

    def _save(self, attempts: list[dict[str, object]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(attempts, indent=1), encoding="utf-8")
        self.store.publish(self.path)

    def start(self, commit: str) -> None:
        """Log a new attempt. Refused once an attempt has finished."""
        attempts = self.attempts()
        if any(a["finished_utc_ms"] for a in attempts):
            raise ValueError("the holdout has already been run")
        started = {"commit": commit, "started_utc_ms": _now(), "finished_utc_ms": None}
        self._save([*attempts, started])

    def finish(self) -> list[dict[str, object]]:
        attempts = self.attempts()
        attempts[-1]["finished_utc_ms"] = _now()
        self._save(attempts)
        return attempts


def _now() -> int:
    return int(time.time() * 1000)
