"""The released dataset holds derived, historical data only (PRD Stage 7)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import polars as pl
import yaml

from stop_loss_cascades import release
from stop_loss_cascades.config import load_config
from stop_loss_cascades.data import parquet
from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms
from stop_loss_cascades.data.pipeline import Store

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config()
END = day_start_ms(date(2026, 12, 1))


def test_levels_still_active_at_the_end_are_left_out() -> None:
    rows = [
        ("prev_day", END - 2 * DAY_MS, END - DAY_MS, True),
        ("prev_day", END - DAY_MS, END, True),
        ("prev_week", END - DAY_MS, END + 6 * DAY_MS, False),
        ("week_52", END - DAY_MS, None, False),
        ("swing_4h", END - 8 * DAY_MS, None, True),
        ("swing_4h", END - 6 * DAY_MS, None, False),
        ("round_number", 0, None, True),
    ]
    schema = ["level_type", "available_from", "valid_until", "keep"]
    table = pl.DataFrame(rows, schema=schema, orient="row")
    kept = release.closed_levels(table, date(2026, 11, 30), 7)
    assert kept["keep"].all() and kept.height == table["keep"].sum()
    swing = kept.filter(pl.col("level_type") == "swing_4h")
    assert swing["valid_until"].to_list() == [END - DAY_MS]


def test_dataset_is_built_from_the_store(tmp_path) -> None:
    store, symbols = Store(tmp_path / "work"), [s.symbol for s in CONFIG.assets.symbols]
    um = store.root / "processed/um"
    for number, base in enumerate((um, store.root / "processed/_holdout")):
        for symbol in symbols:
            row = {"event_id": f"{symbol}{number}", "symbol": symbol, "ts_ms": number}
            events = pl.DataFrame([row | {"trade_net_bps_r25": 1.0, "label": "cascade"}])
            trades = pl.DataFrame([row | {"scenario": s} for s in ("hardened", "match_x")])
            for name, table in (("events", events), ("rule_trades", trades)):
                folder = base / name / f"symbol={symbol}" / "month=2026-01"
                parquet.write_parquet(table, folder / "part.parquet")
            parquet.write_parquet(
                pl.DataFrame([row]), base / "controls" / f"symbol={symbol}" / "controls.parquet"
            )
        one = pl.DataFrame([{"event_id": "x", "number": number}])
        parquet.write_parquet(one, base / "classifier_predictions/predictions.parquet")
        parquet.write_parquet(one, base / "policy_results/episodes.parquet")
    for symbol in symbols:
        level = {"symbol": symbol, "level_type": "prev_day", "side": "low", "price": 1.0}
        level |= {"available_from": 0, "valid_until": DAY_MS}
        parquet.write_parquet(pl.DataFrame([level]), um / f"levels/symbol={symbol}/levels.parquet")
    parquet.write_parquet(pl.DataFrame({"path": ["a"]}), store.root / "processed/manifest.parquet")
    runs, reports, out = tmp_path / "runs", tmp_path / "reports", tmp_path / "out"
    parquet.write_parquet(pl.DataFrame({"run_id": ["A"]}), runs / "registry.parquet")
    (reports / "stage2").mkdir(parents=True)
    (reports / "stage2/rq1.csv").write_text("a\n1\n")
    rows = release.build(store, CONFIG, runs, out, reports, ROOT / release.CARD)
    assert rows["events"] == rows["rule_trades"] == rows["controls"] == 8
    events = pl.read_parquet(out / "data/events.parquet")
    assert set(events["period"]) == {"development", "holdout"}
    assert "trade_net_bps_r25" not in events.columns
    assert (out / "results/stage2/rq1.csv").exists()
    card = (out / "README.md").read_text(encoding="utf-8")
    listed = yaml.safe_load(card.split("---")[1])["configs"]
    files = {c["data_files"] for c in listed}
    assert files == {f"data/{p.name}" for p in (out / "data").iterdir()}
    assert set(re.findall(r"^\| `(\w+)` \|", card, re.M)) == set(rows)
    assert "Historical research only" in card
