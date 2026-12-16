"""RQ2 classifier check (PRD Stage 4)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from stop_loss_cascades.config import load_folds
from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms
from stop_loss_cascades.eval.bootstrap import Interval
from stop_loss_cascades.features.build import MARKET_FIELDS
from stop_loss_cascades.models import classifier

FOLDS = load_folds()


def synthetic(n: int = 6_000, signal: float = 1.0, seed: int = 0) -> pl.DataFrame:
    """Events over the development period; only ``ret_5m`` carries a signal."""
    rng = np.random.default_rng(seed)
    first, last = day_start_ms(date(2022, 1, 1)), day_start_ms(date(2026, 5, 31)) + DAY_MS
    values = rng.normal(size=(n, len(MARKET_FIELDS)))
    table = pl.DataFrame(values, schema=list(MARKET_FIELDS))
    score = signal * values[:, MARKET_FIELDS.index("ret_5m")] + rng.normal(size=n)
    label = np.where(score > 0, "cascade", "reversal").astype(object)
    label[rng.random(n) < 0.3] = "ambiguous"
    return table.with_columns(
        pl.Series("event_id", [f"e{i}" for i in range(n)]),
        pl.Series("symbol", rng.choice(["A", "B"], n)),
        pl.Series("ts_ms", np.sort(rng.integers(first, last, n))),
        pl.Series("label", label.tolist()),
    )


def test_weighted_auc_matches_scikit_learn_with_ties_and_repeats() -> None:
    rng = np.random.default_rng(1)
    score = rng.integers(0, 12, 400) / 10
    positive = rng.random(400) < 0.3 + score / 4
    weights = rng.integers(0, 4, (3, 400))
    got = classifier.weighted_auc(score, positive, weights)
    want = [roc_auc_score(positive, score, sample_weight=w) for w in weights]
    np.testing.assert_allclose(got, want)


def test_a_real_signal_passes_and_noise_does_not() -> None:
    for signal, passes in ((1.0, True), (0.0, False)):
        predictions = classifier.predict_folds(synthetic(signal=signal), FOLDS, seed=0)
        table, auc, lead = classifier.auc_table(predictions, 300, 0.95, seed=0)
        assert classifier.rq2_passes(auc, lead) is passes
        average = table.filter((pl.col("fold") == 0) & (pl.col("model") == "lightgbm"))
        folds = table.filter((pl.col("fold") > 0) & (pl.col("model") == "lightgbm"))
        assert average["auc"][0] == pytest.approx(folds["auc"].mean())
        assert auc.lower < auc.estimate < auc.upper


def test_every_test_event_is_predicted_from_earlier_events_only() -> None:
    """Changing labels and features after a fold's training window leaves it unchanged."""
    table = synthetic(3_000)
    fold = FOLDS.fold(1)
    before = classifier.predict_folds(table, FOLDS, seed=0)
    cut = day_start_ms(fold.train_end)  # the embargo day itself is not used either
    changed = table.with_columns(
        pl.when(pl.col("ts_ms") >= cut)
        .then(pl.lit("cascade"))
        .otherwise(pl.col("label"))
        .alias("label")
    )
    after = classifier.predict_folds(changed, FOLDS, seed=0)
    for name in classifier.MODELS:
        own = [f.filter(pl.col("fold") == 1)[name].to_numpy() for f in (before, after)]
        np.testing.assert_array_equal(*own)
    assert (before["label"] == "ambiguous").any()


def test_criterion_needs_both_the_level_and_the_lead() -> None:
    ok, low = Interval(0.56, 0.54, 0.58), Interval(0.549, 0.54, 0.56)
    lead, none = Interval(0.02, 0.01, 0.03), Interval(0.02, -0.001, 0.04)
    assert classifier.rq2_passes(ok, lead)
    assert not classifier.rq2_passes(low, lead)
    assert not classifier.rq2_passes(ok, none)


def test_report_command_end_to_end(tmp_path) -> None:
    """A small cache and event table in, the full report out."""
    from typer.testing import CliRunner

    from stop_loss_cascades.cli import app
    from stop_loss_cascades.data import parquet, pipeline
    from stop_loss_cascades.data.download import Market
    from stop_loss_cascades.rl import episode_cache

    table = synthetic(2_500)
    n, rng = table.height, np.random.default_rng(0)
    cache = tmp_path / "cache"
    cache.mkdir()
    names = ["event_id", "symbol", "ts_ms", "label"]
    table.select(names).write_parquet(cache / episode_cache.EVENTS_FILE)
    pl.DataFrame({"symbol": ["A"], "ts_ms": [0], "rate": [0.0]}).write_parquet(
        cache / episode_cache.FUNDING_FILE
    )
    market = np.zeros((n, 241, 22), dtype=np.float32)
    market[:, 0, :21] = table.select(MARKET_FIELDS).to_numpy()
    market.tofile(cache / episode_cache.MARKET_FILE)
    for file, dtype in episode_cache.TAPE_FILES.values():
        np.zeros(1, dtype=dtype).tofile(cache / file)
    events = table.select("event_id", "ts_ms").with_columns(
        pl.lit("BTCUSDT").alias("symbol"),
        pl.Series("oi_change", rng.normal(size=n)),
        pl.Series("flow_z_peak", rng.normal(size=n)),
        pl.Series("c_entry_bps_60", rng.normal(size=n)),
        pl.lit(50.0).alias("sigma_bps"),
    )
    store = pipeline.Store(tmp_path / "work")
    folder = pipeline.processed_dir(store, Market.USD_M, "events", "BTCUSDT")
    parquet.write_parquet(events, folder / "month=2022-01" / "part.parquet")
    result = CliRunner().invoke(
        app,
        ["predictability-report", "--cache", str(cache), "--work-dir", str(tmp_path / "work"),
         "--out", str(tmp_path / "reports"), "--resamples", "100"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    written = {p.name for p in (tmp_path / "reports" / "stage4").iterdir()}
    assert written == {"README.md", "auc.csv", "auc_by_asset.csv", "h2.csv", "auc.png", "h2.png"}
    text = (tmp_path / "reports" / "stage4" / "README.md").read_text(encoding="utf-8")
    assert "H2 is **not supported**" in text
    stored = list((tmp_path / "work").rglob("predictions.parquet"))
    assert len(stored) == 1
