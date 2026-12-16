"""Cascade-vs-reversal classifiers, the RQ2 check (PRD Stage 4).

Per walk-forward fold, logistic regression and LightGBM predict cascade against reversal
from the market features at the break, and a LightGBM that sees only volatility and time
of day is the comparison. Ambiguous events are excluded from training and scoring. The
Stage 2 gate cut this stage to the AUC check. Settings are fixed, not tuned.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from stop_loss_cascades.config import FoldsConfig
from stop_loss_cascades.data.parquet import DAY_MS
from stop_loss_cascades.eval.bootstrap import Interval, interval_from
from stop_loss_cascades.eval.folds import Split, in_split
from stop_loss_cascades.events.outcomes import Label
from stop_loss_cascades.features.build import MARKET_FIELDS, SIGNED_FIELDS
from stop_loss_cascades.rl.episode_cache import EpisodeCache

AUC_PASS_THRESHOLD = 0.55
VOL_TIME_FEATURES: tuple[str, ...] = ("sigma", "tod_sin", "tod_cos")
"""Features available to the comparison model."""

MODELS: dict[str, tuple[str, ...]] = {
    "lightgbm": MARKET_FIELDS,
    "logistic": MARKET_FIELDS,
    "vol_time": VOL_TIME_FEATURES,
}
MAIN_MODEL, COMPARISON = "lightgbm", "vol_time"
_BATCH = 500


def break_features(cache: EpisodeCache) -> pl.DataFrame:
    """One row per event: its features at the break, turned to face the break, and label."""
    values = np.asarray(cache.market[cache.rows, 0, : len(MARKET_FIELDS)], dtype=float)
    table = pl.DataFrame(values, schema=list(MARKET_FIELDS))
    table = table.with_columns(pl.col(name) * pl.col("break_direction") for name in SIGNED_FIELDS)
    return pl.concat(
        [cache.events.select("event_id", "symbol", "ts_ms", "label"), table], how="horizontal"
    )


def _estimator(model: str, seed: int):
    if model == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000))
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
        deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1,
    )  # fmt: skip


def fit_predict(train: pl.DataFrame, test: pl.DataFrame, model: str, seed: int) -> np.ndarray:
    """Cascade probability of every test event, from the labelled training events."""
    names = list(MODELS[model])
    labelled = train.filter(pl.col("label") != Label.AMBIGUOUS.value)
    target = (labelled["label"] == Label.CASCADE.value).to_numpy().astype(int)
    fitted = _estimator(model, seed).fit(labelled.select(names).to_numpy(), target)
    return fitted.predict_proba(test.select(names).to_numpy())[:, 1]


def predict_folds(table: pl.DataFrame, folds: FoldsConfig, seed: int) -> pl.DataFrame:
    """Test-fold probabilities of every model, for ambiguous events too.

    Returns:
        ``event_id``, ``symbol``, ``ts_ms``, ``label``, ``fold`` and one column per model.
    """
    ts_ms, out = table["ts_ms"].to_numpy(), []
    for fold in folds.folds:
        parts = [
            table.filter(in_split(ts_ms, fold, split, folds.embargo_days))
            for split in (Split.TRAIN, Split.TEST)
        ]
        out.append(
            parts[1]
            .select("event_id", "symbol", "ts_ms", "label")
            .with_columns(
                pl.lit(fold.id).alias("fold"),
                *(pl.Series(name, fit_predict(*parts, name, seed)) for name in MODELS),
            )
        )
    return pl.concat(out)


def weighted_auc(score: np.ndarray, positive: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """ROC AUC under each row of ``weights``; tied scores count half."""
    order = np.argsort(score, kind="stable")
    starts = np.flatnonzero(np.concatenate(([True], np.diff(score[order]) > 0)))
    sorted_weights = np.atleast_2d(weights)[:, order].astype(float)
    hit = positive[order].astype(float)
    above = np.add.reduceat(sorted_weights * hit, starts, axis=1)
    below = np.add.reduceat(sorted_weights * (1 - hit), starts, axis=1)
    before = np.cumsum(below, axis=1) - below
    pairs = above.sum(axis=1) * below.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (above * (before + below / 2)).sum(axis=1) / pairs


def _fold_resamples(
    own: pl.DataFrame, n_resamples: int, rng: np.random.Generator
) -> dict[str, tuple[float, np.ndarray]]:
    """AUC and its day-block resamples for every model, on the same drawn days."""
    positive = (own["label"] == Label.CASCADE.value).to_numpy()
    days, position = np.unique(own["ts_ms"].to_numpy() // DAY_MS, return_inverse=True)
    share = np.full(len(days), 1 / len(days))
    drawn: dict[str, list[np.ndarray]] = {name: [] for name in MODELS}
    for start in range(0, n_resamples, _BATCH):
        size = min(_BATCH, n_resamples - start)
        weights = rng.multinomial(len(days), share, size=size)[:, position]
        for name in MODELS:
            drawn[name].append(weighted_auc(own[name].to_numpy(), positive, weights))
    once = np.ones((1, own.height))
    return {
        name: (
            float(weighted_auc(own[name].to_numpy(), positive, once)[0]),
            np.concatenate(drawn[name]),
        )
        for name in MODELS
    }


def auc_table(predictions: pl.DataFrame, n_resamples: int, confidence: float, seed: int):
    """AUC per fold and averaged over folds, with day-block bootstrap intervals.

    Returns:
        The table (one row per fold and model, fold 0 being the average, plus the lead of
        the main model over the comparison as model ``lead``), and the two intervals RQ2
        is judged on: the main model's average AUC and its lead.
    """
    rng = np.random.default_rng(seed)
    labelled = predictions.filter(pl.col("label") != Label.AMBIGUOUS.value)
    results: dict[int, dict[str, tuple[float, np.ndarray]]] = {}
    sizes: dict[int, tuple[int, float]] = {}
    for (fold,), own in labelled.group_by("fold", maintain_order=True):
        results[fold] = _fold_resamples(own, n_resamples, rng)
        sizes[fold] = own.height, float((own["label"] == Label.CASCADE.value).mean())
    results[0] = {
        name: (
            float(np.mean([r[name][0] for r in results.values()])),
            np.mean([r[name][1] for r in results.values()], axis=0),
        )
        for name in MODELS
    }
    sizes[0] = labelled.height, float((labelled["label"] == Label.CASCADE.value).mean())
    rows, judged = [], {}
    for fold, models in results.items():
        main, other = models[MAIN_MODEL], models[COMPARISON]
        for name, (value, draws) in {
            **models, "lead": (main[0] - other[0], main[1] - other[1])
        }.items():  # fmt: skip
            interval = interval_from(value, draws, confidence)
            judged[fold, name] = interval
            rows.append(
                {
                    "fold": fold,
                    "model": name,
                    "n_events": sizes[fold][0],
                    "cascade_share": sizes[fold][1],
                    "auc": value,
                    "ci_lower": interval.lower,
                    "ci_upper": interval.upper,
                }  # fmt: skip
            )
    return pl.DataFrame(rows).sort("fold"), judged[0, MAIN_MODEL], judged[0, "lead"]


def rq2_passes(auc: Interval, lead: Interval) -> bool:
    """The RQ2 criterion as fixed in docs/decisions.md on 16 Dec 2026."""
    return auc.estimate >= AUC_PASS_THRESHOLD and lead.lower > 0


def asset_table(predictions: pl.DataFrame) -> pl.DataFrame:
    """Average test-fold AUC per asset and model, for context."""
    labelled = predictions.filter(pl.col("label") != Label.AMBIGUOUS.value)
    rows = []
    for (symbol,), own in labelled.group_by("symbol", maintain_order=True):
        row: dict[str, object] = {"symbol": symbol, "n_events": own.height}
        for name in MODELS:
            values = [
                weighted_auc(
                    f[name].to_numpy(), (f["label"] == Label.CASCADE.value).to_numpy(),
                    np.ones((1, f.height)),
                )[0]
                for _, f in own.group_by("fold")
            ]  # fmt: skip
            row[name] = float(np.mean(values))
        rows.append(row)
    return pl.DataFrame(rows)
