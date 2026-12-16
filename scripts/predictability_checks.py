"""Exploratory checks on the Stage 4 results. Chosen after seeing them; they decide nothing.

1. How much of the AUC comes from the label being partly settled at the break.
2. Whether the classifier's probability says anything about the return after the break.
3. Whether the open-interest drop still goes with the move that comes after its interval.

    uv run python scripts/predictability_checks.py data/episode_cache --work-dir data --s3
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades import cli
from stop_loss_cascades.config import load_folds
from stop_loss_cascades.data.download import Market
from stop_loss_cascades.data.parquet import DAY_MS, day_start_ms
from stop_loss_cascades.eval.bootstrap import day_block_bootstrap
from stop_loss_cascades.events import build, forced_flow
from stop_loss_cascades.models import classifier
from stop_loss_cascades.rl.episode_cache import EpisodeCache

ROWS: list[dict[str, object]] = []
CRASH = date(2025, 10, 10)


def add(check: str, case: str, n: int, value: float, low=None, high=None) -> None:
    ROWS.append(
        {"check": check, "case": case, "n": n, "value": value, "ci_lower": low, "ci_upper": high}
    )


def auc_rows(check: str, case: str, predictions: pl.DataFrame) -> None:
    _, auc, lead = classifier.auc_table(predictions, 2_000, 0.95, 0)
    n = predictions.filter(pl.col("label") != "ambiguous").height
    add(check, f"{case}: LightGBM AUC", n, auc.estimate, auc.lower, auc.upper)
    add(check, f"{case}: lead over volatility and time", n, lead.estimate, lead.lower, lead.upper)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path("data"))
    parser.add_argument("--s3", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("reports/stage4/exploratory.csv"))
    args = parser.parse_args()
    folds = load_folds()
    store = cli._open_store(args.work_dir, args.s3, cli.DEFAULT_CONFIG_DIR)
    symbols = cli._market_symbols("um", None, cli.DEFAULT_CONFIG_DIR)
    events = build.load_dataset(store, Market.USD_M, "events", symbols)
    table = classifier.break_features(EpisodeCache.open(args.cache))

    # 1. the label counts from the level, so a break that starts far beyond it has a head start
    distance = table.select("event_id", pl.col("distance_from_level").alias("start"))
    for low, high in ((0, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 99)):
        own = table.join(distance, on="event_id").filter(pl.col("start").is_between(low, high))
        share = [(own["label"] == label).mean() for label in ("cascade", "reversal")]
        for label, value in zip(("cascade", "reversal"), share, strict=True):
            add(
                "start beyond the level", f"{low} to {high} sigma: share {label}", own.height, value
            )
    full = classifier.predict_folds(table, folds, 0)
    near = full.join(distance, on="event_id").filter(pl.col("start") < 0.2).drop("start")
    auc_rows("AUC", "all events", full)
    auc_rows("AUC", "breaks under 0.2 sigma beyond the level", near)
    # the plan's continuation counts from the level; here both labels count from the break price
    sigma = pl.col("sigma_bps")
    entry = events.select(
        "event_id",
        pl.when((pl.col("c_entry_bps_60") >= sigma) & pl.col("still_beyond_level"))
        .then(pl.lit("cascade"))
        .when((pl.col("c_entry_bps_60") < 0.5 * sigma) & pl.col("back_through_level"))
        .then(pl.lit("reversal"))
        .otherwise(pl.lit("ambiguous"))
        .alias("label"),
    )
    relabelled = table.drop("label").join(entry, on="event_id", how="left")
    auc_rows(
        "AUC", "labels counted from the break price", classifier.predict_folds(relabelled, folds, 0)
    )
    groups = {
        "distance from the level": ("distance_from_level",),
        "past returns": tuple(n for n in classifier.MARKET_FIELDS if n.startswith("ret_")),
        "flow": ("flow_z_peak_10s", "flow_z_peak_60s", "liquidation_proxy"),
        "open interest and funding": ("oi_change", "funding_rate"),
        "level types and count": (*(n for n in classifier.MARKET_FIELDS if n.startswith("level_")),
                                  "merged_level_count"),
    }  # fmt: skip
    for name, dropped in groups.items():
        kept = tuple(n for n in classifier.MARKET_FIELDS if n not in dropped)
        classifier.MODELS["lightgbm"] = kept
        auc_rows("AUC", f"without {name}", classifier.predict_folds(table, folds, 0))
    classifier.MODELS["lightgbm"] = classifier.MARKET_FIELDS

    # 2. gross return of trading with the break and holding for 60 minutes, by probability
    held = full.join(events.select("event_id", "trade_gross_bps_hold", "trade_net_bps_hold"),
                     on="event_id").filter(pl.col("trade_gross_bps_hold").is_finite())  # fmt: skip
    held = held.with_columns(
        ((pl.col("lightgbm").rank("ordinal") - 1) * 5 // pl.len()).over("fold").alias("fifth")
    )
    calm = pl.col("ts_ms") // DAY_MS != day_start_ms(CRASH) // DAY_MS
    cases = [(f"fifth {k + 1} of probability", pl.col("fifth") == k) for k in range(5)]
    cases += [(f"{name}, without {CRASH}", keep & calm) for name, keep in cases]
    cases += [("probability at least 0.5", pl.col("lightgbm") >= 0.5), ("all", pl.lit(True))]
    for case, keep in cases:
        own = held.filter(keep)
        for column, name in (("trade_gross_bps_hold", "gross"), ("trade_net_bps_hold", "net")):
            days = own["ts_ms"].to_numpy() // DAY_MS
            ci = day_block_bootstrap(own[column].to_numpy(), days, 0, "mean", 5_000)
            add("hold 60 minutes with the break", f"{case}: mean {name} bps", own.height,
                ci.estimate, ci.lower, ci.upper)  # fmt: skip

    # 3. the open-interest interval ends at most 5 minutes after the break
    later = events.with_columns((pl.col("c_entry_bps_60") - pl.col("c_entry_bps_5")).alias("x"))
    for column, case in (("c_entry_bps_5", "first 5 minutes"), ("x", "added after 5 minutes")):
        swapped = later.with_columns(pl.col(column).alias("c_entry_bps_60"))
        result, deciding = forced_flow.h2_table(swapped, 2_000, 0.95, 0)
        n = result.filter((pl.col("symbol") == "ALL") & (pl.col("outcome") == "sigma"))
        add("open-interest drop and continuation in sigma", case, n["n_events"][0],
            deciding.estimate, deciding.lower, deciding.upper)  # fmt: skip
        volume = n.filter(pl.col("measure") == "volume_z").row(0, named=True)
        add("volume z-score and continuation in sigma", case, volume["n_events"],
            volume["spearman"], volume["ci_lower"], volume["ci_upper"])  # fmt: skip

    out = pl.DataFrame(ROWS, infer_schema_length=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(args.out, float_precision=4)
    for row in out.iter_rows(named=True):
        ci = "" if row["ci_lower"] is None else f" [{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]"
        print(f"{row['check']} | {row['case']} | n={row['n']:,} | {row['value']:.3f}{ci}")
    print(f"probabilities span {np.round(full['lightgbm'].quantile(0.05), 2)} to "
          f"{np.round(full['lightgbm'].quantile(0.95), 2)}")  # fmt: skip


if __name__ == "__main__":
    main()
