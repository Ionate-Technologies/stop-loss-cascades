"""Stage 2 report: tables, plots and the summary page under ``reports/stage2/``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.eval import reports
from stop_loss_cascades.events.params import EventParams
from stop_loss_cascades.events.study import ALL, StudySettings

STAGE = "stage2"
ASSET_COLOURS = {
    "BTCUSDT": "#f7931a",
    "ETHUSDT": "#627eea",
    "SOLUSDT": "#14a085",
    "AVAXUSDT": "#e84142",
}


def _figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_events_vs_controls(horizons: pl.DataFrame, root: Path) -> Path:
    """Median continuation of events and controls per asset at each horizon."""
    plt = _figure()
    assets = [s for s in horizons["symbol"].unique(maintain_order=True).to_list() if s != ALL]
    figure, axes = plt.subplots(1, len(assets), figsize=(3.6 * len(assets), 3.6), sharey=False)
    for axis, symbol in zip(np.atleast_1d(axes), assets, strict=True):
        rows = horizons.filter(pl.col("symbol") == symbol).sort("horizon_min")
        x = np.arange(rows.height)
        axis.bar(x - 0.2, rows["median_event"], 0.4, label="Level breaks", color="#1f3a5f")
        axis.bar(x + 0.2, rows["median_control"], 0.4, label="Matched controls", color="#9aa5b1")
        axis.set_xticks(x, [f"{h} min" for h in rows["horizon_min"]])
        axis.set_title(symbol)
        axis.set_ylabel("Median continuation (bps)")
    np.atleast_1d(axes)[0].legend(frameon=False)
    figure.suptitle("Continuation after the moment: level breaks against matched controls")
    figure.tight_layout()
    path = reports.write_figure(figure, STAGE, "rq1_events_vs_controls", root)
    plt.close(figure)
    return path


def plot_effect_sizes(rq4: pl.DataFrame, root: Path) -> Path:
    """RQ4: effect size per asset with its confidence interval."""
    plt = _figure()
    figure, axis = plt.subplots(figsize=(5.5, 3.6))
    rows = rq4.sort("rank")
    x = np.arange(rows.height)
    centre = rows["effect_sigma"].to_numpy()
    errors = np.vstack((centre - rows["ci_lower"].to_numpy(), rows["ci_upper"].to_numpy() - centre))
    colours = [ASSET_COLOURS.get(s, "#1f3a5f") for s in rows["symbol"]]
    axis.bar(x, centre, color=colours)
    axis.errorbar(x, centre, yerr=errors, fmt="none", ecolor="black", capsize=4)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x, rows["symbol"].to_list())
    axis.set_ylabel("Events minus controls (median, in sigma)")
    axis.set_title("Effect size by asset, 60-minute horizon")
    figure.tight_layout()
    path = reports.write_figure(figure, STAGE, "rq4_effect_size", root)
    plt.close(figure)
    return path


def plot_fixed_rule(trades: pl.DataFrame, capital_usd: float, root: Path) -> Path:
    """Cumulative net result of the fixed-rule trade per asset."""
    plt = _figure()
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    for symbol in sorted(trades["symbol"].unique().to_list()):
        own = trades.filter(pl.col("symbol") == symbol).sort("ts_ms")
        when = own["ts_ms"].cast(pl.Datetime("ms")).to_numpy()
        usd = np.cumsum(own["net_bps"].to_numpy()) / 10_000 * capital_usd
        axis.plot(when, usd, label=symbol, color=ASSET_COLOURS.get(symbol))
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylabel(f"Cumulative net result (USD on ${capital_usd:,.0f})")
    axis.set_title("Fixed-rule trade after costs, development period")
    axis.legend(frameon=False)
    figure.tight_layout()
    path = reports.write_figure(figure, STAGE, "fixed_rule_cumulative", root)
    plt.close(figure)
    return path


def _num(value: float | None, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:,.{digits}f}"


def write_summary(
    root: Path,
    *,
    params: EventParams,
    settings: StudySettings,
    counts: pl.DataFrame,
    rq1: pl.DataFrame,
    horizons: pl.DataFrame,
    labels: pl.DataFrame,
    rq4: pl.DataFrame,
    rq4_difference: dict[str, float],
    rule_choice: pl.DataFrame,
    rule: pl.DataFrame,
    proxy: pl.DataFrame | None,
    proxy_summary: dict[str, object] | None,
    period: tuple[str, str],
    n_unmatched: int,
) -> Path:
    """Write ``reports/stage2/README.md``: what was found, against the pre-set criteria."""
    pooled = rq1.filter(pl.col("scope") == "pooled").row(0, named=True)
    rule_all = rule.filter(
        (pl.col("period") == "development")
        & (pl.col("symbol") == ALL)
        & (pl.col("direction") == ALL)
    ).row(0, named=True)
    after = rule.filter(
        (pl.col("period") == "after_choosing")
        & (pl.col("symbol") == ALL)
        & (pl.col("direction") == ALL)
    )
    continuation_ok = bool(pooled["ci_lower"] > 0)
    trade_ok = bool(rule_all["mean_net_bps"] > 0)
    passed = continuation_ok and trade_ok
    per_asset = counts.group_by("symbol").agg(pl.col("n_events").sum()).sort("symbol")
    totals = rq1.filter(pl.col("scope") == "asset").sort("symbol")
    grid = rq1.filter(pl.col("scope") == "grid")
    chosen = rule_choice.filter(pl.col("chosen")).row(0, named=True)
    primary = params.primary_horizon_min

    lines = [
        "# Stage 2: event study",
        "",
        f"Development period only, {period[0]} to {period[1]}. The locked holdout was not read. "
        "Nothing here is a trading recommendation.",
        "",
        "## RQ1: does a level break continue further than a matched random move?",
        "",
        "Pass criterion, set before any data was examined: the median continuation at level "
        "breaks exceeds the matched baseline with a bootstrap 95% CI excluding zero, and the "
        "fixed-rule trade has a positive mean net return after the hardened cost model.",
        "",
        f"- **Continuation, {primary}-minute horizon, all assets pooled:** events "
        f"{_num(pooled['median_event'])} bps against controls "
        f"{_num(pooled['median_control'])} bps. "
        f"Difference {_num(pooled['difference'])} bps, 95% CI {_num(pooled['ci_lower'])} to "
        f"{_num(pooled['ci_upper'])} ({pooled['n_events']:,} events, {pooled['n_controls']:,} "
        f"controls). {'Above zero.' if continuation_ok else 'Not above zero.'}",
        f"- **Fixed-rule trade after costs:** mean net {_num(rule_all['mean_net_bps'])} bps per "
        f"trade, 95% CI {_num(rule_all['ci_lower'])} to {_num(rule_all['ci_upper'])} "
        f"({rule_all['n_trades']:,} trades). {'Positive.' if trade_ok else 'Not positive.'}",
        f"- **RQ1 pass criterion: {'met' if passed else 'not met'}.**",
        "",
        "Both sides of the comparison are measured from the price at the moment itself (the "
        "break threshold for an event, the last price for a control), so neither starts ahead. "
        "The plan's own measure, from the level, is 5 bps larger for every event by construction "
        "and is reported in `horizons.csv`.",
        "",
        "| Asset | Events | Controls | Event median (bps) | Control median (bps) | Difference | "
        "95% CI | Difference (sigma) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in totals.iter_rows(named=True):
        lines.append(
            f"| {row['symbol']} | {row['n_events']:,} | {row['n_controls']:,} "
            f"| {_num(row['median_event'])} | {_num(row['median_control'])} "
            f"| {_num(row['difference'])} | {_num(row['ci_lower'])} to {_num(row['ci_upper'])} "
            f"| {_num(row['difference_sigma'], 3)} |"
        )
    significant = grid.filter(pl.col("bh_significant").fill_null(False))
    positive = significant.filter(pl.col("difference") > 0).height
    negative = significant.filter(pl.col("difference") < 0).height
    tested = grid.filter(pl.col("p_value").is_not_nan()).height
    lines += [
        "",
        f"Across the asset x level type x direction grid, {significant.height} of {tested} cells "
        f"differ from their controls after the Benjamini-Hochberg correction at "
        f"{settings.fdr:.0%}: {positive} with a larger continuation than controls and {negative} "
        "with a smaller one. The full grid is in `rq1.csv`.",
        "",
        "![Events against controls](rq1_events_vs_controls.png)",
        "",
        "### Size, timing and reversal",
        "",
        "| Horizon | Event median from level (bps) | Median time to extreme (min) | "
        "Median retracement, events | Median retracement, controls |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in horizons.filter(pl.col("symbol") == ALL).sort("horizon_min").iter_rows(named=True):
        lines.append(
            f"| {row['horizon_min']} min | {_num(row['median_c_from_level_bps'])} "
            f"| {_num(row['median_time_to_extreme_min'], 1)} "
            f"| {_num(row['median_retracement'])} | {_num(row['median_control_retracement'])} |"
        )
    shares = labels.group_by("label").agg(pl.col("n").sum()).sort("label")
    total = shares["n"].sum()
    share_text = ", ".join(
        f"{row['label']} {row['n'] / total:.0%}" for row in shares.iter_rows(named=True)
    )
    lines += [
        "",
        "Retracement is the share of the continuation given back by the end of the horizon.",
        "",
        f"Labels at the {primary}-minute horizon: {share_text}. Per asset and direction in "
        "`labels.csv`.",
        "",
        "### Fixed-rule trade",
        "",
        "Short a down-break (long an up-break) with the full $100,000 reference account; cover "
        "once price has given back a set share of the continuation, or at 60 minutes. One "
        "position per asset at a time. Costs: taker fee on both orders, a 1-second tape walk "
        "capped at 10% of aggressive volume, square-root impact, and funding.",
        "",
        f"The exit share was chosen on {settings.rule_train_start} to {settings.rule_train_end} "
        f"only (fold 1's training period): **{chosen['setting']}** "
        f"(mean net {_num(chosen['mean_net_bps'])} bps there). All settings tried are in "
        "`fixed_rule_choice.csv`.",
        "",
        "| Period | Scope | Trades | Mean net (bps) | 95% CI | Mean gross (bps) | Hit rate | "
        "Total net (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    names = {
        "development": "Whole development period",
        "choosing_period": "Choosing period",
        "after_choosing": "After the choosing period",
    }
    for row in rule.iter_rows(named=True):
        if row["direction"] != ALL:
            continue
        lines.append(
            f"| {names[row['period']]} | {'All assets' if row['symbol'] == ALL else row['symbol']} "
            f"| {row['n_trades']:,} | {_num(row['mean_net_bps'])} "
            f"| {_num(row['ci_lower'])} to {_num(row['ci_upper'])} | {_num(row['mean_gross_bps'])} "
            f"| {row['hit_rate']:.0%} | {_num(row['total_net_usd'], 0)} |"
        )
    if not after.is_empty():
        out = after.row(0, named=True)
        lines += [
            "",
            f"After the choosing period, where the exit share was not fitted, the mean net is "
            f"{_num(out['mean_net_bps'])} bps (95% CI {_num(out['ci_lower'])} to "
            f"{_num(out['ci_upper'])}).",
        ]
    lines += [
        "",
        "![Fixed-rule trade](fixed_rule_cumulative.png)",
        "",
        "## RQ4: is the effect larger in thinner markets?",
        "",
        "Effect size is the event median minus the control median, each in units of its own "
        "60-minute sigma.",
        "",
        "| Rank | Asset | Effect (sigma) | 95% CI | Effect (bps) | Events |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rq4.sort("rank").iter_rows(named=True):
        lines.append(
            f"| {row['rank']} | {row['symbol']} | {_num(row['effect_sigma'], 3)} "
            f"| {_num(row['ci_lower'], 3)} to {_num(row['ci_upper'], 3)} "
            f"| {_num(row['effect_bps'])} | {row['n_events']:,} |"
        )
    lines += [
        "",
        f"AVAX minus BTC: {_num(rq4_difference.get('estimate'), 3)} sigma, 95% CI "
        f"{_num(rq4_difference.get('ci_lower'), 3)} to {_num(rq4_difference.get('ci_upper'), 3)}.",
        "",
        "![Effect size by asset](rq4_effect_size.png)",
        "",
        "## Event table",
        "",
        "| Asset | Events |",
        "| --- | --- |",
    ]
    for row in per_asset.iter_rows(named=True):
        lines.append(f"| {row['symbol']} | {row['n_events']:,} |")
    lines += [
        "",
        "Counts are by level type, so an event that merges several level types is counted once "
        f"per type; `event_counts.csv` has the split. {n_unmatched:,} events found no matching "
        "control and are left out of the comparisons above.",
    ]
    if proxy is not None and proxy_summary is not None:
        lines += [
            "",
            "## Liquidation proxy validation",
            "",
            "Validated on the coin-margined perpetuals, because the archive has no USD-M "
            "liquidation snapshots. Spearman rank correlation between the proxy and the "
            "liquidated quantity per 5-minute window and side, on days that have a snapshot "
            "file.",
            "",
            "| Contract | Windows | With liquidations | rho, proxy | rho, peak z only | "
            "rho, OI drop only |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in proxy.iter_rows(named=True):
            lines.append(
                f"| {row['symbol']} | {row['n_windows']:,} | {row['windows_with_liquidations']:,} "
                f"| {_num(row['rho_proxy'], 3)} | {_num(row['rho_peak_z_only'], 3)} "
                f"| {_num(row['rho_oi_drop_only'], 3)} |"
            )
        uses = (
            "the proxy"
            if proxy_summary["h2_input"] == "proxy"
            else "the open-interest drop alone, and the write-up states that limitation"
        )
        lines += [
            "",
            f"Overall rho, weighted by windows: **{_num(proxy_summary['rho'], 3)}** against a "
            f"threshold of {proxy_summary['threshold']}. **H2 uses {uses}.** The last two "
            "columns are context only and were not used for the choice.",
        ]
    path = reports.report_dir(STAGE, root) / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path
