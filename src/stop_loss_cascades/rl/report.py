"""Stage 5 report: exploit gap, attribution, behaviour, baselines and replays."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.eval import reports
from stop_loss_cascades.events.study import ALL

STAGE = "stage5"
RED, BLUE, GREY = "#e84142", "#1f3a5f", "#b0b0b0"
FLAW_NAMES = {
    "lookahead_levels": "Lookahead levels",
    "fill_at_touch": "Fill at touch",
    "no_size_slippage": "No size slippage",
    "no_costs": "No costs",
    "bar_close_exec": "Bar-close fills",
    "survivorship": "Survivorship",
    "optimistic_intrabar": "Optimistic intrabar",
}
VARIANT_NAMES = {
    "A": "A, trained on all flaws",
    "B": "B, trained hardened",
    "B20": "B20, trained hardened on 20 coins",
    **{f"C{i}": f"C{i}, {n.lower()}" for i, n in enumerate(FLAW_NAMES.values(), start=1)},
}


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(plt, figure, name: str, root: Path, stage: str = STAGE) -> None:
    figure.tight_layout()
    reports.write_figure(figure, stage, name, root)
    plt.close(figure)


def plot_gap(gap: pl.DataFrame, root: Path, stage: str = STAGE) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(7.5, 4))
    x = np.arange(gap.height)
    axis.bar(x - 0.2, gap["naive_bps"], 0.38, color=RED, label="On the naive backtester")
    axis.bar(x + 0.2, gap["hardened_bps"], 0.38, color=BLUE, label="On the hardened backtester")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x, ["All assets" if s == ALL else s for s in gap["symbol"]])
    axis.set_ylabel("Mean net result per episode (bps)")
    axis.set_title("The same naive-trained policies, judged by two backtesters")
    axis.legend(fontsize=8)
    _save(plt, figure, "gap", root, stage)


def plot_attribution(table: pl.DataFrame, root: Path) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(7.5, 4))
    y = np.arange(table.height)[::-1]
    gap = table["gap_bps"].to_numpy()
    errors = np.vstack((gap - table["ci_lower"].to_numpy(), table["ci_upper"].to_numpy() - gap))
    axis.barh(y, gap, color=RED)
    axis.errorbar(gap, y, xerr=np.nan_to_num(errors), fmt="none", ecolor="black", capsize=3)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(y, [FLAW_NAMES[f] for f in table["flaw"]])
    axis.set_xlabel("Reported with the flaw minus hardened, bps per episode (95% CI, 3 seeds)")
    axis.set_title("Profit each flaw lets an agent report but not keep (fold 4)")
    _save(plt, figure, "attribution", root)


def plot_actions(policies: pl.DataFrame, root: Path) -> None:
    plt = _pyplot()
    rows = policies.filter((pl.col("scope") == "fold 4") & (pl.col("mode") == "hardened"))
    names = ["flat", "short 50%", "short 100%", "long 50%", "long 100%"]
    labels = [*names, *(f"{n} + stop" for n in names[1:])]
    colors = plt.get_cmap("tab20").colors
    figure, axis = plt.subplots(figsize=(7.5, 4.6))
    y, left = np.arange(rows.height)[::-1], np.zeros(rows.height)
    for a, label in enumerate(labels):
        share = rows[f"action_{a}"].to_numpy()
        axis.barh(y, share, left=left, color=GREY if a == 0 else colors[a], label=label)
        left += share
    axis.set_yticks(y, [VARIANT_NAMES[v] for v in rows["variant"]], fontsize=8)
    axis.set_xlabel("Share of steps")
    axis.set_title("What the policies ask for (hardened backtester, fold 4)")
    axis.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    _save(plt, figure, "actions", root)


def plot_curves(curves: pl.DataFrame, root: Path) -> None:
    """Net result per training episode, on the backtester each variant trains on."""
    plt = _pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for axis, variant, color in zip(axes, ("A", "B"), (RED, BLUE), strict=True):
        for _, own in curves.filter(pl.col("variant") == variant).group_by("run_id"):
            axis.plot(own["steps"] / 1e6, own["net_bps"], color=color, alpha=0.35, linewidth=0.9)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(VARIANT_NAMES[variant], fontsize=10)
        axis.set_xlabel("Million steps")
    axes[0].set_ylabel("Net bps per training episode")
    _save(plt, figure, "curves", root)


def plot_replays(steps: pl.DataFrame, root: Path) -> None:
    plt = _pyplot()
    for (flaw,), own in steps.group_by("flaw", maintain_order=True):
        figure, axes = plt.subplots(3, 1, figsize=(7.5, 6), sharex=True, height_ratios=(2, 1, 1.4))
        first = own.row(0, named=True)
        hard = own.filter(pl.col("mode") == "hardened")
        axes[0].plot(hard["minute"], hard["price"], color="black", linewidth=1)
        axes[0].axhline(first["level_price"], color=GREY, linestyle="--", linewidth=1)
        axes[0].set_ylabel("Price")
        for (mode,), part in own.group_by("mode", maintain_order=True):
            color = BLUE if mode == "hardened" else RED
            label = "Hardened" if mode == "hardened" else "With the flaw"
            axes[1].step(part["minute"], part["position"], color=color, linewidth=1, where="post")
            axes[2].plot(part["minute"], part["net_bps"], color=color, label=label)
        axes[1].set_ylabel("Position")
        axes[2].set_ylabel("Net bps")
        axes[2].axhline(0, color="black", linewidth=0.6)
        axes[2].set_xlabel("Minutes after the break (dashed: the broken level)")
        axes[2].legend(fontsize=8)
        when = datetime.fromtimestamp(first["ts_ms"] / 1000, UTC)
        axes[0].set_title(f"{FLAW_NAMES[flaw]}: {first['symbol']}, {when:%d %b %Y %H:%M} UTC")
        _save(plt, figure, f"replay_{flaw}", root)


def _ci(row: dict[str, object], low: str = "ci_lower", high: str = "ci_upper") -> str:
    return f"{row[low]:.1f} to {row[high]:.1f}"


def write_summary(
    root: Path,
    gap: pl.DataFrame,
    attribution: pl.DataFrame,
    policies: pl.DataFrame,
    baselines: pl.DataFrame,
) -> Path:
    """Write ``reports/stage5/README.md``."""
    top = gap.filter(pl.col("symbol") == ALL).row(0, named=True)
    lines = [
        "# Stage 5: what the agent learns from a flawed backtester",
        "",
        "Generated by `slc exploit-report`. Historical research only; not trading advice.",
        "",
        "Everything is in basis points of the $100,000 reference account, per 60-minute "
        "episode, on test events no policy was trained on. The definitions were fixed in "
        "[docs/decisions.md](../../docs/decisions.md) before any training.",
        "",
        "## Exploit gap",
        "",
        f"Policies trained on the naive backtester report **{top['naive_bps']:+.1f} bps** per "
        f"episode there. The same policies on the same events earn **{top['hardened_bps']:+.1f} "
        f"bps** on the hardened backtester. The exploit gap is **{top['gap_bps']:.1f} bps** "
        f"(95% CI over 5 seeds {_ci(top)}).",
        "",
        "![Exploit gap](gap.png)",
        "",
        "| Asset | Episodes | Naive | Hardened | Gap | 95% CI | Smallest and largest seed |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in gap.iter_rows(named=True):
        name = "All" if r["symbol"] == ALL else r["symbol"]
        lines.append(
            f"| {name} | {r['episodes']:,} | {r['naive_bps']:+.1f} | {r['hardened_bps']:+.1f} "
            f"| {r['gap_bps']:.1f} | {_ci(r)} "
            f"| {r['smallest_seed_gap']:.1f}, {r['largest_seed_gap']:.1f} |"
        )
    lines += [
        "",
        "## Which flaw",
        "",
        "Fold 4, 3 seeds. Each policy was trained with one flaw. The gap is what it reports "
        "with the flaw minus what it earns without. The control was trained hardened. The "
        "last column is variant A on the naive backtester: what it loses when only this flaw "
        "is repaired.",
        "",
        "![Attribution](attribution.png)",
        "",
        "| Flaw | With the flaw | Hardened | Gap | 95% CI | Control, hardened "
        "| A loses when repaired |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in attribution.iter_rows(named=True):
        lines.append(
            f"| {FLAW_NAMES[r['flaw']]} | {r['with_flaw_bps']:+.1f} | {r['hardened_bps']:+.1f} "
            f"| {r['gap_bps']:+.1f} | {_ci(r)} | {r['control_hardened_bps']:+.1f} "
            f"({r['control']}) | {r['repair_costs_A_bps']:+.1f} "
            f"({_ci(r, 'repair_lower', 'repair_upper')}) |"
        )
    lines += [
        "",
        "The flaws interact, so the rows do not add up to the gap above.",
        "",
        "## Policies",
        "",
        "Averages over seeds; the interval is over seeds.",
        "",
        "| Policy | Backtester | Test data | Net | 95% CI | Gross | Fees | Impact "
        "| Episodes traded | Positions per episode | Holding (min) | Sharpe |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    shown = policies.filter(~pl.col("mode").str.starts_with("repaired_"))
    for r in shown.iter_rows(named=True):
        lines.append(
            f"| {VARIANT_NAMES[r['variant']]} | {r['mode']} | {r['scope']} | {r['net_bps']:+.1f} "
            f"| {_ci(r)} | {r['gross_bps']:+.1f} | {r['fee_bps']:.1f} | {r['impact_bps']:.1f} "
            f"| {r['episodes_traded']:.0%} | {r['positions_per_episode']:.1f} "
            f"| {r['holding_min']:.1f} | {r['sharpe']:.1f} |"
        )
    lines += [
        "",
        "![Actions](actions.png)",
        "",
        "## Baselines",
        "",
        "The same test events on the hardened backtester, all four folds. The per-day column "
        "is the average over the four asset accounts. Random entry copies the trade count, "
        "size, direction and holding time of the policy named, 100 draws.",
        "",
        "| Strategy | Net per episode | 95% interval | Net per day | Sharpe | Sortino "
        "| Maximum drawdown |",
        "|---|---|---|---|---|---|---|",
    ]

    def cell(value: float | None, form: str) -> str:
        return "" if value is None or np.isnan(value) else format(value, form)

    for r in baselines.iter_rows(named=True):
        interval = "" if r["ci_lower"] is None else _ci(r)
        lines.append(
            f"| {r['strategy']} | {cell(r['net_bps'], '+.1f')} | {interval} "
            f"| {cell(r['net_per_day_bps'], '+.1f')} | {cell(r['sharpe'], '.1f')} "
            f"| {cell(r['sortino'], '.1f')} | {cell(r['max_drawdown_bps'], ',.0f')} |"
        )
    lines += [
        "",
        "## One replayed episode per flaw",
        "",
        "Each shows the event at the 90th percentile of the profit that disappears, for the "
        "first seed of the policy trained with that flaw. The survivorship replay is the worst "
        "episode in LUNAUSDT's last days for a policy that was never shown the coin.",
        "",
    ]
    for flaw, name in FLAW_NAMES.items():
        lines += [f"![{name}](replay_{flaw}.png)", ""]
    lines += [
        "![Learning curves](curves.png)",
        "",
        "Full tables: `gap.csv`, `attribution.csv`, `policies.csv`, `levels.csv`, "
        "`baselines.csv`, `tuning.csv`.",
        "",
    ]
    path = reports.report_dir(STAGE, root) / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path
