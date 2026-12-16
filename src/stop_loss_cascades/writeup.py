"""Headline table and figures of the write-up, from the committed reports (PRD Stage 7).

Nothing is computed here: every value is read from a CSV under ``reports/``, so the
write-up cannot drift from the results it describes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from stop_loss_cascades.eval import reports
from stop_loss_cascades.events.study import ALL
from stop_loss_cascades.rl.report import BLUE, GREY, RED

STAGE = "summary"


@dataclass(frozen=True)
class Headline:
    """One result in both periods, as (estimate, lower, upper)."""

    key: str
    text: str
    unit: str
    development: tuple[float, float, float]
    holdout: tuple[float, float, float]

    def cells(self) -> tuple[str, str]:
        """Both periods, formatted as the write-up prints them."""
        form, unit = ("+.1f", " bps") if self.unit == "bps" else (".3f", "")
        return tuple(
            f"{v:{form}}{unit} ({low:{form}} to {high:{form}})"
            for v, low, high in (self.development, self.holdout)
        )  # type: ignore[return-value]


def _row(root: Path, name: str, value: str, **where: object) -> tuple[float, float, float]:
    table = pl.read_csv(root / name, infer_schema_length=None)
    found = table.filter(*(pl.col(k) == v for k, v in where.items()))
    if found.height != 1:
        raise ValueError(f"{name}: {found.height} rows match {where}")
    row = found.row(0, named=True)
    return float(row[value]), float(row["ci_lower"]), float(row["ci_upper"])


def headlines(root: Path = reports.REPORTS_ROOT) -> list[Headline]:
    """The results the write-up leads with."""

    def split(name: str, value: str) -> list[tuple[float, float, float]]:
        path = f"robustness/{name}.csv"
        periods = ("development", "holdout")
        return [_row(root, path, value, period=p, split=ALL) for p in periods]

    def model(name: str) -> list[tuple[float, float, float]]:
        return [
            _row(root, "stage4/auc.csv", "auc", fold=0, model=name),
            _row(root, "holdout/rq2_auc.csv", "auc", model=name),
        ]

    def policy(variant: str, mode: str) -> list[tuple[float, float, float]]:
        where = {"variant": variant, "mode": mode}
        return [
            _row(root, "stage5/policies.csv", "net_bps", scope="all folds", **where),
            _row(root, "holdout/policies.csv", "net_bps", **where),
        ]

    h2 = {"measure": "oi_drop", "outcome": "sigma", "symbol": ALL}
    return [
        Headline(
            "effect", "Extra move after a break", "bps", *split("effect", "difference")
        ),
        Headline(
            "rule", "Fixed rule after costs, per trade", "bps", *split("fixed_rule", "mean_net_bps")
        ),
        Headline("auc", "Cascade or reversal: AUC", "auc", *model("lightgbm")),
        Headline("lead", "AUC lead over volatility and time", "auc", *model("lead")),
        Headline(
            "h2", "Correlation with the open-interest drop", "rho",
            *(_row(root, f, "spearman", **h2) for f in ("stage4/h2.csv", "holdout/h2.csv")),
        ),
        Headline("a_naive", "Naive-trained agent, naive backtester", "bps", *policy("A", "naive")),
        Headline(
            "a_hard", "Naive-trained agent, hardened backtester", "bps", *policy("A", "hardened")
        ),
        Headline("gap", "Exploit gap", "bps", *split("exploit_gap", "gap_bps")),
        Headline(
            "b_hard", "Hardened-trained agent, hardened backtester", "bps",
            *policy("B", "hardened"),
        ),
    ]  # fmt: skip


def markdown_table(rows: list[Headline]) -> str:
    """The headline table exactly as the write-up must show it."""
    lines = ["| Result (95% CI) | Development | Holdout |", "|---|---|---|"]
    for row in rows:
        development, holdout = row.cells()
        lines.append(f"| {row.text} | {development} | {holdout} |")
    return "\n".join(lines)


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_gap(rows: list[Headline], root: Path) -> Path:
    """Both agents in both periods, with intervals over seeds."""
    plt = _pyplot()
    by_key = {r.key: r for r in rows}
    shown = (
        ("a_naive", "Trained naive, tested naive", RED),
        ("a_hard", "Trained naive, tested hardened", BLUE),
        ("b_hard", "Trained hardened, tested hardened", GREY),
    )
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    for i, (key, label, color) in enumerate(shown):
        values = np.array([by_key[key].development, by_key[key].holdout])
        x = np.arange(2) + (i - 1) * 0.27
        errors = np.abs(values[:, 1:] - values[:, :1]).T
        bars = axis.bar(x, values[:, 0], 0.25, color=color, label=label, yerr=errors, capsize=3)
        axis.bar_label(bars, [f"{v:+.1f}" for v in values[:, 0]], padding=4, fontsize=8)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(
        [0, 1], ["Development\n(test folds, 2024 to May 2026)", "Holdout\n(Jun to Nov 2026)"]
    )
    axis.set_ylabel("Mean net result per episode (bps)")
    axis.set_ylim(-125, 25)
    axis.set_title("The profit exists only on the flawed backtester")
    axis.legend(fontsize=8, loc="lower center")
    figure.tight_layout()
    path = reports.write_figure(figure, STAGE, "gap", root)
    plt.close(figure)
    return path


def plot_costs(root: Path) -> Path:
    """What the fixed rule and the naive-trained agent earn before costs, and what they pay."""
    plt = _pyplot()
    rule = pl.read_csv(root / "stage3/scenarios.csv").filter(
        (pl.col("scenario") == "hardened") & (pl.col("symbol") == ALL)
    )
    agent = pl.read_csv(root / "stage5/policies.csv", infer_schema_length=None).filter(
        (pl.col("variant") == "A")
        & (pl.col("mode") == "hardened")
        & (pl.col("scope") == "all folds")
    )
    panels = (
        (
            "Fixed rule, per trade",
            [rule[f"mean_{c}"][0] for c in ("gross_bps", "fee_bps", "impact_bps", "net_bps")],
        ),
        (
            "Naive-trained agent, per episode",
            [agent[c][0] for c in ("gross_bps", "fee_bps", "impact_bps", "net_bps")],
        ),
    )
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for axis, (title, (gross, fees, impact, net)) in zip(axes, panels, strict=True):
        starts = [0, gross, gross - fees, 0]
        heights = [gross, -fees, -impact, net]
        bars = axis.bar(
            ["Before costs", "Fees", "Price impact", "After costs"], heights, bottom=starts,
            color=[BLUE, RED, RED, GREY],
        )  # fmt: skip
        axis.bar_label(bars, [f"{h:+.1f}" for h in heights], padding=3, fontsize=8)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(title, fontsize=10)
        axis.set_ylabel("bps of the account")
        axis.use_sticky_edges = False
        axis.margins(y=0.15)
        axis.tick_params(axis="x", labelsize=8)
    figure.suptitle(
        "The edge is smaller than the cost of trading it (hardened, development period)"
    )
    figure.tight_layout()
    path = reports.write_figure(figure, STAGE, "costs", root)
    plt.close(figure)
    return path


def build(root: Path = reports.REPORTS_ROOT) -> list[Path]:
    """Write ``reports/summary/``: the headline table (CSV and Markdown) and both figures."""
    rows = headlines(root)
    table = pl.DataFrame(
        [
            {"result": r.text, "unit": r.unit}
            | {
                f"{period}_{part}": value
                for period in ("development", "holdout")
                for part, value in zip(
                    ("estimate", "lower", "upper"), getattr(r, period), strict=True
                )
            }
            for r in rows
        ]
    )
    text = reports.report_dir(STAGE, root) / "headline.md"
    text.write_text(markdown_table(rows) + "\n", encoding="utf-8", newline="\n")
    return [
        reports.write_table(table, STAGE, "headline", root),
        text,
        plot_gap(rows, root),
        plot_costs(root),
    ]
