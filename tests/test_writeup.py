"""The write-up's numbers come from the committed results (PRD Stage 7)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from stop_loss_cascades import writeup

ROOT = Path(__file__).resolve().parents[1]
DOCS = ("docs/writeup.md", "docs/reproduce.md", "README.md")


def test_headline_table_matches_the_results() -> None:
    table = writeup.markdown_table(writeup.headlines(ROOT / "reports"))
    for page in ("docs/writeup.md", "README.md"):
        assert table in (ROOT / page).read_text(encoding="utf-8"), page
    assert table == (ROOT / "reports/summary/headline.md").read_text(encoding="utf-8").strip()


def test_summary_is_built_from_the_reports_alone(tmp_path) -> None:
    for name in ("robustness", "stage3", "stage4", "stage5", "holdout"):
        (tmp_path / name).mkdir()
        for path in (ROOT / "reports" / name).glob("*.csv"):
            (tmp_path / name / path.name).write_bytes(path.read_bytes())
    built = writeup.build(tmp_path)
    assert [p.name for p in built] == ["headline.csv", "headline.md", "gap.png", "costs.png"]
    assert all(p.stat().st_size > 0 for p in built)


@pytest.mark.parametrize("name", DOCS)
def test_local_links_and_figures_exist(name: str) -> None:
    page = ROOT / name
    for target in re.findall(r"\]\(([^)#]+)", page.read_text(encoding="utf-8")):
        if not target.startswith("http"):
            assert (page.parent / target).exists(), target


def test_the_write_up_carries_the_research_notice() -> None:
    text = (ROOT / "docs/writeup.md").read_text(encoding="utf-8")
    assert "Historical research only" in text and "no order-placement code" in text
    for question in ("RQ1", "RQ2", "RQ3", "RQ4"):
        assert f"| {question} |" in text
