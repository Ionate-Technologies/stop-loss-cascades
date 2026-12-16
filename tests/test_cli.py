"""Wiring tests for the stage runner."""

import importlib.util
from pathlib import Path

import pytest
from typer.testing import CliRunner

from stop_loss_cascades import cli
from stop_loss_cascades.cli import app

runner = CliRunner()

STUB_COMMANDS = [
    "report",
]
BUILT_COMMANDS = ["download", "build-parquet", "build-manifest", "quality-report", "build-levels"]
BUILT_COMMANDS += ["detect-events", "validate-proxy", "event-study"]
BUILT_COMMANDS += ["backtest", "backtest-report"]
BUILT_COMMANDS += ["build-episodes", "cache-episodes", "predictability-report"]
BUILT_COMMANDS += ["tune-rl", "train-rl", "evaluate", "exploit-report"]
ALL_COMMANDS = [*BUILT_COMMANDS, *STUB_COMMANDS, "holdout"]


def test_help_lists_all_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in ALL_COMMANDS:
        assert name in result.output


@pytest.mark.parametrize("name", ALL_COMMANDS)
def test_command_help(name):
    result = runner.invoke(app, [name, "--help"])
    assert result.exit_code == 0


@pytest.mark.parametrize("name", STUB_COMMANDS)
def test_stub_raises_not_implemented(name):
    result = runner.invoke(app, [name])
    assert isinstance(result.exception, NotImplementedError)
    assert "TODO(Stage" in str(result.exception)


def test_holdout_requires_confirm_flag(monkeypatch):
    monkeypatch.setattr(cli, "git_tree_is_clean", lambda repo_root=None: True)
    result = runner.invoke(app, ["holdout"])
    assert result.exit_code == 1
    assert not isinstance(result.exception, NotImplementedError)


def test_holdout_refuses_dirty_tree(monkeypatch):
    monkeypatch.setattr(cli, "git_tree_is_clean", lambda repo_root=None: False)
    result = runner.invoke(app, ["holdout", "--confirm-frozen"])
    assert result.exit_code == 1
    assert not isinstance(result.exception, NotImplementedError)


def test_holdout_reaches_stub_when_guards_pass(monkeypatch):
    monkeypatch.setattr(cli, "git_tree_is_clean", lambda repo_root=None: True)
    result = runner.invoke(app, ["holdout", "--confirm-frozen"])
    assert isinstance(result.exception, NotImplementedError)
    assert "Stage 6" in str(result.exception)


def test_git_tree_is_clean_false_outside_repo(tmp_path):
    assert cli.git_tree_is_clean(tmp_path) is False


def test_script_exposes_same_app():
    path = Path(__file__).resolve().parents[1] / "scripts" / "slc.py"
    spec = importlib.util.spec_from_file_location("slc_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.app is app
