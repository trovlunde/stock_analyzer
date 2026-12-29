from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from stock_analysis.trading.corporate_actions import CorporateAction
from stock_analysis.trading.report import write_daily_report


def _base_kwargs(tmp_path: Path) -> dict:
    return dict(
        report_dir=tmp_path,
        session_date=date(2024, 6, 3),
        portfolio_name="paper-us",
        cash=5000.0,
        portfolio_value=10000.0,
        fills=[],
        decisions=[],
        dry_run=False,
    )


def test_write_daily_report_no_metrics_section(tmp_path):
    path = write_daily_report(**_base_kwargs(tmp_path))
    content = path.read_text(encoding="utf-8")
    assert "## Portfolio metrics" not in content


def test_write_daily_report_with_metrics(tmp_path):
    rolling = pd.Series([0.8, 0.9, 1.1, 1.2])
    metrics = {"calmar": 1.5, "sortino": 0.75, "rolling_sharpe": rolling}
    path = write_daily_report(**_base_kwargs(tmp_path), portfolio_metrics=metrics)
    content = path.read_text(encoding="utf-8")
    assert "## Portfolio metrics" in content
    assert "Calmar ratio: 1.5000" in content
    assert "Sortino ratio: 0.7500" in content
    assert "Rolling Sharpe (latest): 1.2000" in content


def test_write_daily_report_insufficient_history(tmp_path):
    metrics = {"calmar": None, "sortino": None, "rolling_sharpe": pd.Series(dtype=float)}
    path = write_daily_report(**_base_kwargs(tmp_path), portfolio_metrics=metrics)
    content = path.read_text(encoding="utf-8")
    assert "## Portfolio metrics" in content
    assert "Insufficient history" in content


def test_write_daily_report_partial_metrics(tmp_path):
    metrics = {"calmar": 0.5, "sortino": None, "rolling_sharpe": pd.Series(dtype=float)}
    path = write_daily_report(**_base_kwargs(tmp_path), portfolio_metrics=metrics)
    content = path.read_text(encoding="utf-8")
    assert "Calmar ratio: 0.5000" in content
    assert "Sortino ratio: N/A" in content
    assert "Rolling Sharpe (latest): N/A" in content


def test_write_daily_report_fills_signals_unchanged(tmp_path):
    path = write_daily_report(**_base_kwargs(tmp_path))
    content = path.read_text(encoding="utf-8")
    assert "## Fills" in content
    assert "## Signals & decisions" in content


def test_write_daily_report_shows_return_against_benchmark(tmp_path):
    comparison = {
        "benchmark": "SPY",
        "since": "2024-01-02",
        "portfolio_return": 0.031,
        "benchmark_return": 0.082,
        "excess_return": -0.051,
    }
    path = write_daily_report(**_base_kwargs(tmp_path), benchmark_comparison=comparison)
    content = path.read_text(encoding="utf-8")
    assert "## Against buy & hold (SPY)" in content
    assert "- Since: 2024-01-02" in content
    assert "- Portfolio: +3.10%" in content
    assert "- SPY: +8.20%" in content
    assert "- Difference: -5.10 percentage points" in content


def test_write_daily_report_without_benchmark_has_no_benchmark_section(tmp_path):
    path = write_daily_report(**_base_kwargs(tmp_path))
    assert "Against buy & hold" not in path.read_text(encoding="utf-8")


def test_write_daily_report_shows_return_against_its_own_universe(tmp_path):
    comparison = {
        "since": "2024-01-02",
        "tickers": ["QQQ", "SPY"],
        "portfolio_return": 0.031,
        "universe_return": 0.05,
        "excess_return": -0.019,
    }
    path = write_daily_report(**_base_kwargs(tmp_path), universe_comparison=comparison)
    content = path.read_text(encoding="utf-8")
    assert "## Against buy & hold of its own universe (equal weight)" in content
    assert "- Tickers: 2 (QQQ, SPY)" in content
    assert "- Universe: +5.00%" in content
    assert "- Difference: -1.90 percentage points" in content


def test_write_daily_report_keeps_one_file_per_portfolio(tmp_path):
    first = write_daily_report(**_base_kwargs(tmp_path))
    second = write_daily_report(**{**_base_kwargs(tmp_path), "portfolio_name": "etf/trend v2"})
    assert first.name == "2024-06-03-paper-us.md"
    assert second.name == "2024-06-03-etf-trend-v2.md"
    assert "`paper-us`" in first.read_text(encoding="utf-8")


def test_write_daily_report_lists_dividends_splits_and_missing_tickers(tmp_path):
    actions = [
        CorporateAction("TLT", "DIVIDEND", date(2024, 6, 3), 0.325, 100, 32.5),
        CorporateAction("NFLX", "SPLIT", date(2024, 6, 3), 10.0, 50),
    ]
    comparison = {
        "since": "2024-01-02",
        "tickers": ["SPY"],
        "missing": ["DBC", "GLD"],
        "portfolio_return": 0.0,
        "universe_return": 0.0,
        "excess_return": 0.0,
    }
    path = write_daily_report(
        **_base_kwargs(tmp_path), corporate_actions=actions, universe_comparison=comparison
    )
    content = path.read_text(encoding="utf-8")
    assert "- TLT: dividend $32.50 (100 shares x $0.325, ex-date 2024-06-03)" in content
    assert "- NFLX: split, 10 new shares per old share (2024-06-03), now 50 shares" in content
    assert "- Left out, no price on the first date: DBC, GLD" in content
