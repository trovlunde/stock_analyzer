"""Returns around significant S&P 500 moves, and the table that shows them."""

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import plotly.graph_objects as go
import pytest

# Importing the module runs the analysis once; keep it from opening browser tabs
_show, go.Figure.show = go.Figure.show, lambda self: None
import stock_analysis.research.sp500_analysis as sp500_mod  # noqa: E402

go.Figure.show = _show


def _prices(jumps: dict[int, float], n: int = 60) -> pd.DataFrame:
    """Close starts at 100 and changes only on the given row numbers."""
    returns = pd.Series(0.0, index=pd.bdate_range("2024-01-01", periods=n))
    for row, change in jumps.items():
        returns.iloc[row] = change
    return pd.DataFrame({"Close": 100 * (1 + returns).cumprod()})


def test_next_returns_start_at_the_close_of_the_move():
    prices = _prices({30: -0.05, 31: 0.02, 34: 0.01, 45: 0.02})
    moves = sp500_mod.significant_change_returns(prices)

    assert list(moves.index) == [prices.index[30]]
    move = moves.iloc[0]
    assert move["return"] == pytest.approx(-0.05)
    assert move["next_day_return"] == pytest.approx(0.02)
    assert move["next_week_return"] == pytest.approx(1.02 * 1.01 - 1)
    assert move["next_month_return"] == pytest.approx(1.02 * 1.01 * 1.02 - 1)


def test_prior_returns_end_at_the_close_before_the_move():
    # Row 25 is the first day of the prior week, row 9 of the prior month
    prices = _prices({8: 0.02, 9: 0.01, 24: 0.02, 25: 0.01, 29: 0.02, 30: -0.05})
    move = sp500_mod.significant_change_returns(prices).iloc[0]

    assert move["prior_day_return"] == pytest.approx(0.02)
    assert move["prior_week_return"] == pytest.approx(1.01 * 1.02 - 1)
    assert move["prior_month_return"] == pytest.approx(1.01 * 1.02 * 1.01 * 1.02 - 1)


def test_next_returns_are_missing_until_the_later_close_exists():
    moves = sp500_mod.significant_change_returns(_prices({57: 0.04}))

    assert moves["next_day_return"].notna().all()
    assert moves[["next_week_return", "next_month_return"]].isna().all(axis=None)


def test_table_has_next_columns_and_shows_missing_values_as_dashes(monkeypatch):
    shown = []
    monkeypatch.setattr(sp500_mod.go.Figure, "show", lambda self: shown.append(self))
    monkeypatch.setattr(sp500_mod.plt, "show", lambda: None)

    class Provider:
        def get_history(self, ticker, period="1y", start=None, end=None):
            return _prices({30: -0.05, 57: 0.04}).assign(Dividends=0.0, **{"Stock Splits": 0.0})

    sp500_mod.sp500_analysis(provider=Provider())

    table = next(figure.data[0] for figure in shown if figure.data[0].type == "table")
    header = list(table.header.values)
    assert header[-3:] == ["Next Day", "Next Week", "Next Month"]
    assert list(table.cells.values[header.index("Next Month")]) == ["0.00%", "—"]
    assert list(table.cells.values[header.index("Next Day")]) == ["0.00%", "0.00%"]
    assert len(table.cells.fill.color) == len(header)
