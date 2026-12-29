"""Holdings whose price data ends, and interest on idle cash."""

import pandas as pd
import pytest

from stock_analysis.backtest.benchmarks import (
    buy_and_hold_equity,
    cash_returns_for,
    data_end_dates,
)
from stock_analysis.backtest.engine import DATA_ENDED_REASON, run_backtest
from stock_analysis.backtest.metrics import excess_returns, performance_metrics
from stock_analysis.trading.config import PortfolioConfig, PortfolioSettings, PositionEntry
from stock_analysis.trading.risk import RiskConfig
from stock_analysis.trading.signals.base import SignalResult

DATES = pd.date_range("2024-01-01", periods=12, freq="B")


def _flat(price, n=len(DATES)):
    return pd.DataFrame({"Open": price, "Close": price}, index=DATES[:n], dtype=float)


def _settings(tickers, max_positions=10):
    return PortfolioSettings(
        portfolio=PortfolioConfig(
            name="bt",
            enabled=True,
            initial_cash=100_000,
            max_positions=max_positions,
            position_size_pct=0.10,
            long_only=True,
            stop_loss_pct=None,
        ),
        costs={"model": "equity", "commission_per_trade": 1.0, "slippage_pct": 0.0},
        defaults={"strategies": ["scripted"]},
        positions=[PositionEntry(ticker=ticker) for ticker in tickers],
        risk=RiskConfig(),
    )


class BuyFrom:
    """BUY each ticker on every session from the given one onwards."""

    def __init__(self, first_buy: dict):
        self.first_buy = first_buy

    def evaluate(self, df, ticker, params):
        first = self.first_buy.get(ticker)
        action = "BUY" if first is not None and df.index[-1] >= first else "HOLD"
        return SignalResult(action=action, reason=action)


def _run(tickers, price_data, first_buy, max_positions=10, **kwargs):
    strategy = BuyFrom(first_buy)
    return run_backtest(
        _settings(tickers, max_positions),
        price_data,
        resolve_strategy=lambda name: strategy,
        **kwargs,
    )


def test_holding_is_paid_out_on_the_session_after_its_last_bar():
    price_data = {"LIVE": _flat(50), "DEAD": _flat(100, 5)}

    result = _run(["DEAD", "LIVE"], price_data, {"DEAD": DATES[0]})

    buy, payout = result.trades
    assert buy.ticker == payout.ticker == "DEAD"
    assert payout.side == "SELL"
    assert payout.date == DATES[5].date()
    assert payout.price == 100
    assert payout.reason == DATA_ENDED_REASON
    assert payout.realized_pnl == pytest.approx(-1.0)  # commission only
    assert result.exposure.iloc[-1] == 0


def test_payout_frees_the_slot_for_another_ticker():
    price_data = {"LIVE": _flat(50), "DEAD": _flat(100, 5)}

    result = _run(
        ["DEAD", "LIVE"], price_data, {"DEAD": DATES[0], "LIVE": DATES[1]}, max_positions=1
    )

    assert [(t.ticker, t.side) for t in result.trades] == [
        ("DEAD", "BUY"), ("DEAD", "SELL"), ("LIVE", "BUY"),
    ]


def test_order_queued_on_the_last_bar_is_dropped_and_does_not_block_others():
    price_data = {"LIVE": _flat(50), "DEAD": _flat(100, 5)}

    result = _run(
        ["DEAD", "LIVE"], price_data, {"DEAD": DATES[4], "LIVE": DATES[5]}, max_positions=1
    )

    assert [(t.ticker, t.side) for t in result.trades] == [("LIVE", "BUY")]


def test_delisting_return_lowers_the_payout():
    price_data = {"LIVE": _flat(50), "DEAD": _flat(100, 5)}

    result = _run(["DEAD", "LIVE"], price_data, {"DEAD": DATES[0]}, delisting_return=-0.3)

    assert result.trades[-1].price == pytest.approx(70)
    assert result.equity.iloc[-1] == pytest.approx(100_000 - 100 * 30 - 2)


def test_delisting_return_outside_minus_one_to_zero_is_refused():
    with pytest.raises(ValueError, match="delisting_return"):
        _run(["LIVE"], {"LIVE": _flat(50)}, {}, delisting_return=0.3)


def test_missing_newest_bars_and_gaps_are_not_a_delisting():
    late = _flat(100, len(DATES) - 2)
    gap = _flat(100).drop(DATES[3:9])

    assert data_end_dates({"LIVE": _flat(50), "LATE": late, "GAP": gap}) == {}
    assert data_end_dates({"LIVE": _flat(50), "DEAD": _flat(100, 5)}) == {"DEAD": DATES[4]}


def test_cash_returns_use_the_previous_yield_for_the_days_in_between():
    sessions = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"])
    yields = pd.Series([3.65, 7.30, -0.10], index=sessions[:3])

    returns = cash_returns_for(yields, sessions)

    # Friday to Monday is three days at Friday's yield; a negative yield counts as zero
    assert returns.tolist() == pytest.approx([0.0, 0.0001, 3 * 0.0002, 0.0])


def test_idle_cash_earns_interest_and_invested_cash_does_not():
    rates = pd.Series(0.001, index=DATES)

    idle = _run(["LIVE"], {"LIVE": _flat(50)}, {}, cash_returns=rates)
    invested = _run(["LIVE"], {"LIVE": _flat(50)}, {"LIVE": DATES[0]}, cash_returns=rates)

    # Nothing on the first session: there is no earlier close to earn from
    assert idle.equity.iloc[0] == 100_000
    assert idle.equity.iloc[-1] == pytest.approx(100_000 * 1.001 ** (len(DATES) - 1))
    assert idle.interest_earned == pytest.approx(idle.equity.iloc[-1] - 100_000)
    assert 0 < invested.interest_earned < idle.interest_earned


def test_a_portfolio_of_cash_has_no_excess_return():
    rates = pd.Series(0.001, index=DATES)
    result = _run(["LIVE"], {"LIVE": _flat(50)}, {}, cash_returns=rates)

    assert excess_returns(result.equity, rates).abs().max() < 1e-12


def test_sharpe_and_sortino_are_measured_above_the_risk_free_rate():
    equity = pd.Series([100.0, 102, 101, 104, 103], index=DATES[:5])
    rates = pd.Series(0.001, index=DATES)

    plain = performance_metrics(equity)
    excess = performance_metrics(equity, rates)

    assert excess["sharpe"] < plain["sharpe"]
    assert excess["sortino"] < plain["sortino"]
    assert excess["cagr"] == plain["cagr"]
    assert excess["volatility"] == plain["volatility"]


def test_buy_and_hold_pays_out_ended_tickers_like_the_engine():
    price_data = {"LIVE": _flat(50), "DEAD": _flat(100, 5)}
    rates = pd.Series(0.001, index=DATES)

    equity = buy_and_hold_equity(
        price_data, DATES, 100_000, cash_returns=rates, delisting_return=-0.5
    )

    assert equity.iloc[4] == pytest.approx(100_000)
    assert equity.iloc[5] == pytest.approx(75_000)
    assert equity.iloc[-1] == pytest.approx(50_000 + 25_000 * 1.001 ** (len(DATES) - 6))
