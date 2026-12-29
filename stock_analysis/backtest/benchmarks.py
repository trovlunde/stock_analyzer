"""Price loading, cash returns and buy-and-hold benchmarks for backtests."""

import pandas as pd

from stock_analysis.market_data import MarketDataProvider

# 13-week US Treasury bill, quoted as an annual yield in percent
CASH_YIELD_TICKER = "^IRX"
# A ticker missing only the newest few bars is late data, not a delisting
DATA_END_GRACE_SESSIONS = 5


def load_price_data(
    tickers: list[str], provider: MarketDataProvider, period: str = "10y"
) -> dict[str, pd.DataFrame]:
    """Fetch daily OHLCV per ticker with a tz-naive index; tickers without data are skipped."""
    data: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = provider.get_history(ticker, period=period)
        if df is None or df.empty:
            continue
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        data[ticker] = df
    return data


def data_end_dates(price_data: dict[str, pd.DataFrame]) -> dict[str, pd.Timestamp]:
    """Last bar of every ticker whose price history ends for good (delisted, acquired).

    A ticker counts as ended when at least `DATA_END_GRACE_SESSIONS` later sessions
    exist in the other tickers' data. Gaps in the middle of a history do not count.
    """
    calendar = pd.DatetimeIndex([])
    for df in price_data.values():
        calendar = calendar.union(df.index)
    ends = {}
    for ticker, df in price_data.items():
        last_bar = df["Close"].last_valid_index()
        if last_bar is None:
            continue
        later_sessions = len(calendar) - calendar.searchsorted(last_bar, side="right")
        if later_sessions >= DATA_END_GRACE_SESSIONS:
            ends[ticker] = last_bar
    return ends


def cash_returns_for(yields_pct: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """Return on cash from the previous session's close to each session.

    `yields_pct` is an annual yield in percent (`CASH_YIELD_TICKER`). The yield known
    at the previous session applies, for the calendar days in between; negative
    yields count as zero. The first session earns nothing.
    """
    yields = yields_pct.dropna().sort_index()
    known = yields.reindex(yields.index.union(sessions)).ffill().reindex(sessions)
    days = sessions.to_series().diff().dt.days
    return (known.shift(1).clip(lower=0) / 100 * days / 365).fillna(0.0)


def buy_and_hold_equity(
    price_data: dict[str, pd.DataFrame],
    sessions: pd.DatetimeIndex,
    initial_cash: float,
    *,
    cash_returns: pd.Series | None = None,
    delisting_return: float = 0.0,
) -> pd.Series:
    """Equal-weight buy-and-hold over `sessions`: bought at the first Close, never
    rebalanced, no costs. Tickers with no price on the first session are left out.

    A ticker whose data ends is paid out as in the backtest engine: its last Close
    times (1 + `delisting_return`), which then earns `cash_returns`."""
    closes = pd.DataFrame(
        {ticker: df["Close"] for ticker, df in price_data.items()}
    ).reindex(sessions).ffill()
    closes = closes.loc[:, closes.iloc[0].notna()]
    if closes.empty:
        raise ValueError("No ticker has a price on the first session")
    ends = data_end_dates(price_data)
    for ticker in closes.columns.intersection(list(ends)):
        after = sessions > ends[ticker]
        if not after.any():
            continue
        payout = closes[ticker].to_numpy()[after] * (1 + delisting_return)
        if cash_returns is not None:
            # The payout arrives on the first session after the last bar and earns
            # interest from the session after that
            earned = cash_returns.reindex(sessions).fillna(0.0)[after].copy()
            earned.iloc[0] = 0.0
            payout = payout * (1 + earned).cumprod().to_numpy()
        closes.loc[after, ticker] = payout
    return initial_cash * (closes / closes.iloc[0]).mean(axis=1)
