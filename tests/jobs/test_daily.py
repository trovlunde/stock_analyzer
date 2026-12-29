from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest
from sqlalchemy import select, update

from stock_analysis.jobs import daily
from stock_analysis.storage.portfolio_store import PortfolioState, PortfolioStore, Position
from stock_analysis.storage.schema import create_engine_for_url, init_db, paper_runs, paper_signals
from stock_analysis.trading.broker import AccountSnapshot
from stock_analysis.trading.paper_broker import PaperBroker
from stock_analysis.trading.signals import (
    SignalResult,
    register_signal_strategy,
    unregister_signal_strategy,
)


def _backdate_run_started_at(engine, run_id: int, hours_ago: float) -> None:
    started_at = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    with engine.begin() as conn:
        conn.execute(update(paper_runs).where(paper_runs.c.id == run_id).values(started_at=started_at))

CONFIG_TEMPLATE = """
portfolio:
  name: test-portfolio
  enabled: true
  initial_cash: 10000
  max_positions: 10
  position_size_pct: 0.10
  long_only: true

schedule:
  timezone: America/New_York
  run_after_close: true

costs:
  model: equity
  commission_per_trade: 1.00
  slippage_pct: 0.0005

defaults:
  strategy: {strategy}
  ma_short: 20
  ma_long: 50

positions:
{positions}
"""


class _FakeProvider:
    def __init__(self, frames: dict[str, pd.DataFrame]):
        self._frames = frames

    def get_history(self, ticker, period="1y", start=None, end=None):
        return self._frames.get(ticker, pd.DataFrame())

    def get_financials(self, ticker):
        return pd.DataFrame()

    def get_earnings(self, ticker):
        return pd.DataFrame()


class _HoldStrategy:
    def evaluate(self, df, ticker, params):
        return SignalResult(action="HOLD", reason="test hold", metadata={})


class _BuyStrategy:
    def evaluate(self, df, ticker, params):
        return SignalResult(action="BUY", reason="test buy", metadata={})


class _RaisingStrategy:
    def evaluate(self, df, ticker, params):
        raise RuntimeError("boom")


class _SellStrategy:
    def evaluate(self, df, ticker, params):
        return SignalResult(action="SELL", reason="test sell", metadata={})


class _FakeLiveBroker:
    """A minimal Broker stand-in for exercising daily.py's live-mode orchestration
    (notional ceilings, read-only first-run, reconciliation-driven confirmation)
    without going anywhere near the real AlpacaBroker/alpaca-py SDK."""

    def __init__(self, *, live=True, read_only=False, snapshot=None):
        self.live = live
        self.read_only = read_only
        self.snapshot = snapshot or AccountSnapshot(cash=10_000.0, positions={}, source="alpaca")
        self.submitted_orders: list = []

    def submit_order(self, state, run_id, intent, *, dry_run, fill_date=None):
        if dry_run or self.read_only:
            return None
        self.submitted_orders.append(intent)
        return f"order-{len(self.submitted_orders)}"

    def sync_fills(self, state, price_data, session_date, *, dry_run):
        return []

    def get_account_snapshot(self, state):
        return self.snapshot

    def cancel_order(self, order_id):
        return True


def _ohlcv(n=5, price=100.0):
    index = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": [price] * n,
            "High": [price * 1.01] * n,
            "Low": [price * 0.99] * n,
            "Close": [price] * n,
            "Volume": [1_000_000] * n,
        },
        index=index,
    )


@pytest.fixture
def engine(tmp_path):
    engine = create_engine_for_url(f"sqlite:///{tmp_path / 'test.db'}")
    init_db(engine)
    return engine


@pytest.fixture
def write_config(tmp_path):
    def _write(strategy="hold_test", tickers=("AAPL",)):
        positions = "\n".join(f"  - ticker: {t}" for t in tickers)
        config_path = tmp_path / "portfolio.yaml"
        config_path.write_text(
            CONFIG_TEMPLATE.format(strategy=strategy, positions=positions),
            encoding="utf-8",
        )
        return str(config_path)

    return _write


@pytest.fixture(autouse=True)
def _register_test_strategies():
    register_signal_strategy("hold_test", _HoldStrategy())
    register_signal_strategy("buy_test", _BuyStrategy())
    register_signal_strategy("raising_test", _RaisingStrategy())
    yield
    for name in ("hold_test", "buy_test", "raising_test"):
        unregister_signal_strategy(name)


@pytest.fixture(autouse=True)
def _always_trading_day(monkeypatch):
    monkeypatch.setattr(daily, "is_trading_day", lambda d: True)
    monkeypatch.setattr(daily, "next_trading_day_after", lambda d: date(2024, 1, 2))


def test_run_daily_skips_on_non_trading_day(monkeypatch, write_config, engine, tmp_path):
    monkeypatch.setattr(daily, "is_trading_day", lambda d: False)
    monkeypatch.chdir(tmp_path)
    config_path = write_config()

    result = daily.run_daily(
        config_path, provider=_FakeProvider({}), engine=engine
    )

    assert result == 0
    report_path = tmp_path / "data" / "reports"
    files = list(report_path.glob("*.md"))
    assert len(files) == 1
    assert "NYSE closed" in files[0].read_text(encoding="utf-8")

    store = PortfolioStore(engine)
    assert store.get_portfolio_by_name("test-portfolio") is None


def test_run_daily_dry_run_does_not_mutate_state(write_config, engine, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    provider = _FakeProvider({"AAPL": _ohlcv()})

    result = daily.run_daily(config_path, dry_run=True, provider=provider, engine=engine)

    assert result == 0
    store = PortfolioStore(engine)
    assert store.get_portfolio_by_name("test-portfolio") is None


def test_run_daily_dry_run_reflects_already_tripped_kill_switch(
    write_config, engine, tmp_path, monkeypatch
):
    """A dry-run preview must show the same BUY-blocking an operator would see on a
    real run — and must not itself clear or alter the persisted trip."""
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 10_000)
    store.trip_kill_switch(state.id, "manually tripped for test")
    provider = _FakeProvider({"AAPL": _ohlcv()})

    result = daily.run_daily(config_path, dry_run=True, provider=provider, engine=engine)

    assert result == 0
    report_path = tmp_path / "data" / "reports" / (
        f"{daily._session_date().isoformat()}-test-portfolio.md"
    )
    content = report_path.read_text(encoding="utf-8")
    assert "kill switch" in content.lower()
    tripped_at, reason = store.get_kill_switch_state(state.id)
    assert tripped_at is not None
    assert reason == "manually tripped for test"


def test_run_daily_normal_run_queues_buy_order(write_config, engine, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    provider = _FakeProvider({"AAPL": _ohlcv()})

    result = daily.run_daily(config_path, provider=provider, engine=engine)

    assert result == 0
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")
    assert state is not None
    pending = store.get_pending_orders(state.id)
    assert len(pending) == 1
    assert pending[0].ticker == "AAPL"
    assert pending[0].side == "BUY"


def _pending_orders(engine):
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")
    return store.get_pending_orders(state.id)


def test_run_daily_buys_on_the_same_day_cannot_spend_the_same_cash_twice(
    engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "portfolio.yaml"
    config_path.write_text(
        CONFIG_TEMPLATE.format(
            strategy="buy_test", positions="  - ticker: AAPL\n  - ticker: MSFT\n"
        ).replace("position_size_pct: 0.10", "position_size_pct: 0.60"),
        encoding="utf-8",
    )
    provider = _FakeProvider({"AAPL": _ohlcv(), "MSFT": _ohlcv()})

    assert daily.run_daily(str(config_path), provider=provider, engine=engine) == 0

    # 10,000 cash at a price of 100: 60% for the first order; the second gets the
    # remaining 40% less the 1% of the portfolio kept back as a cash buffer
    assert [(o.ticker, o.shares) for o in _pending_orders(engine)] == [
        ("AAPL", 60),
        ("MSFT", 39),
    ]


def _regime_config(tmp_path):
    config_path = tmp_path / "portfolio.yaml"
    config_path.write_text(
        CONFIG_TEMPLATE.format(strategy="buy_test", positions="  - ticker: AAPL\n")
        + "\nregime_filter:\n  ticker: MKT\n  ma: 3\n",
        encoding="utf-8",
    )
    return str(config_path)


def test_run_daily_regime_filter_blocks_buys_while_market_is_below_its_average(
    engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    falling_market = _ohlcv()
    falling_market["Close"] = [100.0, 100.0, 100.0, 100.0, 90.0]
    provider = _FakeProvider({"AAPL": _ohlcv(), "MKT": falling_market})

    assert daily.run_daily(_regime_config(tmp_path), provider=provider, engine=engine) == 0

    assert _pending_orders(engine) == []
    report = next((tmp_path / "data" / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "MKT is below its 3-day average" in report


def test_run_daily_regime_filter_allows_buys_in_a_rising_market(
    engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    rising_market = _ohlcv()
    rising_market["Close"] = [100.0, 101.0, 102.0, 103.0, 104.0]
    provider = _FakeProvider({"AAPL": _ohlcv(), "MKT": rising_market})

    assert daily.run_daily(_regime_config(tmp_path), provider=provider, engine=engine) == 0

    assert [o.ticker for o in _pending_orders(engine)] == ["AAPL"]


def test_run_daily_regime_filter_without_market_data_does_not_block(
    engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    provider = _FakeProvider({"AAPL": _ohlcv()})  # nothing for MKT

    assert daily.run_daily(_regime_config(tmp_path), provider=provider, engine=engine) == 0

    assert [o.ticker for o in _pending_orders(engine)] == ["AAPL"]


def test_run_daily_missing_price_data_skips_ticker(write_config, engine, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test", tickers=("AAPL", "MSFT"))
    # MSFT has no data at all — provider returns an empty frame for it.
    provider = _FakeProvider({"AAPL": _ohlcv()})

    result = daily.run_daily(config_path, provider=provider, engine=engine)

    assert result == 0
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")
    pending = store.get_pending_orders(state.id)
    assert [o.ticker for o in pending] == ["AAPL"]


def test_run_daily_strategy_error_skips_only_that_ticker(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "portfolio.yaml"
    config_path.write_text(
        CONFIG_TEMPLATE.format(
            strategy="buy_test",
            positions="  - ticker: AAPL\n  - ticker: MSFT\n    strategy: raising_test\n",
        ),
        encoding="utf-8",
    )
    provider = _FakeProvider({"AAPL": _ohlcv(), "MSFT": _ohlcv()})

    result = daily.run_daily(str(config_path), provider=provider, engine=engine)

    assert result == 0
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")
    pending = store.get_pending_orders(state.id)
    assert [o.ticker for o in pending] == ["AAPL"]


def test_run_daily_broker_error_after_decision_skips_only_that_ticker(
    write_config, engine, tmp_path, monkeypatch
):
    """A failure after decide() (e.g. in broker.submit_order) must not abort other tickers
    or leave the run half-finished — the try/except around the per-ticker body must cover
    order submission too, not just signal evaluation."""
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "portfolio.yaml"
    config_path.write_text(
        CONFIG_TEMPLATE.format(
            strategy="buy_test",
            positions="  - ticker: AAPL\n  - ticker: MSFT\n",
        ),
        encoding="utf-8",
    )
    provider = _FakeProvider({"AAPL": _ohlcv(), "MSFT": _ohlcv()})

    original_submit_order = PaperBroker.submit_order

    def flaky_submit_order(self, state, run_id, intent, *, dry_run, fill_date=None):
        if intent.ticker == "MSFT":
            raise RuntimeError("broker boom")
        return original_submit_order(
            self, state, run_id, intent, dry_run=dry_run, fill_date=fill_date
        )

    monkeypatch.setattr(PaperBroker, "submit_order", flaky_submit_order)

    result = daily.run_daily(str(config_path), provider=provider, engine=engine)

    assert result == 0
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")
    assert state is not None
    # The run must have completed (not aborted) — the portfolio row exists and
    # the surviving ticker's order was still queued.
    pending = store.get_pending_orders(state.id)
    assert [o.ticker for o in pending] == ["AAPL"]


def test_run_daily_all_tickers_failed_sends_error_alert(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "portfolio.yaml"
    config_path.write_text(
        CONFIG_TEMPLATE.format(
            strategy="raising_test",
            positions="  - ticker: AAPL\n  - ticker: MSFT\n",
        ),
        encoding="utf-8",
    )
    provider = _FakeProvider({"AAPL": _ohlcv(), "MSFT": _ohlcv()})
    notifier = MagicMock()

    result = daily.run_daily(
        str(config_path), provider=provider, engine=engine, notifier=notifier
    )

    assert result == 0
    notifier.send_error_alert.assert_called_once()
    subject = notifier.send_error_alert.call_args[0][0]
    assert "all tickers failed" in subject.lower()


def test_run_daily_kill_switch_trips_on_daily_loss_and_blocks_buy(
    engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "portfolio.yaml"
    config_path.write_text(
        CONFIG_TEMPLATE.format(strategy="buy_test", positions="  - ticker: AAPL\n")
        + "\nrisk:\n  max_daily_loss_pct: 0.05\n",
        encoding="utf-8",
    )
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 10_000)
    seed_run = store.start_run(state.id, dry_run=False)
    store.finish_run(
        seed_run, "completed", {"session_date": "2024-01-01", "portfolio_value": 10_000}
    )
    store.update_cash(state.id, 9_000)  # simulate a 10% loss already realized

    provider = _FakeProvider({"AAPL": _ohlcv()})
    notifier = MagicMock()

    result = daily.run_daily(
        str(config_path), provider=provider, engine=engine, notifier=notifier
    )

    assert result == 0
    tripped_at, reason = store.get_kill_switch_state(state.id)
    assert tripped_at is not None
    assert "daily loss" in reason
    assert store.get_pending_orders(state.id) == []  # BUY signal fired but was blocked
    notifier.send_error_alert.assert_called_once()


def test_run_daily_respects_already_tripped_kill_switch_without_realerting(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 10_000)
    store.trip_kill_switch(state.id, "manually tripped for test")

    provider = _FakeProvider({"AAPL": _ohlcv()})
    notifier = MagicMock()

    result = daily.run_daily(
        str(config_path), provider=provider, engine=engine, notifier=notifier
    )

    assert result == 0
    assert store.get_pending_orders(state.id) == []
    notifier.send_error_alert.assert_not_called()
    _tripped_at, reason = store.get_kill_switch_state(state.id)
    assert reason == "manually tripped for test"


def test_run_daily_detects_unclean_shutdown_and_trips_kill_switch(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 10_000)
    stale_run_id = store.start_run(state.id, dry_run=False)  # simulates a crashed run
    _backdate_run_started_at(engine, stale_run_id, hours_ago=7)

    provider = _FakeProvider({"AAPL": _ohlcv()})
    notifier = MagicMock()

    result = daily.run_daily(
        str(config_path), provider=provider, engine=engine, notifier=notifier
    )

    assert result == 0
    assert store.get_running_run_ids(state.id) == []
    tripped_at, reason = store.get_kill_switch_state(state.id)
    assert tripped_at is not None
    assert "unclean shutdown" in reason
    assert store.get_pending_orders(state.id) == []
    notifier.send_error_alert.assert_called_once()


def test_run_daily_does_not_flag_a_recently_started_run_as_orphaned(
    write_config, engine, tmp_path, monkeypatch
):
    """A still-running row from moments ago (e.g. an overlapping deploy) must not be
    mistaken for a crash — only a run stale well beyond normal duration should trip."""
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 10_000)
    store.start_run(state.id, dry_run=False)  # started "just now" — not stale

    provider = _FakeProvider({"AAPL": _ohlcv()})
    notifier = MagicMock()

    result = daily.run_daily(
        str(config_path), provider=provider, engine=engine, notifier=notifier
    )

    assert result == 0
    tripped_at, _reason = store.get_kill_switch_state(state.id)
    assert tripped_at is None
    notifier.send_error_alert.assert_not_called()


class _RaisingProvider(_FakeProvider):
    def get_history(self, ticker, period="1y", start=None, end=None):
        raise ConnectionError("yahoo down")


def _run_statuses(engine) -> list[str]:
    with engine.connect() as conn:
        return [row[0] for row in conn.execute(select(paper_runs.c.status).order_by(paper_runs.c.id))]


def test_run_daily_marks_run_failed_on_exception_and_reraises(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")

    with pytest.raises(ConnectionError):
        daily.run_daily(
            str(config_path), provider=_RaisingProvider({}), engine=engine, notifier=MagicMock()
        )

    assert _run_statuses(engine) == ["failed"]


def test_run_daily_failed_run_does_not_trip_kill_switch_on_next_run(
    write_config, engine, tmp_path, monkeypatch
):
    """A handled failure (e.g. a data-provider outage) is not a crash — the next run
    must not treat it as an unclean shutdown."""
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    with pytest.raises(ConnectionError):
        daily.run_daily(
            str(config_path), provider=_RaisingProvider({}), engine=engine, notifier=MagicMock()
        )
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")
    with engine.connect() as conn:
        failed_run_id = conn.execute(select(paper_runs.c.id)).scalar_one()
    _backdate_run_started_at(engine, failed_run_id, hours_ago=7)

    notifier = MagicMock()
    result = daily.run_daily(
        str(config_path), provider=_FakeProvider({"AAPL": _ohlcv()}), engine=engine, notifier=notifier
    )

    assert result == 0
    tripped_at, _reason = store.get_kill_switch_state(state.id)
    assert tripped_at is None
    notifier.send_error_alert.assert_not_called()
    assert _run_statuses(engine) == ["failed", "completed"]


def test_run_daily_failed_run_breaks_clean_run_streak(write_config, engine, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="hold_test")
    daily.run_daily(
        str(config_path), provider=_FakeProvider({"AAPL": _ohlcv()}), engine=engine, notifier=MagicMock()
    )
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")
    assert store.count_consecutive_completed_runs(state.id) == 1

    with pytest.raises(ConnectionError):
        daily.run_daily(
            str(config_path), provider=_RaisingProvider({}), engine=engine, notifier=MagicMock()
        )

    assert store.count_consecutive_completed_runs(state.id) == 0


def _signals_for_run(engine, run_id: int) -> list[tuple[str, str]]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(paper_signals.c.reason).where(paper_signals.c.run_id == run_id)
        ).all()
    return [row[0] for row in rows]


def test_run_daily_multi_strategy_records_each_signal_and_the_combined_result(
    tmp_path, engine, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "portfolio.yaml"
    config_path.write_text(
        CONFIG_TEMPLATE.format(
            strategy="buy_test",  # unused — position below overrides with `strategies`
            positions="  - ticker: AAPL\n    strategies: [buy_test, hold_test]\n",
        ),
        encoding="utf-8",
    )
    provider = _FakeProvider({"AAPL": _ohlcv()})

    result = daily.run_daily(str(config_path), provider=provider, engine=engine)

    assert result == 0
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")

    reasons = _signals_for_run(engine, run_id=1)
    assert any(r.startswith("[buy_test]") for r in reasons)
    assert any(r.startswith("[hold_test]") for r in reasons)
    assert any(r.startswith("[combined:consensus]") for r in reasons)
    assert len(reasons) == 3

    # buy_test is the only actionable signal (hold_test abstains) -> consensus
    # passes it through, so the order still gets queued.
    pending = store.get_pending_orders(state.id)
    assert [o.ticker for o in pending] == ["AAPL"]


def test_run_daily_multi_strategy_conflict_blocks_the_order(tmp_path, engine, monkeypatch):
    register_signal_strategy("sell_test", _SellStrategy())
    try:
        monkeypatch.chdir(tmp_path)
        config_path = tmp_path / "portfolio.yaml"
        config_path.write_text(
            CONFIG_TEMPLATE.format(
                strategy="buy_test",
                positions="  - ticker: AAPL\n    strategies: [buy_test, sell_test]\n",
            ),
            encoding="utf-8",
        )
        provider = _FakeProvider({"AAPL": _ohlcv()})

        result = daily.run_daily(str(config_path), provider=provider, engine=engine)

        assert result == 0
        store = PortfolioStore(engine)
        state = store.get_portfolio_by_name("test-portfolio")
        assert store.get_pending_orders(state.id) == []

        reasons = _signals_for_run(engine, run_id=1)
        assert any("conflict" in r for r in reasons if r.startswith("[combined:"))
    finally:
        unregister_signal_strategy("sell_test")


def test_run_daily_multi_strategy_kill_switch_still_blocks_combined_buy(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "portfolio.yaml"
    config_path.write_text(
        CONFIG_TEMPLATE.format(
            strategy="buy_test",
            positions="  - ticker: AAPL\n    strategies: [buy_test, hold_test]\n",
        ),
        encoding="utf-8",
    )
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 10_000)
    store.trip_kill_switch(state.id, "manually tripped for test")

    provider = _FakeProvider({"AAPL": _ohlcv()})

    result = daily.run_daily(str(config_path), provider=provider, engine=engine)

    assert result == 0
    assert store.get_pending_orders(state.id) == []


def _fake_state():
    return PortfolioState(
        id=1,
        name="test-portfolio",
        cash=10_000.0,
        positions=[Position(ticker="AAPL", shares=5, avg_cost=100.0, opened_at=datetime.now(timezone.utc))],
    )


@pytest.fixture
def reconciliation_store(engine):
    store = PortfolioStore(engine)
    store.get_or_create_portfolio("test-portfolio", 10_000.0)
    return store


def test_check_broker_reconciliation_skips_local_source(reconciliation_store):
    broker = MagicMock()
    broker.get_account_snapshot.return_value = AccountSnapshot(
        cash=999.0, positions={}, source="local"
    )
    notifier = MagicMock()

    clean = daily._check_broker_reconciliation(broker, _fake_state(), reconciliation_store, notifier)

    assert clean is True
    notifier.send_error_alert.assert_not_called()


def test_check_broker_reconciliation_alerts_and_trips_on_cash_mismatch(reconciliation_store):
    broker = MagicMock()
    broker.get_account_snapshot.return_value = AccountSnapshot(
        cash=9_000.0, positions={"AAPL": 5}, source="alpaca"
    )
    notifier = MagicMock()

    clean = daily._check_broker_reconciliation(broker, _fake_state(), reconciliation_store, notifier)

    assert clean is False
    notifier.send_error_alert.assert_called_once()
    assert "cash" in notifier.send_error_alert.call_args[0][1]
    tripped_at, reason = reconciliation_store.get_kill_switch_state(1)
    assert tripped_at is not None
    assert "mismatch" in reason


def test_check_broker_reconciliation_alerts_on_position_mismatch(reconciliation_store):
    broker = MagicMock()
    broker.get_account_snapshot.return_value = AccountSnapshot(
        cash=10_000.0, positions={"AAPL": 999}, source="alpaca"
    )
    notifier = MagicMock()

    clean = daily._check_broker_reconciliation(broker, _fake_state(), reconciliation_store, notifier)

    assert clean is False
    notifier.send_error_alert.assert_called_once()
    assert "positions" in notifier.send_error_alert.call_args[0][1]


def test_check_broker_reconciliation_does_not_realert_once_already_tripped(reconciliation_store):
    broker = MagicMock()
    broker.get_account_snapshot.return_value = AccountSnapshot(
        cash=9_000.0, positions={"AAPL": 5}, source="alpaca"
    )
    notifier = MagicMock()

    daily._check_broker_reconciliation(broker, _fake_state(), reconciliation_store, notifier)
    notifier.reset_mock()
    clean = daily._check_broker_reconciliation(broker, _fake_state(), reconciliation_store, notifier)

    assert clean is False
    notifier.send_error_alert.assert_not_called()


def test_check_broker_reconciliation_silent_when_in_sync(reconciliation_store):
    broker = MagicMock()
    broker.get_account_snapshot.return_value = AccountSnapshot(
        cash=10_000.0, positions={"AAPL": 5}, source="alpaca"
    )
    notifier = MagicMock()

    clean = daily._check_broker_reconciliation(broker, _fake_state(), reconciliation_store, notifier)

    assert clean is True
    notifier.send_error_alert.assert_not_called()


def test_check_broker_reconciliation_tolerates_tiny_cash_rounding(reconciliation_store):
    broker = MagicMock()
    broker.get_account_snapshot.return_value = AccountSnapshot(
        cash=10_000.0001, positions={"AAPL": 5}, source="alpaca"
    )
    notifier = MagicMock()

    clean = daily._check_broker_reconciliation(broker, _fake_state(), reconciliation_store, notifier)

    assert clean is True
    notifier.send_error_alert.assert_not_called()


def test_check_broker_reconciliation_never_raises_on_snapshot_failure(reconciliation_store):
    broker = MagicMock()
    broker.get_account_snapshot.side_effect = RuntimeError("network error")
    notifier = MagicMock()

    clean = daily._check_broker_reconciliation(broker, _fake_state(), reconciliation_store, notifier)

    assert clean is False
    notifier.send_error_alert.assert_not_called()


def test_run_daily_read_only_live_broker_never_submits_and_marks_confirmed_when_clean(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    store = PortfolioStore(engine)
    provider = _FakeProvider({"AAPL": _ohlcv()})
    # A fresh portfolio (cash=10_000, no positions) matches the broker's default
    # snapshot exactly -> a clean reconciliation.
    broker = _FakeLiveBroker(live=True, read_only=True)

    result = daily.run_daily(config_path, provider=provider, engine=engine, broker=broker)

    assert result == 0
    assert broker.submitted_orders == []
    state = store.get_portfolio_by_name("test-portfolio")
    assert store.get_live_confirmed_at(state.id) is not None


def test_run_daily_read_only_live_broker_does_not_mark_confirmed_when_dirty(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="buy_test")
    store = PortfolioStore(engine)
    provider = _FakeProvider({"AAPL": _ohlcv()})
    broker = _FakeLiveBroker(
        live=True, read_only=True,
        snapshot=AccountSnapshot(cash=5.0, positions={}, source="alpaca"),
    )

    result = daily.run_daily(config_path, provider=provider, engine=engine, broker=broker)

    assert result == 0
    state = store.get_portfolio_by_name("test-portfolio")
    assert store.get_live_confirmed_at(state.id) is None
    tripped_at, _reason = store.get_kill_switch_state(state.id)
    assert tripped_at is not None


def test_run_daily_live_broker_blocks_order_exceeding_per_order_notional_ceiling(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PER_ORDER", "1")  # any real order exceeds $1
    config_path = write_config(strategy="buy_test")
    provider = _FakeProvider({"AAPL": _ohlcv()})
    broker = _FakeLiveBroker(
        live=True, read_only=False,
        snapshot=AccountSnapshot(cash=10_000.0, positions={}, source="alpaca"),
    )

    result = daily.run_daily(config_path, provider=provider, engine=engine, broker=broker)

    assert result == 0
    assert broker.submitted_orders == []


def test_run_daily_live_broker_blocks_order_exceeding_portfolio_notional_ceiling(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LIVE_MAX_NOTIONAL_PER_ORDER", raising=False)
    monkeypatch.setenv("LIVE_MAX_PORTFOLIO_NOTIONAL", "1")  # any real portfolio exceeds $1
    config_path = write_config(strategy="buy_test")
    provider = _FakeProvider({"AAPL": _ohlcv()})
    broker = _FakeLiveBroker(
        live=True, read_only=False,
        snapshot=AccountSnapshot(cash=10_000.0, positions={}, source="alpaca"),
    )

    result = daily.run_daily(config_path, provider=provider, engine=engine, broker=broker)

    assert result == 0
    assert broker.submitted_orders == []


def test_run_daily_live_broker_submits_when_within_ceilings(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PER_ORDER", "1000000")
    monkeypatch.setenv("LIVE_MAX_PORTFOLIO_NOTIONAL", "1000000")
    config_path = write_config(strategy="buy_test")
    provider = _FakeProvider({"AAPL": _ohlcv()})
    broker = _FakeLiveBroker(
        live=True, read_only=False,
        snapshot=AccountSnapshot(cash=10_000.0, positions={}, source="alpaca"),
    )

    result = daily.run_daily(config_path, provider=provider, engine=engine, broker=broker)

    assert result == 0
    assert len(broker.submitted_orders) == 1


def test_run_daily_live_portfolio_ceiling_counts_buys_queued_earlier_in_the_run(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LIVE_MAX_NOTIONAL_PER_ORDER", raising=False)
    # 10,000 portfolio, two 1,000 orders: the first fits under 11,500, both do not
    monkeypatch.setenv("LIVE_MAX_PORTFOLIO_NOTIONAL", "11500")
    config_path = write_config(strategy="buy_test", tickers=("AAPL", "MSFT"))
    provider = _FakeProvider({"AAPL": _ohlcv(), "MSFT": _ohlcv()})
    broker = _FakeLiveBroker(
        live=True, read_only=False,
        snapshot=AccountSnapshot(cash=10_000.0, positions={}, source="alpaca"),
    )

    result = daily.run_daily(config_path, provider=provider, engine=engine, broker=broker)

    assert result == 0
    assert [intent.ticker for intent in broker.submitted_orders] == ["AAPL"]


def test_run_daily_paper_broker_unaffected_by_live_notional_env_vars(
    write_config, engine, tmp_path, monkeypatch
):
    """A plain PaperBroker (no `.live` attribute) must never be gated by live-mode
    notional ceilings — those only apply when a broker explicitly opts in via
    `.live = True`."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIVE_MAX_NOTIONAL_PER_ORDER", "1")
    config_path = write_config(strategy="buy_test")
    provider = _FakeProvider({"AAPL": _ohlcv()})

    result = daily.run_daily(config_path, provider=provider, engine=engine)

    assert result == 0
    store = PortfolioStore(engine)
    state = store.get_portfolio_by_name("test-portfolio")
    assert len(store.get_pending_orders(state.id)) == 1


def _seed_completed_run(store, state, session_date, value):
    run_id = store.start_run(state.id, dry_run=False)
    store.finish_run(
        run_id, "completed", {"session_date": session_date, "portfolio_value": value}
    )


def test_run_daily_report_compares_portfolio_with_benchmark(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="hold_test")
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 10_000)
    _seed_completed_run(store, state, "2024-01-01", 8_000)
    spy = _ohlcv()
    spy["Close"] = [100.0, 101.0, 102.0, 103.0, 110.0]
    provider = _FakeProvider({"AAPL": _ohlcv(), "SPY": spy})

    assert daily.run_daily(config_path, provider=provider, engine=engine) == 0

    report = next((tmp_path / "data" / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "## Against buy & hold (SPY)" in report
    assert "- Since: 2024-01-01" in report
    assert "- Portfolio: +25.00%" in report  # 8,000 -> 10,000 cash
    assert "- SPY: +10.00%" in report
    assert "- Difference: +15.00 percentage points" in report
    # AAPL, the only ticker in the config, is flat
    assert "## Against buy & hold of its own universe (equal weight)" in report
    assert "- Tickers: 1 (AAPL)" in report
    assert "- Universe: +0.00%" in report
    assert "- Difference: +25.00 percentage points" in report


def test_run_daily_benchmark_failure_does_not_fail_the_run(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = write_config(strategy="hold_test")
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 10_000)
    _seed_completed_run(store, state, "2024-01-01", 8_000)

    class _BenchmarkOutage(_FakeProvider):
        def get_history(self, ticker, period="1y", start=None, end=None):
            if ticker == "SPY":
                raise RuntimeError("benchmark feed down")
            return super().get_history(ticker, period, start, end)

    provider = _BenchmarkOutage({"AAPL": _ohlcv()})

    assert daily.run_daily(config_path, provider=provider, engine=engine) == 0

    report = next((tmp_path / "data" / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "Against buy & hold (SPY)" not in report
    assert "own universe" in report  # AAPL still came through
    assert _run_statuses(engine) == ["completed", "completed"]


def test_run_daily_applies_split_and_dividend_without_tripping_the_kill_switch(
    write_config, engine, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(daily, "_session_date", lambda now=None: date(2024, 1, 5))
    config_path = write_config(strategy="hold_test", tickers=("AAPL", "GONE"))
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("test-portfolio", 1_000)
    store.upsert_position(state.id, "AAPL", 10, 1_000.0, opened_at=datetime(2024, 1, 2, 21))
    _seed_completed_run(store, state, "2024-01-04", 11_000)
    df = _ohlcv()  # $100 after the 10-for-1 split on the last bar
    df["Stock Splits"] = [0, 0, 0, 0, 10.0]
    df["Dividends"] = [0, 0, 0, 0, 0.5]
    provider = _FakeProvider({"AAPL": df})

    for _ in range(2):  # a second run the same day must not pay again
        assert daily.run_daily(config_path, provider=provider, engine=engine) == 0

    state = store.get_portfolio_by_name("test-portfolio")
    assert (state.cash, state.positions[0].shares) == (1_050.0, 100)
    assert store.get_equity_curve(state.id)[-1] == ("2024-01-05", 11_050.0)
    assert store.get_kill_switch_state(state.id) == (None, None)
    report = (tmp_path / "data/reports/2024-01-05-test-portfolio.md").read_text(encoding="utf-8")
    assert "- Left out, no price on the first date: GONE" in report
