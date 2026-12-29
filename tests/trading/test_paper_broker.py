from datetime import date, datetime

import pandas as pd
import pytest
from sqlalchemy import update

from stock_analysis.storage.portfolio_store import PortfolioStore
from stock_analysis.storage.schema import create_engine_for_url, init_db, paper_orders
from stock_analysis.trading.broker import Broker
from stock_analysis.trading.cost_models import EquityCostModel
from stock_analysis.trading.decision import OrderIntent
from stock_analysis.trading.paper_broker import PaperBroker, open_price_for_date


def test_open_price_for_date():
    index = pd.to_datetime(["2024-06-03", "2024-06-04"])
    df = pd.DataFrame({"Open": [100.0, 101.0], "Close": [100.5, 101.5]}, index=index)
    assert open_price_for_date(df, date(2024, 6, 4)) == 101.0


@pytest.fixture
def broker_setup(tmp_path):
    engine = create_engine_for_url(f"sqlite:///{tmp_path / 'broker.db'}")
    init_db(engine)
    store = PortfolioStore(engine)
    state = store.get_or_create_portfolio("paper-us", 10_000)
    broker = PaperBroker(store, EquityCostModel())
    return broker, store, state


def test_fill_pending_buy_order(broker_setup):
    broker, store, state = broker_setup
    run_id = store.start_run(state.id, dry_run=False)
    store.create_pending_order(
        state.id, run_id, "AAPL", "BUY", 10, "test", fill_date=date(2024, 6, 3)
    )

    index = pd.to_datetime(["2024-06-03"])
    price_data = {
        "AAPL": pd.DataFrame({"Open": [100.0], "Close": [101.0]}, index=index),
    }
    fills = broker.sync_fills(
        state, price_data, session_date=date(2024, 6, 3), dry_run=False
    )
    assert len(fills) == 1
    assert state.cash < 10_000
    assert len(state.positions) == 1


def test_second_fill_into_held_ticker_averages_correctly_in_the_db(broker_setup):
    """A second BUY fill into an already-held ticker must accumulate shares/avg_cost
    in the DB, not overwrite them with just the incremental fill — regression test
    for a bug where upsert_position was passed the per-fill values instead of the
    post-fill totals apply_fill_to_state already computed in memory."""
    broker, store, state = broker_setup
    run_id = store.start_run(state.id, dry_run=False)
    store.create_pending_order(
        state.id, run_id, "AAPL", "BUY", 10, "first", fill_date=date(2024, 6, 3)
    )
    price_data = {
        "AAPL": pd.DataFrame(
            {"Open": [100.0], "Close": [100.0]}, index=pd.to_datetime(["2024-06-03"])
        ),
    }
    broker.sync_fills(state, price_data, session_date=date(2024, 6, 3), dry_run=False)

    store.create_pending_order(
        state.id, run_id, "AAPL", "BUY", 10, "second", fill_date=date(2024, 6, 4)
    )
    price_data = {
        "AAPL": pd.DataFrame(
            {"Open": [120.0], "Close": [120.0]}, index=pd.to_datetime(["2024-06-04"])
        ),
    }
    broker.sync_fills(state, price_data, session_date=date(2024, 6, 4), dry_run=False)

    reloaded = store.get_portfolio_by_name("paper-us")
    assert len(reloaded.positions) == 1
    assert reloaded.positions[0].shares == 20
    assert reloaded.positions[0].avg_cost == pytest.approx(110.0)


def test_partial_sell_keeps_the_rest_of_the_position_in_the_db(broker_setup):
    """A rebalancing trim sells part of a holding; the remainder must survive in the
    DB (a SELL used to remove the whole position whatever its size)."""
    broker, store, state = broker_setup
    run_id = store.start_run(state.id, dry_run=False)

    def bar(day, price):
        return {
            "AAPL": pd.DataFrame(
                {"Open": [price], "Close": [price]}, index=pd.to_datetime([day])
            )
        }

    store.create_pending_order(
        state.id, run_id, "AAPL", "BUY", 10, "entry", fill_date=date(2024, 6, 3)
    )
    broker.sync_fills(state, bar("2024-06-03", 100.0), session_date=date(2024, 6, 3), dry_run=False)
    store.create_pending_order(
        state.id, run_id, "AAPL", "SELL", 4, "rebalance", fill_date=date(2024, 6, 4)
    )
    broker.sync_fills(state, bar("2024-06-04", 150.0), session_date=date(2024, 6, 4), dry_run=False)

    reloaded = store.get_portfolio_by_name("paper-us")
    assert [(p.ticker, p.shares, p.avg_cost) for p in reloaded.positions] == [("AAPL", 6, 100.0)]
    assert reloaded.cash == pytest.approx(state.cash)

    store.create_pending_order(
        state.id, run_id, "AAPL", "SELL", 6, "exit", fill_date=date(2024, 6, 5)
    )
    broker.sync_fills(state, bar("2024-06-05", 150.0), session_date=date(2024, 6, 5), dry_run=False)

    assert store.get_portfolio_by_name("paper-us").positions == []


def test_paper_broker_satisfies_broker_protocol(broker_setup):
    broker, _store, _state = broker_setup
    assert isinstance(broker, Broker)


def test_submit_order_requires_fill_date(broker_setup):
    broker, store, state = broker_setup
    run_id = store.start_run(state.id, dry_run=False)
    intent = OrderIntent(ticker="AAPL", side="BUY", shares=1, reason="test")

    with pytest.raises(ValueError, match="fill_date"):
        broker.submit_order(state, run_id, intent, dry_run=False)


def test_submit_order_queues_and_dry_run_is_a_no_op(broker_setup):
    broker, store, state = broker_setup
    run_id = store.start_run(state.id, dry_run=False)
    intent = OrderIntent(ticker="AAPL", side="BUY", shares=1, reason="test")

    assert broker.submit_order(state, run_id, intent, dry_run=True, fill_date=date(2024, 6, 3)) is None
    assert store.get_pending_orders(state.id) == []

    order_id = broker.submit_order(
        state, run_id, intent, dry_run=False, fill_date=date(2024, 6, 3)
    )
    assert order_id is not None
    assert len(store.get_pending_orders(state.id)) == 1


def test_get_account_snapshot_reflects_local_state(broker_setup):
    broker, store, state = broker_setup
    snapshot = broker.get_account_snapshot(state)
    assert snapshot.source == "local"
    assert snapshot.cash == state.cash
    assert snapshot.positions == {}


def test_cancel_order_cancels_a_pending_order(broker_setup):
    broker, store, state = broker_setup
    run_id = store.start_run(state.id, dry_run=False)
    order_id = store.create_pending_order(
        state.id, run_id, "AAPL", "BUY", 10, "test", fill_date=date(2024, 6, 3)
    )

    assert broker.cancel_order(str(order_id)) is True
    assert store.get_pending_orders(state.id) == []


def test_cancel_order_returns_false_for_unknown_order(broker_setup):
    broker, _store, _state = broker_setup
    assert broker.cancel_order("999999") is False


def _bars(dates, *, close=100.0, dividends=None, splits=None):
    index = pd.to_datetime(dates)
    return pd.DataFrame(
        {
            "Open": close,
            "Close": close,
            "Dividends": dividends or [0.0] * len(dates),
            "Stock Splits": splits or [0.0] * len(dates),
        },
        index=index,
    )


def _hold(store, state, shares=10, avg_cost=100.0, opened=datetime(2024, 6, 3, 21)):
    store.upsert_position(state.id, "AAPL", shares, avg_cost, opened_at=opened)
    return store.get_portfolio_by_name("paper-us")


def _sync(broker, state, df, session_date, dry_run=False):
    return broker.sync_corporate_actions(
        state, {"AAPL": df}, session_date=session_date, dry_run=dry_run
    )


def test_dividend_is_credited_once(broker_setup):
    broker, store, state = broker_setup
    state = _hold(store, state)
    df = _bars(["2024-06-03", "2024-06-04"], dividends=[9.0, 0.5])

    (action,) = _sync(broker, state, df, date(2024, 6, 4))

    # The 9.0 went ex on the day the position was opened, so it is not earned
    assert (action.kind, action.ex_date, action.amount) == ("DIVIDEND", date(2024, 6, 4), 5.0)
    assert state.cash == 10_005.0
    reloaded = store.get_portfolio_by_name("paper-us")
    assert reloaded.cash == 10_005.0
    assert _sync(broker, reloaded, df, date(2024, 6, 4)) == []
    assert store.get_portfolio_by_name("paper-us").cash == 10_005.0


def test_future_and_unheld_dividends_are_ignored(broker_setup):
    broker, store, state = broker_setup
    df = _bars(["2024-06-04", "2024-06-05"], dividends=[0.5, 0.5])
    assert _sync(broker, state, df, date(2024, 6, 5)) == []
    state = _hold(store, state)
    assert len(_sync(broker, state, df, date(2024, 6, 4))) == 1


def test_split_restates_position_and_older_pending_orders(broker_setup):
    broker, store, state = broker_setup
    state = _hold(store, state)
    run_id = store.start_run(state.id, dry_run=False)
    ids = [
        store.create_pending_order(
            state.id, run_id, "AAPL", "SELL", shares, "test", fill_date=date(2024, 6, 4)
        )
        for shares in (4, 40)
    ]
    with store.engine.begin() as conn:
        for order_id, created in zip(ids, (datetime(2024, 6, 3, 21), datetime(2024, 6, 4, 21))):
            conn.execute(
                update(paper_orders).where(paper_orders.c.id == order_id).values(created_at=created)
            )
    df = _bars(["2024-06-03", "2024-06-04"], close=10.0, splits=[0.0, 10.0])

    (action,) = _sync(broker, state, df, date(2024, 6, 4))
    assert _sync(broker, state, df, date(2024, 6, 4)) == []

    assert action.shares == 100
    for current in (state, store.get_portfolio_by_name("paper-us")):
        assert [(p.shares, p.avg_cost) for p in current.positions] == [(100, 10.0)]
        assert current.cash == 10_000
    # The second order was queued on the split day, so it already counts new shares
    assert [o.shares for o in store.get_pending_orders(state.id)] == [40, 40]


def test_split_is_applied_before_an_earlier_restated_dividend(broker_setup):
    broker, store, state = broker_setup
    state = _hold(store, state)
    # $5 per old share, which Yahoo restates to $0.50 after the 10-for-1 split
    df = _bars(["2024-06-04", "2024-06-05"], dividends=[0.5, 0.0], splits=[0.0, 10.0])
    _sync(broker, state, df, date(2024, 6, 5))
    assert state.cash == 10_050.0


def test_split_adjusts_a_pending_buy_without_a_position(broker_setup):
    broker, store, state = broker_setup
    run_id = store.start_run(state.id, dry_run=False)
    order_id = store.create_pending_order(
        state.id, run_id, "AAPL", "BUY", 3, "test", fill_date=date(2024, 6, 4)
    )
    with store.engine.begin() as conn:
        conn.execute(
            update(paper_orders)
            .where(paper_orders.c.id == order_id)
            .values(created_at=datetime(2024, 6, 3, 21))
        )
    df = _bars(["2024-06-04"], close=10.0, splits=[10.0])
    _sync(broker, state, df, date(2024, 6, 4))
    broker.sync_fills(state, {"AAPL": df}, date(2024, 6, 4), dry_run=False)
    assert store.get_portfolio_by_name("paper-us").positions[0].shares == 30


def test_dry_run_corporate_actions_do_not_touch_the_database(broker_setup):
    broker, store, state = broker_setup
    state = _hold(store, state)
    df = _bars(["2024-06-04"], dividends=[0.5], splits=[2.0])
    assert len(_sync(broker, state, df, date(2024, 6, 4), dry_run=True)) == 2
    assert (state.cash, state.positions[0].shares) == (10_010.0, 20)
    reloaded = store.get_portfolio_by_name("paper-us")
    assert (reloaded.cash, reloaded.positions[0].shares) == (10_000, 10)
    assert store.get_applied_corporate_actions(state.id) == set()
