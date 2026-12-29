from datetime import date

import pandas as pd

from stock_analysis.storage.portfolio_store import PortfolioStore, PortfolioState
from stock_analysis.trading.broker import AccountSnapshot
from stock_analysis.trading.corporate_actions import SPLIT, CorporateAction, actions_in_bars
from stock_analysis.trading.cost_models import CostModel
from stock_analysis.trading.decision import OrderIntent
from stock_analysis.trading.fills import FillResult, apply_fill_to_state, open_price_for_date

__all__ = ["PaperBroker", "FillResult", "apply_fill_to_state", "open_price_for_date"]


class PaperBroker:
    """Simulates fills at the next trading session's Open price — a backtest-safe
    shape for daily bars. See trading/broker.py for why a real broker can't share
    this exact shape."""

    def __init__(self, store: PortfolioStore, cost_model: CostModel):
        self.store = store
        self.cost_model = cost_model

    def sync_corporate_actions(
        self,
        state: PortfolioState,
        price_data: dict[str, pd.DataFrame],
        session_date: date,
        *,
        dry_run: bool,
    ) -> list[CorporateAction]:
        """Credit dividends and restate share counts for splits up to `session_date`.

        Call it before `sync_fills`: a share bought at the ex-date's Open does not
        earn that dividend and is already counted in post-split terms. A position
        qualifies for actions dated after the day it was opened, a pending order for
        splits after the day it was queued. Actions from missed runs, or that Yahoo
        reports late, are caught up with the share count held now. Dividends are
        gross of tax and credited on the ex-date rather than the payment date.

        A dry run changes only `state`, never the database, so the preview still
        shows pending orders with their share count from before a split.
        """
        applied = self.store.get_applied_corporate_actions(state.id)
        pending = self.store.get_pending_orders(state.id)
        actions: list[CorporateAction] = []

        for ticker, df in price_data.items():
            position = next((p for p in state.positions if p.ticker == ticker), None)
            orders = [o for o in pending if o.ticker == ticker and o.created_at is not None]
            since = [o.created_at.date() for o in orders]
            if position is not None:
                since.append(position.opened_at.date())
            if not since:
                continue

            for kind, ex_date, value in actions_in_bars(
                df, after=min(since), until=session_date
            ):
                if (ticker, kind, ex_date) in applied:
                    continue
                held = position is not None and position.opened_at.date() < ex_date

                if kind == SPLIT:
                    order_ids = [o.id for o in orders if o.created_at.date() < ex_date]
                    if not held and not order_ids:
                        continue
                    shares = position.shares * value if held else 0.0
                    if not dry_run:
                        self.store.apply_split(
                            state.id,
                            ticker,
                            ex_date,
                            value,
                            shares=shares,
                            adjust_position=held,
                            order_ids=order_ids,
                        )
                    if held:
                        position.shares = shares
                        position.avg_cost /= value
                    actions.append(CorporateAction(ticker, kind, ex_date, value, shares))
                elif held:
                    amount = value * position.shares
                    if not dry_run:
                        self.store.apply_dividend(
                            state.id, ticker, ex_date, value, position.shares
                        )
                    state.cash += amount
                    actions.append(
                        CorporateAction(ticker, kind, ex_date, value, position.shares, amount)
                    )

        return actions

    def sync_fills(
        self,
        state: PortfolioState,
        price_data: dict[str, pd.DataFrame],
        session_date: date,
        *,
        dry_run: bool,
    ) -> list[FillResult]:
        fills: list[FillResult] = []
        pending = self.store.get_pending_orders(state.id)

        for order in pending:
            if order.fill_date is not None and order.fill_date > session_date:
                continue

            df = price_data.get(order.ticker)
            if df is None:
                continue

            fill_price = open_price_for_date(df, session_date)
            if fill_price is None:
                continue

            notional = order.shares * fill_price
            costs = (
                self.cost_model.entry_cost(notional)
                if order.side == "BUY"
                else self.cost_model.exit_cost(notional)
            )

            if dry_run:
                fills.append(
                    FillResult(
                        order_id=order.id,
                        ticker=order.ticker,
                        side=order.side,
                        shares=order.shares,
                        fill_price=fill_price,
                        costs=costs,
                        notional=notional,
                    )
                )
                continue

            intent = OrderIntent(
                ticker=order.ticker,
                side=order.side,
                shares=order.shares,
                reason=order.signal_reason or "",
            )
            apply_fill_to_state(state, intent, fill_price, costs)
            self.store.fill_order(
                order.id, fill_price, costs.commission, costs.slippage
            )

            # Persist the post-fill totals apply_fill_to_state just computed
            # (correctly averaged across any prior fills, or what is left after a
            # partial sale), not just this fill's shares/price — upsert_position
            # overwrites, it doesn't add.
            position = next((p for p in state.positions if p.ticker == order.ticker), None)
            if position is not None:
                self.store.upsert_position(
                    state.id, order.ticker, position.shares, position.avg_cost
                )
            else:
                self.store.remove_position(state.id, order.ticker)

            self.store.update_cash(state.id, state.cash)
            fills.append(
                FillResult(
                    order_id=order.id,
                    ticker=order.ticker,
                    side=order.side,
                    shares=order.shares,
                    fill_price=fill_price,
                    costs=costs,
                    notional=notional,
                )
            )

        return fills

    def submit_order(
        self,
        state: PortfolioState,
        run_id: int,
        intent: OrderIntent,
        *,
        dry_run: bool,
        fill_date: date | None = None,
    ) -> str | None:
        if fill_date is None:
            raise ValueError("PaperBroker.submit_order requires fill_date")
        if dry_run:
            return None
        order_id = self.store.create_pending_order(
            portfolio_id=state.id,
            run_id=run_id,
            ticker=intent.ticker,
            side=intent.side,
            shares=intent.shares,
            signal_reason=intent.reason,
            fill_date=fill_date,
        )
        return str(order_id)

    def get_account_snapshot(self, state: PortfolioState) -> AccountSnapshot:
        return AccountSnapshot(
            cash=state.cash,
            positions={p.ticker: p.shares for p in state.positions},
            avg_costs={p.ticker: p.avg_cost for p in state.positions},
            source="local",
        )

    def cancel_order(self, order_id: str) -> bool:
        return self.store.cancel_pending_order(int(order_id))
