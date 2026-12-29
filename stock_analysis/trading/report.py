import re
from datetime import date
from pathlib import Path

from stock_analysis.trading.corporate_actions import SPLIT, CorporateAction
from stock_analysis.trading.decision import DecisionResult
from stock_analysis.trading.fills import FillResult


def report_filename(session_date: date, portfolio_name: str) -> str:
    """One file per portfolio and session, so portfolios run on the same day do not
    overwrite each other's report."""
    slug = re.sub(r"[^\w-]+", "-", portfolio_name).strip("-") or "portfolio"
    return f"{session_date.isoformat()}-{slug}.md"


def write_daily_report(
    report_dir: Path,
    session_date: date,
    *,
    portfolio_name: str,
    cash: float,
    portfolio_value: float,
    fills: list[FillResult],
    decisions: list[tuple[str, DecisionResult]],
    dry_run: bool,
    skipped: str | None = None,
    portfolio_metrics: dict | None = None,
    benchmark_comparison: dict | None = None,
    universe_comparison: dict | None = None,
    corporate_actions: list[CorporateAction] | None = None,
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / report_filename(session_date, portfolio_name)

    lines = [
        f"# Paper trading report — {session_date.isoformat()}",
        "",
        f"- Portfolio: `{portfolio_name}`",
        f"- Mode: `{'dry-run' if dry_run else 'paper'}`",
        f"- Cash: `${cash:,.2f}`",
        f"- Portfolio value: `${portfolio_value:,.2f}`",
        "",
    ]

    if skipped:
        lines.extend([f"**Skipped:** {skipped}", ""])
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    lines.append("## Fills")
    if fills:
        for fill in fills:
            lines.append(
                f"- {fill.side} {fill.shares:.0f} {fill.ticker} @ ${fill.fill_price:.2f} "
                f"(costs ${fill.costs.total:.2f})"
            )
    else:
        lines.append("- None")

    if corporate_actions:
        lines.extend(["", "## Dividends & splits"])
        for action in corporate_actions:
            if action.kind == SPLIT:
                lines.append(
                    f"- {action.ticker}: split, {action.value:g} new shares per old share "
                    f"({action.ex_date}), now {action.shares:g} shares"
                )
            else:
                lines.append(
                    f"- {action.ticker}: dividend ${action.amount:,.2f} "
                    f"({action.shares:g} shares x ${action.value:g}, ex-date {action.ex_date})"
                )

    lines.extend(["", "## Signals & decisions"])
    for ticker, decision in decisions:
        signal = decision.signal
        lines.append(f"### {ticker}")
        lines.append(f"- Signal: **{signal.action}** — {signal.reason}")
        if decision.intent:
            lines.append(
                f"- Order: **{decision.intent.side}** "
                f"{decision.intent.shares:.0f} shares — {decision.intent.reason}"
            )
        elif decision.skipped_reason:
            lines.append(f"- No order: {decision.skipped_reason}")
        lines.append("")

    if portfolio_metrics is not None:
        lines.extend(["", "## Portfolio metrics", ""])
        calmar = portfolio_metrics.get("calmar")
        sortino = portfolio_metrics.get("sortino")
        rolling_sharpe = portfolio_metrics.get("rolling_sharpe")
        has_rolling = rolling_sharpe is not None and len(rolling_sharpe) > 0
        has_data = calmar is not None or sortino is not None or has_rolling
        if not has_data:
            lines.append("Insufficient history to compute metrics.")
        else:
            lines.append(f"- Calmar ratio: {calmar:.4f}" if calmar is not None else "- Calmar ratio: N/A")
            lines.append(f"- Sortino ratio: {sortino:.4f}" if sortino is not None else "- Sortino ratio: N/A")
            if has_rolling:
                lines.append(f"- Rolling Sharpe (latest): {rolling_sharpe.iloc[-1]:.4f}")
            else:
                lines.append("- Rolling Sharpe (latest): N/A")
        lines.append("")

    if benchmark_comparison is not None:
        benchmark = benchmark_comparison["benchmark"]
        lines.extend(
            [
                "",
                f"## Against buy & hold ({benchmark})",
                "",
                f"- Since: {benchmark_comparison['since']}",
                f"- Portfolio: {benchmark_comparison['portfolio_return']:+.2%}",
                f"- {benchmark}: {benchmark_comparison['benchmark_return']:+.2%}",
                f"- Difference: {benchmark_comparison['excess_return'] * 100:+.2f} percentage points",
                "",
            ]
        )

    if universe_comparison is not None:
        tickers = universe_comparison["tickers"]
        missing = universe_comparison.get("missing")
        lines.extend(
            [
                "",
                "## Against buy & hold of its own universe (equal weight)",
                "",
                f"- Since: {universe_comparison['since']}",
                f"- Tickers: {len(tickers)} ({', '.join(tickers)})",
                *(
                    [f"- Left out, no price on the first date: {', '.join(missing)}"]
                    if missing
                    else []
                ),
                f"- Portfolio: {universe_comparison['portfolio_return']:+.2%}",
                f"- Universe: {universe_comparison['universe_return']:+.2%}",
                f"- Difference: {universe_comparison['excess_return'] * 100:+.2f} percentage points",
                "",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
