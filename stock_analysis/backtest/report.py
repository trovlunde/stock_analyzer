"""Backtest report formatting and the log of every configuration tried."""

import json
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

from stock_analysis.backtest.metrics import TRADING_DAYS_PER_YEAR

DEFAULT_RUN_LOG = Path("data/backtests/runs.jsonl")

# Two runs are tries at the same thing when this share of their tickers and of
# their period is common to both
SAME_EXPERIMENT_OVERLAP = 0.9

_ROWS = [
    ("Total return", "total_return", "pct"),
    ("CAGR", "cagr", "pct"),
    ("Volatility (ann.)", "volatility", "pct"),
    ("Sharpe", "sharpe", "num"),
    ("Sortino", "sortino", "num"),
    ("Max drawdown", "max_drawdown", "pct"),
    ("Calmar", "calmar", "num"),
    ("Trades", "trades", "int"),
    ("Round trips", "round_trips", "int"),
    ("Hit rate", "hit_rate", "pct"),
    ("Turnover (x/yr)", "annual_turnover", "num"),
    ("Cost drag", "cost_drag", "pct"),
    ("Interest on cash", "cash_interest", "pct"),
    ("Avg exposure", "avg_exposure", "pct"),
]


def _format(value, kind: str) -> str:
    if value is None:
        return "—"
    if kind == "pct":
        return f"{value:.2%}"
    if kind == "int":
        return f"{value:d}"
    return f"{value:.2f}"


def format_comparison(columns: dict[str, dict]) -> str:
    """Markdown table with one column per named result ({name: metrics dict}).

    Metrics a column does not have (e.g. trade counts for a benchmark) show as —.
    """
    names = list(columns)
    lines = [
        "| Metric | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for label, key, kind in _ROWS:
        if not any(key in columns[name] for name in names):
            continue
        cells = [_format(columns[name].get(key), kind) for name in names]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_yearly_returns(equity_curves: dict) -> str:
    """Markdown table of each curve's return per calendar year ({name: equity Series}).

    One good or bad year can carry a whole backtest; this shows whether a result
    depends on a particular stretch of the market. The first and last year are
    usually part-years.
    """
    names = list(equity_curves)
    yearly = {}
    for name, equity in equity_curves.items():
        year_end = equity.groupby(equity.index.year).last()
        previous = year_end.shift(1)
        previous.iloc[0] = equity.iloc[0]
        yearly[name] = year_end / previous - 1
    years = sorted(set().union(*(series.index for series in yearly.values())))
    lines = ["| Year | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for year in years:
        cells = [_format(yearly[name].get(year), "pct") for name in names]
        lines.append(f"| {year} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def append_run(record: dict, path: Path = DEFAULT_RUN_LOG) -> None:
    """Append one backtest run to the log. Every run counts as a trial when judging
    whether the best one is better than chance, so nothing is ever overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _overlap(first: tuple[date, date], second: tuple[date, date]) -> float:
    """Days in both periods as a share of the days in either."""
    shared = (min(first[1], second[1]) - max(first[0], second[0])).days + 1
    combined = (max(first[1], second[1]) - min(first[0], second[0])).days + 1
    return max(shared, 0) / combined


def _logged_period(record: dict) -> tuple[date, date] | None:
    """First and last session of a logged run, or None if they cannot be told.

    Runs logged before the sessions were recorded only have the dates as typed,
    so the end falls back to the day of the run and the start is worked out from
    the number of daily returns.
    """
    if "first_session" in record:
        return (
            date.fromisoformat(record["first_session"]),
            date.fromisoformat(record["last_session"]),
        )
    try:
        _, typed_start, typed_end, _ = record["experiment"].split("|")
        last = date.fromisoformat(typed_end or record["timestamp"][:10])
        if record.get("returns"):
            years = len(record["returns"]) / TRADING_DAYS_PER_YEAR
            return last - timedelta(days=round(years * 365.25)), last
        return (date.fromisoformat(typed_start), last) if typed_start else None
    except (KeyError, ValueError):
        return None


def logged_runs(
    experiment: str,
    path: Path = DEFAULT_RUN_LOG,
    *,
    tickers: Iterable[str],
    first_session: date,
    last_session: date,
) -> list[dict]:
    """Earlier runs of the same experiment.

    That is every run with the same `experiment` string, plus those whose tickers
    and period both overlap by at least `SAME_EXPERIMENT_OVERLAP`. The same test
    can be typed in several ways (`--period 10y` or explicit dates), its last
    session moves when no end is given, and Yahoo does not return the same tickers
    every time; none of that makes it a fresh first try.
    """
    if not path.exists():
        return []
    wanted = set(tickers)
    period = (first_session, last_session)
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        logged = record.get("experiment")
        if logged is None:
            continue
        if logged != experiment:
            logged_tickers = set(logged.split("|")[0].split(","))
            shared = len(wanted & logged_tickers) / len(wanted | logged_tickers)
            logged_period = _logged_period(record)
            if (
                shared < SAME_EXPERIMENT_OVERLAP
                or logged_period is None
                or _overlap(period, logged_period) < SAME_EXPERIMENT_OVERLAP
            ):
                continue
        runs.append(record)
    return runs
