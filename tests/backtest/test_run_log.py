"""Which logged runs count as earlier tries at the same experiment."""

from datetime import date

import pytest

from stock_analysis.backtest.report import append_run, logged_runs

TICKERS = [f"T{i:02d}" for i in range(20)]
TYPED = f"{','.join(TICKERS)}|2016-11-10|2026-11-09|max"


def _record(tickers=TICKERS, typed="||10y", **fields):
    return {
        "experiment": f"{','.join(tickers)}|{typed}",
        "timestamp": "2026-11-10T21:40:50+00:00",
        "config_key": "x",
        **fields,
    }


def _matches(tmp_path, record, experiment=TYPED) -> bool:
    path = tmp_path / "runs.jsonl"
    append_run(record, path)
    return bool(
        logged_runs(
            experiment,
            path,
            tickers=TICKERS,
            first_session=date(2016, 11, 10),
            last_session=date(2026, 11, 9),
        )
    )


def _sessions(first, last):
    return {"first_session": first, "last_session": last}


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        # Logged before sessions were recorded: dates worked out from the returns
        (_record(returns=[0.0] * 2511), True),
        (_record(returns=[0.0] * 1255), False),
        (_record(typed="2016-11-10|2026-11-09|20y"), True),
        (_record(typed="2007-03-01|2016-11-09|max", returns=[0.0] * 2443), False),
        (_record(), False),  # nothing to tell the period from
        # A later run without --end has a later last session
        (_record(**_sessions("2016-11-10", "2026-12-28")), True),
        (_record(**_sessions("2019-11-11", "2026-11-09")), False),
        # Yahoo left a ticker out, or the universe is a different one
        (_record(TICKERS[:-1], **_sessions("2016-11-10", "2026-11-09")), True),
        (_record(TICKERS[:-3], **_sessions("2016-11-10", "2026-11-09")), False),
    ],
)
def test_runs_match_on_overlapping_tickers_and_period(tmp_path, record, expected):
    assert _matches(tmp_path, record) is expected


def test_the_same_arguments_always_match(tmp_path):
    record = _record()
    assert _matches(tmp_path, record, experiment=record["experiment"])


def test_missing_log_has_no_runs(tmp_path):
    assert logged_runs(
        TYPED,
        tmp_path / "none.jsonl",
        tickers=TICKERS,
        first_session=date(2016, 11, 10),
        last_session=date(2026, 11, 9),
    ) == []
