"""When a logged score may first be traded on."""

from datetime import date, datetime, timedelta

import pandas as pd
import pandas_market_calendars as mcal

LIVE = "live"
BACKFILL = "backfill"
# Covers a long weekend or a night the logger did not run
LIVE_MAX_AGE = timedelta(days=4)


def score_mode(accepted_at: datetime, scored_at: datetime) -> str:
    """`live` when scored within `LIVE_MAX_AGE` of acceptance, otherwise `backfill`."""
    return LIVE if scored_at - accepted_at <= LIVE_MAX_AGE else BACKFILL


def usable_from(accepted_at: datetime, scored_at: datetime, mode: str) -> datetime:
    """The first NYSE Open (UTC) after the score could have been known.

    A live score counts from when it was made. A backfilled one is treated as if it
    had been made at acceptance; see `is_evidence` for which of those count.
    """
    known = max(accepted_at, scored_at) if mode == LIVE else accepted_at
    day = pd.Timestamp(known).tz_convert("America/New_York").date()
    opens = mcal.get_calendar("NYSE").schedule(day, day + timedelta(days=14))["market_open"]
    return opens[opens > pd.Timestamp(known)].iloc[0].to_pydatetime()


def is_evidence(accepted_at: datetime, mode: str, model_cutoff: date) -> bool:
    """False for a backfilled filing the model may have been trained on, with its outcome."""
    return mode == LIVE or accepted_at.date() > model_cutoff
