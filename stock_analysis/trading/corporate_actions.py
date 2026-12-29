"""Dividends and stock splits, read from the daily bars the job already fetches."""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import Literal

import pandas as pd

DIVIDEND = "DIVIDEND"
SPLIT = "SPLIT"

_COLUMNS: tuple[tuple[Literal["SPLIT", "DIVIDEND"], str], ...] = (
    (SPLIT, "Stock Splits"),
    (DIVIDEND, "Dividends"),
)


@dataclass(frozen=True)
class CorporateAction:
    ticker: str
    kind: Literal["SPLIT", "DIVIDEND"]
    ex_date: date
    value: float  # new shares per old share, or cash per share
    shares: float  # held when it was applied (for a split: after it)
    amount: float = 0.0  # cash credited; 0 for a split


def actions_in_bars(
    df: pd.DataFrame, *, after: date, until: date
) -> Iterator[tuple[Literal["SPLIT", "DIVIDEND"], date, float]]:
    """(kind, ex-date, value) for every action with after < ex-date <= until.

    Splits come before dividends whatever their dates: Yahoo restates earlier
    dividends per share for later splits, so the two only match once the share
    count has been adjusted too.
    """
    for kind, column in _COLUMNS:
        if column not in df.columns:
            continue
        for timestamp, value in df[column].sort_index().items():
            value = float(value)
            ex_date = pd.Timestamp(timestamp).date()
            if math.isfinite(value) and value > 0 and after < ex_date <= until:
                yield kind, ex_date, value
