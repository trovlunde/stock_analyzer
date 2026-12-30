"""Labels for the pooled model: did the stock beat its universe over the next sessions.

Next-day direction of one stock is close to noise. Whether a stock ends up in
the best fifth of its universe over the next two weeks is a relative question:
the market's own move, which nobody predicts from price features, drops out.

The plain version of that label (`top_quantile`) has a flaw: the best fifth, and
the worst, are full of volatile stocks, so a model scores well by finding
volatility. The other schemes in `LABEL_SCHEMES` remove that shortcut by making
the label about equally likely for calm and volatile stocks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_HORIZON = 10
TOP_QUANTILE = 0.2
LABEL_COLUMNS = ("fwd_return", "rel_return", "label")

LABEL_SCHEMES = ("top_quantile", "vol_scaled", "vol_bucket", "triple_barrier")
# Sessions of trailing daily returns behind the volatility a label is adjusted
# for; the same window as the `vol_63` feature
LABEL_VOL_WINDOW = 63
VOL_BUCKETS = 5
# Barrier distance in standard deviations of the stock's return over the horizon
BARRIER_WIDTH = 1.0


def forward_returns(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """`Close[t + horizon] / Close[t] - 1` on the shared session calendar.

    NaN for the last `horizon` sessions and wherever either close is missing,
    so a stock that stops trading inside the window has no label rather than a
    made-up one.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least one session")
    return close.shift(-horizon) / close - 1


def trailing_volatility(close: pd.DataFrame, window: int = LABEL_VOL_WINDOW) -> pd.DataFrame:
    """Standard deviation of daily returns over the `window` sessions ending at
    each date; NaN without a full window or when the price did not move."""
    volatility = close.pct_change(fill_method=None).rolling(window).std()
    return volatility.where(volatility > 0)


def _top_share(values: pd.DataFrame, top_quantile: float) -> pd.DataFrame:
    """1.0 for the best `top_quantile` of each date's known values, 0.0 for the rest."""
    rank = values.rank(axis=1, pct=True)
    return (rank > 1 - top_quantile).astype(float).where(values.notna())


def _within_volatility_buckets(
    forward: pd.DataFrame, volatility: pd.DataFrame, top_quantile: float, n_buckets: int
) -> pd.DataFrame:
    """Top share by forward return among the date's stocks of similar volatility."""
    volatility = volatility.where(forward.notna())
    position = volatility.rank(axis=1, method="first") - 1
    bucket = np.floor(position.mul(n_buckets).div(volatility.count(axis=1), axis=0))
    label = pd.DataFrame(np.nan, index=forward.index, columns=forward.columns)
    for number in range(n_buckets):
        label = label.fillna(_top_share(forward.where(bucket == number), top_quantile))
    return label


def _upper_barrier_first(
    close: pd.DataFrame, members: pd.DataFrame, horizon: int, barrier: pd.DataFrame
) -> pd.DataFrame:
    """1.0 where the stock's return relative to the members' mean reaches
    `+barrier` before `-barrier` within `horizon` closes; 0.0 when the lower
    barrier comes first or neither is reached."""
    label = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for sessions in range(1, horizon + 1):
        path = forward_returns(close, sessions).where(members)
        path = path.sub(path.mean(axis=1), axis=0)
        untouched = label.isna()
        label = label.mask(untouched & (path >= barrier), 1.0)
        label = label.mask(untouched & (path <= -barrier), 0.0)
    return label.fillna(0.0)


def build_labels(
    close: pd.DataFrame,
    members: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    top_quantile: float = TOP_QUANTILE,
    *,
    scheme: str = "top_quantile",
    vol_buckets: int = VOL_BUCKETS,
    barrier_width: float = BARRIER_WIDTH,
) -> pd.DataFrame:
    """Labels indexed by (date, ticker) for every member row.

    `close` and `members` are session x ticker (see `features.wide_field` and
    `features.member_mask`). Columns:

    - `fwd_return`: the stock's return over the next `horizon` sessions.
    - `rel_return`: that minus the equal-weight mean of the date's members.
    - `label`: 1.0 for the outcome the model should find, 0.0 otherwise.

    `scheme` decides the label; the two return columns are always plain returns,
    because that is what a trade earns:

    - `top_quantile`: forward return in the top `top_quantile` of the date's members.
    - `vol_scaled`: the same, on relative return divided by trailing volatility.
    - `vol_bucket`: the same, within the date's `vol_buckets` equal-sized groups of
      stocks with similar trailing volatility.
    - `triple_barrier`: the relative return reaches the upper of two symmetric
      barriers first. They sit at `barrier_width` trailing daily volatilities
      times the square root of `horizon`, so every stock has a similar chance.

    The last three have no label without a full volatility window.

    All three are NaN while the forward window is not complete. The label of
    date t uses closes up to t + horizon: a model deciding on session s may only
    train on rows with t + horizon <= s (see `model.training_window`).
    """
    if scheme not in LABEL_SCHEMES:
        raise ValueError(f"label scheme must be one of {LABEL_SCHEMES} (got {scheme!r})")
    forward = forward_returns(close, horizon).where(members)
    relative = forward.sub(forward.mean(axis=1), axis=0)
    if scheme == "top_quantile":
        label = _top_share(forward, top_quantile)
    else:
        volatility = trailing_volatility(close)
        if scheme == "vol_scaled":
            label = _top_share(relative / volatility, top_quantile)
        elif scheme == "vol_bucket":
            label = _within_volatility_buckets(forward, volatility, top_quantile, vol_buckets)
        else:
            barrier = barrier_width * volatility * np.sqrt(horizon)
            label = _upper_barrier_first(close, members, horizon, barrier)
        label = label.where(forward.notna() & volatility.notna())

    rows, cols = np.nonzero(members.to_numpy())
    index = pd.MultiIndex.from_arrays(
        [members.index[rows], members.columns[cols]], names=["date", "ticker"]
    )
    return pd.DataFrame(
        {
            "fwd_return": forward.to_numpy()[rows, cols],
            "rel_return": relative.to_numpy()[rows, cols],
            "label": label.to_numpy()[rows, cols],
        },
        index=index,
    )
