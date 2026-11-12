"""A one-feature screen on the pooled feature panel: the control for the model.

The pooled model's top features have been volatility and beta. If simply
holding the most volatile names earns what the model earns, the model is a
volatility bet with extra steps. `FeatureScoreProvider` scores each session's
members by one feature, so `RankedUniverseStrategy` can trade that screen with
exactly the universe, sizing and exits the model gets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .model import PooledDataset, rank_ic_by_date, top_k_picks


class FeatureScoreProvider:
    """`ScoreProvider` that ranks a session's members by one feature (higher
    first, or lower first with `ascending`). Uses only the session's own row,
    which holds what was known at its close."""

    def __init__(self, dataset: PooledDataset, feature: str, *, ascending: bool = False):
        if feature not in dataset.features:
            raise ValueError(f"Unknown feature {feature!r}; known: {dataset.features}")
        self.dataset = dataset
        self.feature = feature
        self.ascending = ascending
        self._column = dataset.features.index(feature)
        self.history: dict[pd.Timestamp, pd.Series] = {}

    def scores_on(self, session: pd.Timestamp) -> pd.Series | None:
        position = int(self.dataset.calendar.searchsorted(pd.Timestamp(session), side="right")) - 1
        if position < 0:
            return None
        rows = self.dataset.rows(position, position)
        if rows.stop <= rows.start:
            return None
        values = self.dataset.X[rows, self._column].astype(float)
        tickers = self.dataset.index.get_level_values("ticker")[rows]
        scores = pd.Series(-values if self.ascending else values, index=tickers, name="score")
        self.history[self.dataset.calendar[position]] = scores
        return scores


def feature_screen_report(provider: FeatureScoreProvider, top_k: int, horizon: int) -> list[str]:
    """Markdown lines: what was screened, and its rank IC against the realised
    relative return over `horizon` sessions (comparable with the model's)."""
    direction = "lowest" if provider.ascending else "highest"
    lines = [
        f"## Feature screen (feature_rank: {provider.feature})",
        "",
        f"- Holds the {top_k} members with the {direction} `{provider.feature}` "
        f"(percentile among the date's members); no model",
    ]
    if not provider.history:
        return lines
    scores = pd.concat(provider.history, names=["date", "ticker"])
    realised = pd.Series(provider.dataset.rel_return, index=provider.dataset.index)
    realised = realised.reindex(scores.index)
    known = realised.notna() & scores.notna()
    dates = scores.index.get_level_values("date")
    ic = rank_ic_by_date(scores[known], realised[known], dates[known]).dropna()
    picks = top_k_picks(scores[known].to_numpy(), dates[known].to_numpy(), top_k)
    lines.append(
        f"- Rank IC against the {horizon}-session relative return: "
        f"{ic.mean():.4f} over {len(ic)} days; top-{top_k} mean relative return "
        f"{float(np.mean(realised[known].to_numpy()[picks])):.2%} per {horizon} sessions"
        if len(ic) else "- No realised returns to compare with"
    )
    return lines
