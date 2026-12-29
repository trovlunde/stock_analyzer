"""Append-only log of LLM filing scores (table `filing_scores`)."""

import json
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import func, insert, select
from sqlalchemy.engine import Engine

from .schema import filing_scores

# A filing without usable text, or whose answer keeps being invalid, is given up on after
# this many attempts. `failed` attempts (network, EDGAR) do not count: those pass.
MAX_ATTEMPTS = 3
_COUNTED = ("no_text", "invalid_output")
_TIMES = ("accepted_at", "scored_at")


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        raise ValueError("Timestamps must carry a timezone")
    # SQLite keeps no timezone; everything in the table is UTC
    return value.astimezone(timezone.utc).replace(tzinfo=None)


class FilingScoreStore:
    def __init__(self, engine: Engine):
        self.engine = engine

    def add(self, row: dict) -> None:
        """Append one attempt. `row["scores"]` (a dict) is stored as JSON. A second `ok`
        row for the same filing, model, prompt and input raises `IntegrityError`."""
        values = {key: value for key, value in row.items() if key != "scores"}
        values |= {name: _utc(row.get(name)) for name in _TIMES}
        if row.get("scores") is not None:
            values["scores_json"] = json.dumps(row["scores"], ensure_ascii=False)
        with self.engine.begin() as conn:
            conn.execute(insert(filing_scores).values(**values))

    def finished(self, model_id: str, prompt_version: str) -> set[str]:
        """Accession numbers that need no further attempt with this model and prompt."""
        t = filing_scores.c
        same = (t.model_id == model_id) & (t.prompt_version == prompt_version)
        scored = select(t.accession_no).where(same, t.status == "ok")
        given_up = (
            select(t.accession_no)
            .where(same, t.status.in_(_COUNTED))
            .group_by(t.accession_no)
            .having(func.count() >= MAX_ATTEMPTS)
        )
        with self.engine.connect() as conn:
            return set(conn.scalars(scored)) | set(conn.scalars(given_up))

    def load(self, status: str | None = "ok") -> pd.DataFrame:
        """Logged rows in the order they were written, times in UTC; `status=None` for all."""
        query = select(filing_scores).order_by(filing_scores.c.id)
        if status is not None:
            query = query.where(filing_scores.c.status == status)
        with self.engine.connect() as conn:
            frame = pd.DataFrame(conn.execute(query).mappings().all())
        if frame.empty:
            return pd.DataFrame(columns=[column.name for column in filing_scores.columns])
        for name in _TIMES:
            frame[name] = pd.to_datetime(frame[name], utc=True)
        return frame
