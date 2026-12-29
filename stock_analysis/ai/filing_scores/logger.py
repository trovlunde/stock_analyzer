"""The logging run: find new filings, score each once, record every attempt."""

import hashlib
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from stock_analysis.storage.filing_score_store import FilingScoreStore

from .filings import FilingRef, FilingTooLong
from .scorer import FilingScorer, ScorerUnavailable
from .scoring import PROMPT_VERSION, InvalidOutput, parse_scores, user_message
from .timing import score_mode

# Rough size of a token in filing text; only used for the dry run
_CHARS_PER_TOKEN = 2.5


@dataclass
class RunSummary:
    found: int = 0
    already_done: int = 0
    postponed: int = 0  # left for the next run by --max-filings
    statuses: Counter = field(default_factory=Counter)
    input_tokens: int = 0
    output_tokens: int = 0
    problems: list[str] = field(default_factory=list)
    unread_tickers: list[str] = field(default_factory=list)

    @property
    def has_failures(self) -> bool:
        return bool(self.statuses["failed"] or self.unread_tickers)


def find_new_filings(
    tickers: Iterable[str],
    since: date,
    source,
    store: FilingScoreStore,
    model_id: str,
    summary: RunSummary,
) -> list[FilingRef]:
    """Filings since `since` that still need a score, oldest first, each once."""
    refs: dict[str, FilingRef] = {}  # two share classes of a company list the same filings
    for ticker in tickers:
        try:
            for ref in source.since(ticker, since):
                refs.setdefault(ref.accession_no, ref)
        except Exception as error:  # one bad ticker must not stop the others
            summary.unread_tickers.append(ticker)
            summary.problems.append(f"{ticker}: {type(error).__name__}: {error}")
    summary.found = len(refs)
    finished = store.finished(model_id, PROMPT_VERSION)
    new = [ref for ref in refs.values() if ref.accession_no not in finished]
    summary.already_done = len(refs) - len(new)
    return sorted(new, key=lambda ref: (ref.filing_date, ref.accession_no))


def score_filing(
    ref: FilingRef, source, scorer: FilingScorer, now: Callable[[], datetime]
) -> dict:
    """One row for the log. Only `ScorerUnavailable` is raised; other errors are recorded."""
    row = {
        "accession_no": ref.accession_no,
        "cik": ref.cik,
        "ticker": ref.ticker,
        "form": ref.form,
        "model_id": scorer.model_id,
        "model_cutoff": scorer.model_cutoff,
        "prompt_version": PROMPT_VERSION,
    }
    try:
        filing = source.read(ref)
        row["accepted_at"] = filing.accepted_at
        row["previous_accession_no"] = filing.previous_accession_no
        if not filing.text:
            return row | {
                "status": "no_text",
                "error": "no changed or readable section",
                "scored_at": now(),
            }
        row["input_hash"] = hashlib.sha256(filing.text.encode()).hexdigest()
        reply = scorer.score(user_message(ref.form, filing.text))
        row["scored_at"] = now()
        row["mode"] = score_mode(filing.accepted_at, row["scored_at"])
        row["raw_response"] = reply.text
        row["input_tokens"] = reply.input_tokens
        row["output_tokens"] = reply.output_tokens
        if reply.problem:
            raise InvalidOutput(reply.problem)
        row["scores"] = parse_scores(reply.text, filing.text)
        row["status"] = "ok"
    except ScorerUnavailable:
        raise
    except (InvalidOutput, FilingTooLong) as error:
        row |= {"status": "invalid_output", "error": str(error)}
    except Exception as error:  # network, EDGAR or parser trouble: recorded, tried again
        row |= {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    row.setdefault("scored_at", now())
    return row


def run_logger(
    tickers: Iterable[str],
    since: date,
    source,
    scorer: FilingScorer,
    store: FilingScoreStore,
    *,
    max_filings: int | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    progress: Callable[[str], None] = lambda line: None,
) -> RunSummary:
    summary = RunSummary()
    refs = find_new_filings(tickers, since, source, store, scorer.model_id, summary)
    if max_filings is not None:
        summary.postponed = max(0, len(refs) - max_filings)
        refs = refs[:max_filings]
    for number, ref in enumerate(refs, start=1):
        row = score_filing(ref, source, scorer, now)
        store.add(row)  # straight away: an interrupted run keeps what it has paid for
        summary.statuses[row["status"]] += 1
        summary.input_tokens += row.get("input_tokens") or 0
        summary.output_tokens += row.get("output_tokens") or 0
        if row["status"] in ("failed", "invalid_output"):
            summary.problems.append(
                f"{ref.ticker} {ref.form} {ref.accession_no}: {row['status']}: {row['error']}"
            )
        progress(f"{number}/{len(refs)} {ref.ticker} {ref.form} {ref.filing_date}: {row['status']}")
    return summary


def dry_run(
    tickers: Iterable[str],
    since: date,
    source,
    store: FilingScoreStore,
    model_id: str,
    *,
    max_filings: int | None = None,
) -> tuple[RunSummary, list[str]]:
    """What a run would score, with estimated input tokens. No LLM call, nothing stored."""
    summary = RunSummary()
    refs = find_new_filings(tickers, since, source, store, model_id, summary)
    if max_filings is not None:
        summary.postponed = max(0, len(refs) - max_filings)
        refs = refs[:max_filings]
    lines = []
    for ref in refs:
        label = f"{ref.filing_date} {ref.ticker} {ref.form} {ref.accession_no}"
        try:
            tokens = round(len(source.read(ref).text) / _CHARS_PER_TOKEN)
        except Exception as error:
            summary.problems.append(f"{label}: {type(error).__name__}: {error}")
            continue
        summary.input_tokens += tokens
        lines.append(f"{label}: " + (f"about {tokens:,} tokens" if tokens else "no text to score"))
    return summary, lines
