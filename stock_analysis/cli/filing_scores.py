"""`stock-analysis-evaluate score-filings` — log LLM scores of new SEC filings.

Logging only: no orders, and the daily job does not import it. Run it every evening
from a scheduler, as its own process. Task Scheduler / cron command:

    uv run stock-analysis-evaluate score-filings --universe sp500

Exits with status 1 when a filing or a company's list could not be read, so the scheduler
shows it; those are tried again on the next run as long as they are within --since.
"""

import sys
from datetime import date, timedelta

DEFAULT_LOOKBACK_DAYS = 7


def _summary_lines(summary) -> list[str]:
    lines = [
        f"- Filings found: {summary.found} ({summary.already_done} already done, "
        f"{summary.postponed} left for the next run)"
    ]
    if summary.statuses:
        counts = ", ".join(f"{name} {n}" for name, n in sorted(summary.statuses.items()))
        lines.append(f"- Scored now: {counts}")
        lines.append(
            f"- Tokens used: {summary.input_tokens:,} in, {summary.output_tokens:,} out"
        )
    lines += [f"- Problem: {problem}" for problem in summary.problems]
    return lines


def run_score_filings_command(
    args, *, source=None, scorer=None, store=None, membership=None
) -> tuple[str, bool]:
    """Run as described by `args`; returns the report and whether anything failed."""
    from stock_analysis.ai.filing_scores.filings import EdgarFilings
    from stock_analysis.ai.filing_scores.logger import dry_run, run_logger
    from stock_analysis.ai.filing_scores.scorer import ClaudeScorer, ScorerUnavailable
    from stock_analysis.ai.fundamentals.point_in_time import EdgarIdentityMissing
    from stock_analysis.storage import get_cache_store, get_db_engine
    from stock_analysis.storage.filing_score_store import FilingScoreStore

    if args.max_filings is not None and args.max_filings < 1:
        raise SystemExit("--max-filings must be at least 1")
    since = args.since or date.today() - timedelta(days=DEFAULT_LOOKBACK_DAYS)
    store = store or FilingScoreStore(get_db_engine())
    try:
        source = source or EdgarFilings()
        if not args.dry_run:
            scorer = scorer or ClaudeScorer(args.model, args.model_cutoff)
            scorer.check()  # before the slow part, and before anything is recorded as failed
    except (EdgarIdentityMissing, ScorerUnavailable) as error:
        raise SystemExit(str(error)) from error

    if args.tickers:
        tickers = [ticker.upper() for ticker in args.tickers]
    else:
        if membership is None:
            from stock_analysis.market_data.index_membership import load_sp500_membership

            membership = load_sp500_membership(get_cache_store())
        tickers = sorted(membership.members_on(date.today()))

    header = [f"# Filing scores since {since} ({len(tickers)} tickers)", ""]
    if args.dry_run:
        summary, lines = dry_run(
            tickers, since, source, store, args.model, max_filings=args.max_filings
        )
        total = f"- Estimated input: about {summary.input_tokens:,} tokens (plus the prompt)"
        report = header + _summary_lines(summary) + [total, ""] + lines
        return "\n".join(report) + "\n", bool(summary.problems)
    try:
        summary = run_logger(
            tickers,
            since,
            source,
            scorer,
            store,
            max_filings=args.max_filings,
            progress=lambda line: print(f"  {line}", file=sys.stderr),
        )
    except ScorerUnavailable as error:
        raise SystemExit(f"Stopped, earlier scores are kept. {error}") from error
    return "\n".join(header + _summary_lines(summary)) + "\n", summary.has_failures


def cmd_score_filings(args) -> None:
    report, failed = run_score_filings_command(args)
    print(report, end="")
    if failed:
        raise SystemExit(1)


def add_score_filings_parser(subparsers) -> None:
    from stock_analysis.ai.filing_scores.scorer import DEFAULT_MODEL

    parser = subparsers.add_parser(
        "score-filings",
        help="Log LLM scores of new 10-K, 10-Q and 8-K filings (no trading)",
        description=(
            "Reads new filings from EDGAR, asks an LLM what they say and appends the scores "
            "to the filing_scores table. Each filing is scored once per model and prompt "
            "version. Needs EDGAR_IDENTITY and Claude API credentials."
        ),
    )
    universe = parser.add_mutually_exclusive_group(required=True)
    universe.add_argument("--tickers", nargs="+", default=None)
    universe.add_argument(
        "--universe", choices=["sp500"], default=None, help="Current members of the index"
    )
    parser.add_argument(
        "--since", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
        help=f"First filing date to look at (default: {DEFAULT_LOOKBACK_DAYS} days ago)",
    )
    parser.add_argument(
        "--max-filings", type=int, default=None, metavar="N",
        help="Score at most N filings, oldest first; caps the cost of a run",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="List the filings with estimated tokens; no LLM call, nothing stored",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--model-cutoff", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
        help="Training-data cutoff, for a model without one on file",
    )
    parser.set_defaults(func=cmd_score_filings)
