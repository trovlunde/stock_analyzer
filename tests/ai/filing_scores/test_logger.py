import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy.exc import IntegrityError

from stock_analysis.ai.filing_scores.filings import FilingRef, FilingText
from stock_analysis.ai.filing_scores.logger import run_logger
from stock_analysis.ai.filing_scores.scorer import Reply, ScorerUnavailable
from stock_analysis.ai.filing_scores.scoring import FIELDS
from stock_analysis.ai.filing_scores.timing import BACKFILL, LIVE, is_evidence, score_mode, usable_from
from stock_analysis.cli.evaluate_models import build_parser
from stock_analysis.cli.filing_scores import run_score_filings_command
from stock_analysis.storage.filing_score_store import FilingScoreStore
from stock_analysis.storage.schema import create_engine_for_url, init_db

TEXT = "We lowered our outlook for the full year."
SINCE = date(2026, 11, 1)
ACCEPTED = datetime(2026, 11, 2, 21, 30, tzinfo=timezone.utc)
SCORED = ACCEPTED + timedelta(hours=3)


def _utc(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


def _good_answer(message=""):
    answer = {name: {"quote": None, "score": None} for name in FIELDS}
    answer["guidance"] = {"quote": TEXT, "score": -1}
    return Reply(json.dumps(answer), 1000, 50)


class FakeSource:
    """`filings` maps ticker to accession numbers; `texts` overrides text or raises."""

    def __init__(self, filings, texts=None):
        self.filings = filings
        self.texts = texts or {}

    def since(self, ticker, first_day):
        found = self.filings[ticker]
        if isinstance(found, Exception):
            raise found
        return [FilingRef(ticker, 1, "ACME", n, "8-K", date(2026, 11, 2), None, None) for n in found]

    def read(self, ref):
        text = self.texts.get(ref.accession_no, TEXT)
        if isinstance(text, Exception):
            raise text
        return FilingText(text, ACCEPTED)


class FakeScorer:
    model_id = "fake"
    model_cutoff = date(2026, 10, 31)

    def __init__(self, answer=_good_answer):
        self.answer = answer
        self.calls = 0

    def check(self):
        pass

    def score(self, message):
        self.calls += 1
        reply = self.answer(message)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def store(tmp_path):
    engine = create_engine_for_url(f"sqlite:///{tmp_path / 'test.db'}")
    init_db(engine)
    return FilingScoreStore(engine)


def _run(source, scorer, store, **kwargs):
    return run_logger(
        list(source.filings), SINCE, source, scorer, store, now=lambda: SCORED, **kwargs
    )


def test_a_scored_filing_is_logged_once(store):
    source, scorer = FakeSource({"AAA": ["a1"]}), FakeScorer()

    _run(source, scorer, store)
    second = _run(source, scorer, store)

    assert scorer.calls == 1
    assert second.already_done == 1 and not second.statuses
    [row] = store.load().to_dict("records")
    assert row["mode"] == "live" and row["accepted_at"] == ACCEPTED and row["scored_at"] == SCORED
    assert row["model_cutoff"] == date(2026, 10, 31)
    assert json.loads(row["scores_json"])["scores"]["guidance"] == -1
    assert json.loads(row["raw_response"])["demand"]["score"] is None


def test_share_classes_do_not_score_the_same_filing_twice(store):
    scorer = FakeScorer()
    _run(FakeSource({"GOOG": ["a1"], "GOOGL": ["a1"]}), scorer, store)
    assert scorer.calls == 1


def test_one_failure_does_not_stop_the_others_and_is_retried(store):
    filings = {"AAA": ["a1", "a2"], "BBB": ConnectionError("down")}
    broken = FakeSource(filings, {"a1": TimeoutError("slow")})

    first = _run(broken, FakeScorer(), store)
    second = _run(FakeSource({"AAA": ["a1", "a2"]}), FakeScorer(), store)

    assert first.statuses == {"failed": 1, "ok": 1}
    assert first.unread_tickers == ["BBB"] and first.has_failures
    assert second.statuses == {"ok": 1}
    assert list(store.load(status=None)["status"]) == ["failed", "ok", "ok"]


@pytest.mark.parametrize(
    "texts, answer, status",
    [
        ({"a1": ""}, _good_answer, "no_text"),
        ({"a1": "Another text without that quote."}, _good_answer, "invalid_output"),
        ({}, lambda m: Reply("", 10, 0, "stopped with refusal"), "invalid_output"),
    ],
)
def test_hopeless_filings_are_given_up_on_after_three_attempts(store, texts, answer, status):
    source, scorer = FakeSource({"AAA": ["a1"]}, texts), FakeScorer(answer)

    for _ in range(5):
        _run(source, scorer, store)

    assert list(store.load(status=None)["status"]) == [status] * 3
    assert store.load().empty


def test_failures_keep_being_retried(store):
    source, scorer = FakeSource({"AAA": ["a1"]}), FakeScorer(lambda m: ConnectionError("down"))
    for _ in range(5):
        _run(source, scorer, store)
    assert scorer.calls == 5


def test_losing_access_stops_the_run_and_records_nothing_for_that_filing(store):
    replies = iter([_good_answer(), ScorerUnavailable("key revoked")])
    with pytest.raises(ScorerUnavailable):
        _run(FakeSource({"AAA": ["a1", "a2", "a3"]}), FakeScorer(lambda m: next(replies)), store)
    assert list(store.load(status=None)["accession_no"]) == ["a1"]


def test_max_filings_leaves_the_rest_for_the_next_run(store):
    source = FakeSource({"AAA": ["a1", "a2", "a3"]})

    assert _run(source, FakeScorer(), store, max_filings=2).postponed == 1
    assert _run(source, FakeScorer(), store).statuses == {"ok": 1}


def test_another_model_adds_rows_and_duplicates_are_refused(store):
    source = FakeSource({"AAA": ["a1"]})
    _run(source, FakeScorer(), store)
    other = FakeScorer()
    other.model_id = "other"
    _run(source, other, store)
    rows = store.load()
    assert list(rows["model_id"]) == ["fake", "other"]

    duplicate = rows.iloc[0].drop(["id"]).to_dict()
    with pytest.raises(IntegrityError):
        store.add(duplicate)


def test_score_is_usable_from_the_next_open_after_it_was_known():
    # Monday 2026-11-02, accepted 16:30 New York, scored 19:30: Tuesday's Open
    assert usable_from(ACCEPTED, SCORED, LIVE) == _utc(2026, 11, 3, 14, 30)
    # Accepted before the Open but scored during the session: the next day's Open
    morning = _utc(2026, 11, 3, 12)
    assert usable_from(morning, _utc(2026, 11, 3, 16), LIVE) == _utc(2026, 11, 4, 14, 30)
    # The same as backfill counts from acceptance
    assert usable_from(morning, _utc(2027, 1, 5), BACKFILL) == _utc(2026, 11, 3, 14, 30)
    # Friday evening, and exactly at the Open
    assert usable_from(_utc(2026, 11, 6, 22), _utc(2026, 11, 6, 23), LIVE) == _utc(2026, 11, 9, 14, 30)
    at_open = _utc(2026, 11, 3, 14, 30)
    assert usable_from(at_open, at_open, LIVE) == _utc(2026, 11, 4, 14, 30)


def test_late_scores_are_backfill_and_count_only_after_the_cutoff():
    assert score_mode(ACCEPTED, SCORED) == LIVE
    assert score_mode(ACCEPTED, ACCEPTED + timedelta(days=5)) == BACKFILL
    cutoff = date(2026, 10, 31)
    assert is_evidence(ACCEPTED, BACKFILL, cutoff)
    assert not is_evidence(_utc(2026, 10, 31, 20), BACKFILL, cutoff)
    assert is_evidence(_utc(2026, 10, 31, 20), LIVE, cutoff)


def _args(*extra):
    return build_parser().parse_args(["score-filings", "--since", "2026-11-01", *extra])


def test_command_scores_current_members_and_reports(store):
    membership = SimpleNamespace(members_on=lambda day: {"BBB", "AAA"})
    source = FakeSource({"AAA": ["a1"], "BBB": ["b1"]})

    report, failed = run_score_filings_command(
        _args("--universe", "sp500"),
        source=source, scorer=FakeScorer(), store=store, membership=membership,
    )

    assert "(2 tickers)" in report and "Scored now: ok 2" in report
    assert "2,000 in, 100 out" in report and not failed


def test_dry_run_stores_nothing_and_needs_no_scorer(store):
    report, failed = run_score_filings_command(
        _args("--tickers", "aaa", "--dry-run"), source=FakeSource({"AAA": ["a1"]}), store=store
    )

    assert "2026-11-02 AAA 8-K a1: about 16 tokens" in report and not failed
    assert store.load(status=None).empty
