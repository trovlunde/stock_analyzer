from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from stock_analysis.ai.filing_scores.filings import (
    EdgarFilings,
    FilingTooLong,
    compose,
    previous_comparable,
)
from stock_analysis.ai.filing_scores.text import (
    anonymize,
    changed_paragraphs,
    comparable,
    core_name,
)


@pytest.mark.parametrize(
    "name, core",
    [
        ("APPLE INC", "APPLE"),
        ("Merck & Co., Inc.", "Merck"),
        ("BANK OF AMERICA CORP /DE/", "BANK OF AMERICA"),
        ("AT&T INC.", "AT&T"),
        ("3M CO", "3M"),
    ],
)
def test_core_name_drops_legal_suffixes(name, core):
    assert core_name(name) == core


def test_anonymize_replaces_name_and_listed_ticker():
    text = "Apple Inc. (NASDAQ: AAPL) said APPLE sold more. Pineapple prices rose."

    assert anonymize(text, "APPLE INC") == (
        "the company (NASDAQ: [ticker]) said the company sold more. Pineapple prices rose."
    )


def test_anonymize_keeps_the_ordinary_word_when_the_name_is_one():
    text = "Target Corporation raised its sales target. TARGET expects growth."

    assert anonymize(text, "TARGET CORP") == (
        "the company raised its sales target. the company expects growth."
    )


def test_changed_paragraphs_ignores_layout_and_quotes_but_not_wording():
    before = "Demand was  strong.\n\nWe face the supplier’s risk.\n\nOld risk."
    now = "Demand was strong.\n\nWe face the\nsupplier's risk.\n\nNew risk."

    assert changed_paragraphs(now, before) == (["New risk."], ["Old risk."])


def test_numbers_are_ignored_only_on_request():
    now, before = "In 2026 we paid $1,200.", "In 2025 we paid $900."

    assert changed_paragraphs(now, before, ignore_numbers=True) == ([], [])
    assert changed_paragraphs(now, before) == ([now], [before])


def test_a_section_reported_in_another_way_is_not_diffed():
    full = "A long risk factor about supply. " * 200
    stub = "See our annual report."

    assert not comparable(stub, full)
    assert comparable("No material changes.", "None.")
    assert "gone" not in compose({"Risk factors": stub}, {"Risk factors": full}, "ACME INC")


def test_compose_sends_only_what_changed():
    now = {"Risk factors": "Same.\n\nNew lawsuit.", "Management discussion": "Same text."}
    before = {"Risk factors": "Same.\n\nOld lawsuit.", "Management discussion": "Same text."}

    text = compose(now, before, "ACME INC")

    assert "New lawsuit." in text and "Old lawsuit." in text
    assert "Same" not in text and "Management discussion" not in text


def test_compose_marks_a_section_the_earlier_filing_did_not_have():
    text = compose({"Risk factors": "Everything."}, {}, "ACME INC")

    assert "full text, no earlier version" in text


class FakeFiling:
    cik = 1
    company = "ACME INC"

    def __init__(self, accession, form, filed, period, report=None, accepted=None):
        self.accession_no = accession
        self.form = form
        self.filing_date = filed
        self.report_date = period
        self._report = report
        self.header = SimpleNamespace(acceptance_datetime=accepted)

    def obj(self):
        return self._report


class FakeCompany:
    def __init__(self, filings):
        self.filings = filings

    def get_filings(self, form, filing_date=None, amendments=True, **_):
        first = filing_date.rstrip(":") if filing_date else ""
        allowed = set(form) | ({f"{f}/A" for f in form} if amendments else set())
        return [f for f in self.filings if f.form in allowed and str(f.filing_date) >= first]


def _source(*filings):
    return EdgarFilings(company_factory=lambda ticker: FakeCompany(filings))


def _annual(risk, mda):
    return {"Item 1A": risk, "Item 7": mda}


ACCEPTED = datetime(2026, 11, 2, 16, 30)
OLD = FakeFiling("old", "10-K", "2025-11-01", "2025-09-27", _annual("Risk A.", "Sales rose."))
NEW = FakeFiling(
    "new", "10-K", "2026-11-02", "2026-09-26", _annual("Risk A.\n\nRisk B.", "Sales fell."), ACCEPTED
)


def test_since_lists_new_filings_with_amendments_oldest_first():
    amended = FakeFiling("amended", "10-K/A", "2026-11-20", "2026-09-26")
    refs = _source(amended, NEW, OLD).since("ACME", date(2026, 11, 1))

    assert [ref.accession_no for ref in refs] == ["new", "amended"]
    assert refs[1].base_form == "10-K"


def test_annual_report_is_compared_with_the_year_before():
    source = _source(NEW, OLD)
    [ref] = source.since("ACME", date(2026, 11, 1))

    filing = source.read(ref)

    assert filing.previous_accession_no == "old"
    assert "Risk B." in filing.text and "Risk A." not in filing.text
    assert "Sales fell." in filing.text and "Sales rose." in filing.text
    # The header is in New York time: 16:30 EST is 21:30 UTC
    assert filing.accepted_at == datetime(2026, 11, 2, 21, 30, tzinfo=timezone.utc)


def test_quarterly_report_is_compared_with_the_same_quarter():
    def quarter(accession, period):
        return FakeFiling(accession, "10-Q", period, period)

    refs = _source(
        quarter("q3", "2026-06-30"), quarter("q2", "2026-03-31"), quarter("ly", "2025-06-30")
    ).since("ACME", date(2020, 1, 1))
    current = next(ref for ref in refs if ref.accession_no == "q3")

    assert previous_comparable(current, refs).accession_no == "ly"


class FakeCurrentReport(dict):
    def __init__(self, items, exhibits):
        super().__init__(items)
        self.items = list(items)
        self._exhibits = exhibits

    def get_exhibits(self, prefix):
        return self._exhibits


def test_current_report_uses_items_and_press_release_only():
    release = SimpleNamespace(document_type="EX-99.1", text=lambda: "Outlook raised by Acme.")
    slides = SimpleNamespace(document_type="EX-99.2", text=lambda: "Slides.")
    report = FakeCurrentReport({"Item 2.02": "Results.", "Item 9.01": "Exhibits."}, [slides, release])
    filing = FakeFiling("8k", "8-K", "2026-11-02", "2026-11-02", report, ACCEPTED)
    source = _source(filing)

    text = source.read(source.since("ACME", date(2026, 11, 1))[0]).text

    assert "Results." in text and "Outlook raised by the company." in text
    assert "Slides." not in text and "Exhibits." not in text


def test_too_long_a_filing_is_refused_not_cut():
    huge = FakeFiling(
        "new", "10-K", "2026-11-02", "2026-09-26", _annual("x " * 300_000, None), ACCEPTED
    )
    source = _source(huge)

    with pytest.raises(FilingTooLong):
        source.read(source.since("ACME", date(2026, 11, 1))[0])
