"""Find new filings on EDGAR and turn each into the text that is scored."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from .text import anonymize, changed_paragraphs, comparable

FORMS = ("10-K", "10-Q", "8-K")
# Refused rather than cut: a truncated filing would be scored as if it were complete
MAX_INPUT_CHARS = 400_000
_EDGAR_TIME = ZoneInfo("America/New_York")
# A year earlier, allowing for 52/53-week fiscal calendars
_YEAR_AGO_DAYS = (330, 400)
_PRESS_RELEASE_TYPES = ("EX-99", "EX-99.1", "EX-99.01")
# Item 9.01 only lists the exhibits
_SKIPPED_8K_ITEMS = ("9.01",)


@dataclass(frozen=True)
class FilingRef:
    """A filing found in a company's list; nothing has been downloaded yet."""

    ticker: str
    cik: int
    company: str
    accession_no: str
    form: str
    filing_date: date
    report_date: date | None
    source: Any = field(repr=False, compare=False)  # the edgartools filing

    @property
    def base_form(self) -> str:
        return self.form.removesuffix("/A")


@dataclass(frozen=True)
class FilingText:
    text: str  # empty when the filing has no section that can be scored
    accepted_at: datetime
    previous_accession_no: str | None = None


class FilingTooLong(ValueError):
    """The changed text does not fit in one request."""


def _as_date(value) -> date | None:
    if not value:
        return None
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _ref(ticker: str, filing) -> FilingRef:
    return FilingRef(
        ticker=ticker,
        cik=int(filing.cik),
        company=filing.company,
        accession_no=filing.accession_no,
        form=filing.form,
        filing_date=_as_date(filing.filing_date),
        report_date=_as_date(getattr(filing, "report_date", None)),
        source=filing,
    )


def previous_comparable(current: FilingRef, earlier: Iterable[FilingRef]) -> FilingRef | None:
    """The original filing of the same form for the same period a year before."""
    if current.report_date is None:
        return None
    matches = [
        ref
        for ref in earlier
        if ref.form == current.base_form
        and ref.report_date is not None
        and _YEAR_AGO_DAYS[0] <= (current.report_date - ref.report_date).days <= _YEAR_AGO_DAYS[1]
    ]
    return max(matches, key=lambda ref: ref.filing_date, default=None)


def _periodic_sections(source, base_form: str) -> dict[str, str]:
    report = source.obj()
    if base_form == "10-K":
        found = {"Risk factors": report["Item 1A"], "Management discussion": report["Item 7"]}
    else:
        found = {
            "Risk factors": report.get_item_with_part("Part II", "Item 1A"),
            "Management discussion": report.get_item_with_part("Part I", "Item 2"),
        }
    return {name: str(text) for name, text in found.items() if text and str(text).strip()}


def _current_report_sections(source) -> dict[str, str]:
    report = source.obj()
    sections = {}
    for item in report.items:
        if any(skipped in item for skipped in _SKIPPED_8K_ITEMS):
            continue
        text = report[item]
        if text and str(text).strip():
            sections[item] = str(text)
    for exhibit in report.get_exhibits("EX-99"):
        if exhibit.document_type in _PRESS_RELEASE_TYPES:
            text = exhibit.text()
            if text and text.strip():
                sections["Press release"] = text
                break
    return sections


def compose(sections: dict[str, str], previous: dict[str, str] | None, company: str) -> str:
    """The text sent to the LLM. `previous=None` means there is nothing to compare with.

    Sections without changes are left out; the result is empty if nothing changed.
    """
    parts = []
    for name, text in sections.items():
        text = anonymize(text, company)
        before = anonymize((previous or {}).get(name, ""), company)
        if not before or not comparable(text, before):
            parts.append(f"## {name}: full text, no earlier version to compare with\n\n{text}")
            continue
        added, removed = changed_paragraphs(
            text, before, ignore_numbers=name == "Risk factors"
        )
        if added:
            parts.append(f"## {name}: new or changed passages\n\n" + "\n\n".join(added))
        if removed:
            parts.append(
                f"## {name}: passages of the earlier filing that are gone or were changed\n\n"
                + "\n\n".join(removed)
            )
    return "\n\n".join(parts)


class EdgarFilings:
    """New filings of a company and their text, through edgartools."""

    def __init__(self, company_factory=None):
        if company_factory is None:
            from stock_analysis.ai.fundamentals.point_in_time import require_edgar_identity

            require_edgar_identity()  # edgartools reads the same variable itself
            from edgar import Company

            company_factory = Company
        self._company = company_factory

    def since(self, ticker: str, first_day: date) -> list[FilingRef]:
        """Filings of the scored forms (with amendments) from `first_day` on, oldest first."""
        found = self._company(ticker).get_filings(
            form=list(FORMS),
            filing_date=f"{first_day.isoformat()}:",
            trigger_full_load=False,  # the most recent filings are enough here
        )
        refs = [_ref(ticker, filing) for filing in found or []]
        return sorted(refs, key=lambda ref: (ref.filing_date, ref.accession_no))

    def _previous(self, ref: FilingRef) -> FilingRef | None:
        earlier = self._company(ref.ticker).get_filings(form=[ref.base_form], amendments=False)
        return previous_comparable(ref, [_ref(ref.ticker, filing) for filing in earlier or []])

    def read(self, ref: FilingRef) -> FilingText:
        """Download `ref` (and the filing it is compared with) and build the scored text."""
        accepted = ref.source.header.acceptance_datetime
        if accepted is None:
            raise ValueError("EDGAR gives no acceptance time for this filing")
        # The submission header is in US Eastern time, without saying so
        accepted_at = accepted.replace(tzinfo=_EDGAR_TIME).astimezone(timezone.utc)

        previous = None
        if ref.base_form == "8-K":
            text = compose(_current_report_sections(ref.source), None, ref.company)
        else:
            sections = _periodic_sections(ref.source, ref.base_form)
            previous = self._previous(ref) if sections else None
            before = _periodic_sections(previous.source, ref.base_form) if previous else None
            text = compose(sections, before, ref.company)
        if len(text) > MAX_INPUT_CHARS:
            raise FilingTooLong(f"{len(text):,} characters, limit {MAX_INPUT_CHARS:,}")
        return FilingText(text, accepted_at, previous.accession_no if previous else None)
