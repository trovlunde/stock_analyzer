"""Text preparation: remove the company's name, find what changed since last time."""

import re

_COMPANY = "the company"
# Legal suffixes at the end of an EDGAR conformed name ("APPLE INC", "MERCK & CO /NJ/")
_SUFFIX = re.compile(
    r"(?:[\s,]+(?:inc|incorporated|corp|corporation|co|company|companies|ltd|limited|plc|"
    r"llc|lp|n\.?v|s\.?a|holdings?|group|the|&)\.?|\s*/[a-z ]+/?)$",
    re.IGNORECASE,
)
_LISTING = re.compile(
    r"((?:NYSE|New York Stock Exchange|NASDAQ)[^():;\n]{0,40}:\s*)[A-Z][A-Z.\-]{0,5}\b",
    re.IGNORECASE,
)
# A section this much shorter or longer than last time was reported in another way
# (for example only by reference), so a diff would show everything as changed.
_COMPARABLE_LENGTH_RATIO = 5
_ALWAYS_COMPARABLE_CHARS = 2000


def core_name(company: str) -> str:
    """Company name without legal suffixes: "APPLE INC" -> "APPLE"."""
    name = company.strip()
    while True:
        shorter = _SUFFIX.sub("", name).strip(" ,.")
        if shorter == name or len(shorter) < 2:
            return name
        name = shorter


def anonymize(text: str, company: str) -> str:
    """Replace the company's name, and its ticker next to an exchange name.

    A one-word name is only replaced where it is written with a capital letter, so
    "target" survives in a filing by Target. This makes it harder for the LLM to
    recall what happened to the company; brand and people names still give it away.
    """
    core = core_name(company)
    words = r"\s+".join(re.escape(word) for word in core.split())
    single_word = len(core.split()) == 1

    def replace(match: re.Match) -> str:
        if single_word and match.group("name") == match.group("name").lower():
            return match.group(0)
        return _COMPANY

    text = re.sub(
        rf"(?<!\w)(?P<name>{words})(?!\w)"
        r"(?:,?\s+(?:Inc|Incorporated|Corp|Corporation|Company|Ltd|Limited|plc)\b\.?)?",
        replace,
        text,
        flags=re.IGNORECASE,
    )
    return _LISTING.sub(r"\1[ticker]", text)


def normalize(text: str) -> str:
    """Lower case, single spaces, plain quotes and dashes: for comparing wording."""
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
    return re.sub(r"\s+", " ", text).strip().lower()


def paragraphs(text: str) -> list[str]:
    """Blocks separated by blank lines that contain at least one letter."""
    blocks = (re.sub(r"[ \t]+", " ", block).strip() for block in re.split(r"\n\s*\n", text))
    return [block for block in blocks if re.search(r"[A-Za-z]", block)]


def comparable(current: str, previous: str) -> bool:
    """False when the two versions differ so much in length that a diff is meaningless."""
    shorter, longer = sorted((len(current), len(previous)))
    return longer <= _ALWAYS_COMPARABLE_CHARS or longer <= shorter * _COMPARABLE_LENGTH_RATIO


def changed_paragraphs(
    current: str, previous: str, *, ignore_numbers: bool = False
) -> tuple[list[str], list[str]]:
    """Paragraphs only in `current` and paragraphs only in `previous`.

    `ignore_numbers` treats paragraphs that differ only in digits as unchanged
    (rolled-forward dates and amounts in risk factors).
    """

    def key(paragraph: str) -> str:
        text = normalize(paragraph)
        return re.sub(r"\d[\d.,]*", "#", text) if ignore_numbers else text

    now, before = paragraphs(current), paragraphs(previous)
    now_keys, before_keys = {key(p) for p in now}, {key(p) for p in before}
    return (
        [p for p in now if key(p) not in before_keys],
        [p for p in before if key(p) not in now_keys],
    )
