"""Decide which survey year a question is about.

Mixing years is the quiet failure here. With no year selected, retrieval spans
every ingested year, so a question about BMI cites BMICAT_A from 2022 next to
HEIGHTTC_A from 2019, and a statistic has no single table to run against.

Rules, in priority order:

1. A single year named in the question wins ("... in 2021"). It is the most
   specific statement of intent, and it beats a stale year-selector value.
   Two or more different years are ambiguous, so none is inferred.
2. A codebook question naming no year searches every year, whatever the
   selector says. "What does NHIS measure" spans years, and the selector
   (2023 by default) hid every variable asked only in other years:
   SLPHOURS_A (2020, 2022), K6SPD_A (2021), SUPPORT_A (2020, 2021). Each
   citation then states the years its variable was asked.
3. Otherwise, for a statistics question, the year the researcher selected.
4. Otherwise, for a statistics question, the most recent year, flagged so
   the answer can say it assumed it.
"""

from __future__ import annotations

import re

from services.api.domain import SURVEY_YEARS_MAX, RouteIntent

_YEAR = re.compile(r"\b(20(?:1[7-9]|2[0-3]))\b")

#: Year assumed for a statistics question that names none.
DEFAULT_STATS_YEAR = SURVEY_YEARS_MAX

#: A range like "2017-2019", "2017–2019", or "2017 to 2019". Deliberately NOT
#: restricted to valid NHIS years (unlike _YEAR): a researcher comparing
#: "2023-2025" needs 2024 and 2025 recognised as requested, so the answer can
#: say plainly that NHIS has not released those years, rather than silently
#: dropping them and finding nothing to explain.
_YEAR_RANGE = re.compile(r"\b(\d{4})\s*(?:-|\u2013|to)\s*(\d{4})\b")
_ANY_FOUR_DIGIT_YEAR = re.compile(r"\b(\d{4})\b")

#: A range spanning more than this many years is almost certainly not a
#: survey-year range (e.g. "1000-2000 participants"), so it is ignored.
_MAX_RANGE_SPAN = 15


def years_asked_text(years: list[int]) -> str | None:
    """Prompt line stating which survey years a variable was asked in, so an
    answer can say "asked only in 2020 and 2021". None when unknown."""
    if not years:
        return None
    return "Asked in survey years: " + ", ".join(str(y) for y in sorted(years))


def infer_year(text: str) -> int | None:
    """The single survey year named in `text`, or None if zero or several."""
    years = {int(match) for match in _YEAR.findall(text or "")}
    return next(iter(years)) if len(years) == 1 else None


def infer_years(text: str) -> list[int]:
    """Every distinct year `text` mentions, expanding ranges, for detecting a
    cross-year comparison question.

    Unlike `infer_year`, this is not restricted to years NHIS actually
    covers — "2023-2025" must surface 2024 and 2025 even though neither is a
    real survey year, so the caller can explain their absence rather than
    silently ignoring them. A plain year appearing inside an already-matched
    range is not counted twice.
    """
    text = text or ""
    years: set[int] = set()
    consumed: list[tuple[int, int]] = []

    for match in _YEAR_RANGE.finditer(text):
        # Consumed regardless of whether it expands to years: "X-Y" was
        # written as one compound expression, so a rejected range (endpoints
        # outside a plausible year, or too wide, e.g. "1000-2000
        # participants") must not leak either endpoint through as a
        # standalone year.
        consumed.append(match.span())
        start, end = int(match.group(1)), int(match.group(2))
        if (
            1900 <= start <= 2099
            and 1900 <= end <= 2099
            and start <= end
            and end - start <= _MAX_RANGE_SPAN
        ):
            years.update(range(start, end + 1))

    for match in _ANY_FOUR_DIGIT_YEAR.finditer(text):
        if any(span_start <= match.start() < span_end for span_start, span_end in consumed):
            continue
        year = int(match.group(1))
        if 1900 <= year <= 2099:
            years.add(year)

    return sorted(years)


#: Wording that asks about every year without naming any: "over time",
#: "trend", "each year". "change" alone is not enough ("how did X change
#: when..." is often about one year), so it needs "over time" or years.
_TREND = re.compile(
    r"\b(?:over\s+time|over\s+the\s+years|trends?|each\s+(?:survey\s+)?year|"
    r"every\s+(?:survey\s+)?year|by\s+(?:survey\s+)?year|year[\s-]+(?:by|over|to)[\s-]+year|"
    r"across\s+(?:the\s+|all\s+)?(?:survey\s+)?years|annually)\b",
    re.IGNORECASE,
)
_SINCE = re.compile(r"\bsince\s+(\d{4})\b", re.IGNORECASE)
_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_PAST_N = re.compile(
    r"\b(?:past|last|previous|recent)\s+(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")\s+"
    r"(?:survey\s+)?years\b",
    re.IGNORECASE,
)


#: A "concept" that only restates who or when: every Sample Adult respondent
#: is 18 or older, and years are handled by the year logic, not by a
#: variable. Decomposition returns these ("age 18 years and older", "survey
#: year (2019-2023)"); searched as concepts they were cited as AGEP_A and
#: INTV_QRT and could turn a RELATED answer into MEASURED.
_SCOPE_ONLY = re.compile(
    r"^(?:(?:u\.?s\.?\s+)?(?:the\s+)?(?:adults?|adult\s+population|sample\s+adults?|respondents?)"
    r"(?:\s*\(?\s*(?:age[sd]?\s*)?18\s*(?:\+|years?\s*(?:and|or)\s*(?:older|over)|and\s+over|or\s+older)?\s*\)?)?"
    r"|(?:age[sd]?\s+)?18\s*(?:\+|years?(?:\s+of\s+age)?\s*(?:and|or)\s*(?:older|over))"
    r"|(?:survey|calendar|interview|data\s+collection)?\s*years?(?:\s+of\s+(?:interview|survey))?"
    r"(?:\s*\(?\s*\d{4}\s*(?:[-\u2010-\u2015]|to)\s*\d{4}\s*\)?)?"
    r"|time(?:\s+period)?|over\s+time|trends?(?:\s+over\s+time)?"
    r"|\d{4}(?:\s*(?:[-\u2010-\u2015]|to|vs\.?|versus|and)\s*\d{4})*"
    r"|(?:before|after|pre|post)[\s-]*(?:the\s+)?(?:pandemic|covid(?:-?19)?)"
    r"|(?:pre|post)[\s-]*\d{4}(?:\s+vs\.?\s+(?:pre|post)[\s-]*\d{4})?)$",
    re.IGNORECASE,
)


_YEAR_CONCEPT_LEAD = re.compile(
    r"(?:survey|calendar|interview|data\s+collection)\s+years?\b", re.IGNORECASE
)
_YEAR_QUALIFIERS = re.compile(
    r"[\s\d()\-\u2010-\u2015,./:]*"
    r"(?:(?:pre|post|vs\.?|versus|to|and|or|before|after|the|pandemic|covid)[\s\d()\-\u2010-\u2015,./:]*)*",
    re.IGNORECASE,
)


def is_scope_only(concept: str) -> bool:
    """True when a concept names only the population (adults) or a time
    (a year, a range, "survey year"), not something measured."""
    text = re.sub(r"[\u202f\u00a0]", " ", concept or "").strip().strip(".?").strip()
    text = re.sub(r"\s+", " ", text)
    if not text:
        return False
    if _SCOPE_ONLY.fullmatch(text):
        return True
    # "survey year 2022", "survey year (pre-2020 vs post-2020)": a year
    # concept followed only by years and comparison words.
    lead = _YEAR_CONCEPT_LEAD.match(text)
    return bool(lead) and bool(_YEAR_QUALIFIERS.fullmatch(text[lead.end():]))


def asks_for_several_years(text: str) -> bool:
    """Cheap check, before any database call, for a question about more than
    one year: two named years or a range, or "since 2020", "past 3 years",
    "over time", "trend", "each year"."""
    text = text or ""
    return (
        len(infer_years(text)) >= 2
        or bool(_SINCE.search(text) or _PAST_N.search(text) or _TREND.search(text))
    )


def requested_years(text: str, loaded: list[int]) -> list[int]:
    """Every survey year a question asks about, as a sorted list.

    - Named years and ranges: "2019 vs 2023", "2019 to 2023".
    - "since 2020": 2020 through the latest loaded year.
    - "past 3 years": the 3 most recent loaded years (survey data lags the
      calendar, so the latest survey years are what can be answered).
    - "over time", "trend", "each year" with fewer than two named years:
      every loaded year.

    Years outside `loaded` are kept, so the answer can say they are not
    available instead of silently dropping them.
    """
    text = text or ""
    years = set(infer_years(text))
    latest = max(loaded) if loaded else SURVEY_YEARS_MAX
    since = _SINCE.search(text)
    if since:
        start = int(since.group(1))
        if 1900 <= start <= latest:
            years |= set(range(start, latest + 1))
    past = _PAST_N.search(text)
    if past and loaded:
        raw = past.group(1).lower()
        n = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
        years |= set(sorted(loaded)[-n:])
    if _TREND.search(text) and len(years) < 2:
        years |= set(loaded)
    return sorted(years)


def resolve_year(
    text: str, selected: int | None, intent: RouteIntent | None
) -> tuple[int | None, bool]:
    """Return (year, assumed). `assumed` is True only for the default fallback."""
    mentioned = infer_year(text)
    if mentioned is not None:
        return mentioned, False
    if intent == "codebook":
        return None, False
    if selected is not None:
        return selected, False
    if intent in ("data", "both"):
        return DEFAULT_STATS_YEAR, True
    return None, False
