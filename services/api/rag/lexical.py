"""Text handling for the non-vector searches: variable names typed in a
question, and the words worth matching in keyword search.

Pure functions, no database access, so they are cheap to test exhaustively.
"""

from __future__ import annotations

import re

#: NHIS variable names contain an underscore: K6SPD_A, BMICAT_A, HHRESPSA_FLG.
#: Matched case-insensitively, since researchers also type "k6spd_a".
_UNDERSCORE_NAME = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*[A-Za-z0-9]\b")

#: A few variables have no underscore (REGION, URBRRL, INTV_QRT has one).
#: An all-capitals token of four or more characters is treated as a possible
#: name; one that is not a variable simply finds nothing in the lookup.
_CAPS_NAME = re.compile(r"\b[A-Z][A-Z0-9]{3,}\b")

#: All-capitals words that are never variable names, skipped to save a lookup.
_NOT_NAMES = frozenset({"NHIS", "NCHS", "CDC", "COVID", "COVID19", "SNAP", "CHIP"})


def variable_names_in(text: str) -> list[str]:
    """Tokens in `text` that look like NHIS variable names, upper-cased,
    in order of first appearance, without duplicates."""
    text = text or ""
    found: list[tuple[int, str]] = []
    for pattern in (_UNDERSCORE_NAME, _CAPS_NAME):
        for match in pattern.finditer(text):
            found.append((match.start(), match.group(0).upper()))
    names: list[str] = []
    for _, name in sorted(found):
        if name not in names and name not in _NOT_NAMES:
            names.append(name)
    return names


def is_variable_name(text: str) -> bool:
    """Whether `text` is nothing but a single variable name."""
    names = variable_names_in(text)
    return len(names) == 1 and names[0] == (text or "").strip().upper()


#: Words that appear in almost every question or every codebook entry. Postgres
#: full-text ranking has no inverse-document-frequency weighting, so a match
#: on "adults" or "survey" would count as much as a match on "veteran".
#: English stopwords ("the", "of", "how") are already removed by Postgres.
GENERIC_WORDS = frozenset(
    """
    nhis survey surveys measure measures measured measuring ask asks asked
    asking track tracks tracked record records recorded include includes
    capture captures captured question questions variable variables data
    adult adults people person persons respondent respondents population
    percent percentage percentages share proportion rate rates prevalence
    average mean weighted number many much common often level levels
    year years past current currently ever us u.s. american americans
    status type types kind kinds total among compare compared comparison
    differ differs difference differences vary varies change changed changes
    trend trends time times over whether anything something
    """.split()
)

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")


def keyword_terms(text: str) -> str:
    """The words of `text` worth matching, as one space-separated string for
    `plainto_tsquery`. Generic survey words are dropped; variable names are
    dropped too, because exact-name lookup handles them."""
    names = {name.lower() for name in variable_names_in(text)}
    words = [
        word
        for word in _WORD.findall(text or "")
        if word.lower() not in GENERIC_WORDS and word.lower() not in names
    ]
    return " ".join(words)
