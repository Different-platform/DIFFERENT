"""Which survey year a question is about (rag/scope.py)."""

from __future__ import annotations

import pytest

from services.api.rag.scope import (
    DEFAULT_STATS_YEAR,
    infer_year,
    infer_years,
    resolve_year,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What is the average age in 2021?", 2021),
        ("BMI for adults in 2023", 2023),
        ("compare 2019 and 2023", None),  # two years: ambiguous, infer nothing
        ("average age of adults", None),
        ("since 1999", None),  # outside the covered range
        ("2019 2019", 2019),  # the same year twice is still one year
    ],
)
def test_infer_year(text, expected):
    assert infer_year(text) == expected


def test_year_in_question_beats_selector():
    assert resolve_year("average age in 2021", 2023, "data") == (2021, False)


def test_selector_used_when_question_names_no_year():
    assert resolve_year("average age", 2020, "data") == (2020, False)


def test_statistics_question_defaults_to_latest_year_and_says_so():
    assert resolve_year("average age", None, "data") == (DEFAULT_STATS_YEAR, True)
    assert resolve_year("average age", None, "both") == (DEFAULT_STATS_YEAR, True)


def test_codebook_question_stays_cross_year():
    assert resolve_year("how is food insecurity measured", None, "codebook") == (
        None,
        False,
    )


# --- infer_years: detecting a cross-year comparison question ---------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What is the average age in 2021?", [2021]),
        ("compare 2019 and 2023", [2019, 2023]),
        ("2017-2019 versus 2023-2025", [2017, 2018, 2019, 2023, 2024, 2025]),
        ("2017 to 2019", [2017, 2018, 2019]),
        ("2017\u20132019", [2017, 2018, 2019]),  # en dash
        ("average age of adults", []),
        ("1000-2000 participants were surveyed", []),  # span too wide, not years
        ("2019 2019", [2019]),  # repeated mention, counted once
    ],
)
def test_infer_years(text, expected):
    assert infer_years(text) == expected


def test_infer_years_does_not_double_count_a_year_inside_a_range():
    # "2019" appears both as the range's start and would otherwise also match
    # the bare-year pattern; it must be counted once.
    assert infer_years("from 2019-2021, was there a change since 2019?") == [
        2019, 2020, 2021,
    ]


def test_infer_years_includes_years_nhis_has_not_released():
    """2024/2025 are not valid NHIS years at all, but must still be surfaced
    so the caller can explain their absence rather than silently dropping
    the researcher's actual request."""
    years = infer_years("comparing 2023 to 2025")
    assert 2025 in years


# --- the year selector and general (codebook) questions --------------------


def test_codebook_question_ignores_the_year_selector():
    """"Does NHIS ask about sleep duration?" with the selector on 2023 hid
    SLPHOURS_A (asked in 2020 and 2022) and came back ABSENT. What the survey
    measures is a question about every year."""
    assert resolve_year("Does NHIS ask about sleep duration?", 2023, "codebook") == (
        None,
        False,
    )


def test_codebook_question_still_honours_a_year_it_names():
    assert resolve_year("Was sleep duration asked in 2021?", 2023, "codebook") == (
        2021,
        False,
    )


def test_statistics_question_still_uses_the_selector():
    assert resolve_year("average sleep duration", 2022, "data") == (2022, False)
    assert resolve_year("average sleep duration", 2022, "both") == (2022, False)


def test_prompts_state_the_years_a_variable_was_asked():
    from services.api.domain import Hit
    from services.api.rag import generate, judge
    from services.api.rag.scope import years_asked_text

    hit = Hit(variable_name="SUPPORT_A", survey_year=2021, page=1, similarity=0.5,
              years_available=[2021, 2020])
    line = "Asked in survey years: 2020, 2021"
    assert years_asked_text(hit.years_available) == line
    assert years_asked_text([]) is None
    assert line in judge.format_candidates([hit])
    assert line in generate.format_context([hit])
    assert sorted(hit.to_citation().to_dict()["years"]) == [2020, 2021]


# --- several years: trend words, "since", "past N years" -------------------

LOADED = [2019, 2020, 2021, 2022, 2023]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How has smoking changed over time?", LOADED),
        ("trends in obesity", LOADED),
        ("average age for each survey year", LOADED),
        ("uninsured rate by year", LOADED),
        ("smoking since 2021", [2021, 2022, 2023]),
        ("BMI over the past 3 years", [2021, 2022, 2023]),
        ("BMI in the last two years", [2022, 2023]),
        ("compare 2019 and 2023", [2019, 2023]),
        ("obesity from 2019 to 2023 by race", LOADED),
        ("2023-2025 trends", [2023, 2024, 2025]),
        ("average age in 2021", [2021]),
        ("how did smoking change when prices rose?", []),
    ],
)
def test_requested_years(text, expected):
    from services.api.rag.scope import requested_years

    assert requested_years(text, LOADED) == expected


@pytest.mark.parametrize(
    ("text", "several"),
    [
        ("over time", True),
        ("since 2020", True),
        ("past 5 years", True),
        ("2019 vs 2023", True),
        ("in 2021", False),
        ("average age", False),
    ],
)
def test_asks_for_several_years(text, several):
    from services.api.rag.scope import asks_for_several_years

    assert asks_for_several_years(text) is several


@pytest.mark.parametrize(
    "concept",
    ["age 18 years and older", "age 18\u202fyears or older", "adult (age 18+)", "U.S. adults",
     "survey year", "survey year (2019\u20112023)", "survey year 2022", "2017-2019",
     "survey year (pre-2020 vs post-2020)", "before the pandemic"],
)
def test_scope_only_concepts(concept):
    from services.api.rag.scope import is_scope_only

    assert is_scope_only(concept)


@pytest.mark.parametrize(
    "concept",
    ["age", "age group", "older adults", "year of diagnosis", "years since quitting smoking",
     "veteran status", "serious psychological distress", "telehealth use"],
)
def test_measured_concepts_are_kept(concept):
    from services.api.rag.scope import is_scope_only

    assert not is_scope_only(concept)


def test_all_scope_only_falls_back_to_the_question():
    from services.api.rag.retrieval import build_concepts

    assert build_concepts("q?", ["survey year", "adults"]) == ["q?"]
    assert build_concepts("q?", ["food insecurity", "survey year"]) == ["food insecurity"]
