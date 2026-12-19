"""Variable-name detection and keyword terms (rag/lexical.py)."""

from __future__ import annotations

import pytest

from services.api.rag import lexical


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Compare the average value of K6SPD_A over each survey year", ["K6SPD_A"]),
        ("is k6spd_a asked every year?", ["K6SPD_A"]),
        ("FDSCAT4_A or FDSCAT3_A, and FDSCAT4_A again", ["FDSCAT4_A", "FDSCAT3_A"]),
        ("broken down by REGION", ["REGION"]),
        ("broken down by region", []),
        ("after the COVID19 pandemic", []),
        ("Does NHIS measure BMI?", []),
        ("SNAP benefits", []),
        ("", []),
    ],
)
def test_variable_names_in(text, expected):
    assert lexical.variable_names_in(text) == expected


def test_is_variable_name():
    assert lexical.is_variable_name("K6SPD_A")
    assert lexical.is_variable_name(" k6spd_a ")
    assert not lexical.is_variable_name("average K6SPD_A")
    assert not lexical.is_variable_name("veteran status")


def test_keyword_terms_drop_generic_words_and_variable_names():
    assert lexical.keyword_terms("Does NHIS ask about veteran status?") == "Does about veteran"
    assert "K6SPD_A" not in lexical.keyword_terms("average K6SPD_A by sex")
    assert lexical.keyword_terms("What percentage of adults?") == "What of"
