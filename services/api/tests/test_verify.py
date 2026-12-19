"""SQL verifier tests (Requirements 6.1, 6.2, 6.3).

SAFETY-CRITICAL. Task 10.3 (Property 6) and Task 10.4 (hand-written fragment
tests). The verifier is pure, so none of this needs a database.

The fixture codebook mirrors the real HISPALLP_A entry — code 7 is the real
"Other single and multiple races" category, 97/98/99 are the sentinels. The
exact mistake the verifier exists to catch is SQL that writes `77`/`88`/`99`
or `7,8,9`-as-sentinels against this variable.
"""

from __future__ import annotations

from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from services.api.rag.verify import Problem, check

CODEBOOK = {
    "hispallp_a": frozenset(Decimal(c) for c in (1, 2, 3, 4, 5, 6, 7, 97, 98, 99)),
    "smkev_a": frozenset(Decimal(c) for c in (1, 2, 7, 8, 9)),
    "bmicat_a": frozenset(Decimal(str(c)) for c in ("1", "2", "3", "4", "9.9")),
}


def kinds(problems: list[Problem]) -> set[str]:
    return {p.kind for p in problems}


# ---------------------------------------------------------------------------
# Task 10.4 — hand-written fragments: IN / NOT IN / = / BETWEEN
# ---------------------------------------------------------------------------
def test_equality_with_defined_code_passes():
    sql = "SELECT count(*) FROM survey_2023 WHERE HISPALLP_A = 7"
    assert check(sql, CODEBOOK) == []


def test_equality_with_undefined_code_fails():
    sql = "SELECT count(*) FROM survey_2023 WHERE HISPALLP_A = 77"
    problems = check(sql, CODEBOOK)
    assert kinds(problems) == {"unknown_code"}
    assert problems[0].column == "HISPALLP_A"
    assert problems[0].code == "77"


def test_not_in_with_invented_sentinels_fails():
    """The canonical failure: real sentinels are 97/98/99, model wrote 77/88/99."""
    sql = "SELECT avg(x) FROM survey_2023 WHERE HISPALLP_A NOT IN (77, 88, 99)"
    problems = check(sql, CODEBOOK)
    bad = {p.code for p in problems if p.kind == "unknown_code"}
    assert bad == {"77", "88"}  # 99 is a real sentinel, so it is fine


def test_in_list_all_defined_passes():
    sql = "SELECT count(*) FROM survey_2023 WHERE HISPALLP_A IN (1, 2, 3, 7)"
    assert check(sql, CODEBOOK) == []


def test_in_list_one_undefined_fails():
    sql = "SELECT count(*) FROM survey_2023 WHERE HISPALLP_A IN (1, 2, 42)"
    problems = check(sql, CODEBOOK)
    assert kinds(problems) == {"unknown_code"}
    assert {p.code for p in problems} == {"42"}


def test_between_with_defined_endpoints_passes():
    sql = "SELECT count(*) FROM survey_2023 WHERE HISPALLP_A BETWEEN 1 AND 7"
    assert check(sql, CODEBOOK) == []


def test_between_with_undefined_endpoint_fails():
    sql = "SELECT count(*) FROM survey_2023 WHERE HISPALLP_A BETWEEN 1 AND 50"
    problems = check(sql, CODEBOOK)
    assert {p.code for p in problems} == {"50"}


def test_reversed_comparison_is_checked():
    sql = "SELECT count(*) FROM survey_2023 WHERE 77 = HISPALLP_A"
    assert kinds(check(sql, CODEBOOK)) == {"unknown_code"}


def test_fractional_sentinel_code_is_defined():
    sql = "SELECT avg(BMICAT_A) FROM survey_2023 WHERE BMICAT_A != 9.9"
    assert check(sql, CODEBOOK) == []


# ---------------------------------------------------------------------------
# Statement-shape guards
# ---------------------------------------------------------------------------
def test_write_statement_is_rejected():
    assert "forbidden_statement" in kinds(check("DELETE FROM survey_2023", CODEBOOK))


def test_drop_is_rejected():
    assert "forbidden_statement" in kinds(
        check("SELECT 1; DROP TABLE survey_2023", CODEBOOK)
    )


def test_multiple_statements_rejected():
    problems = check("SELECT 1 FROM survey_2023; SELECT 2 FROM survey_2023", CODEBOOK)
    assert "multiple_statements" in kinds(problems)


def test_non_select_rejected():
    assert "not_a_select" in kinds(check("EXPLAIN SELECT 1", CODEBOOK))


def test_cte_select_allowed():
    sql = (
        "WITH t AS (SELECT HISPALLP_A FROM survey_2023 WHERE HISPALLP_A = 1) "
        "SELECT count(*) FROM t"
    )
    assert check(sql, CODEBOOK) == []


def test_empty_query_is_a_problem():
    assert kinds(check("   ", CODEBOOK)) == {"empty"}


def test_clean_query_has_no_false_positive():
    sql = "SELECT count(*) FROM survey_2023 WHERE HISPALLP_A = 1"
    assert check(sql, CODEBOOK) == []


def test_comment_smuggled_write_is_stripped():
    sql = (
        "SELECT count(*) FROM survey_2023 -- DELETE FROM survey_2023\n"
        "WHERE HISPALLP_A = 1"
    )
    assert check(sql, CODEBOOK) == []


def test_uncoded_design_columns_are_not_checked():
    sql = "SELECT avg(WTFA_A) FROM survey_2023 WHERE survey_year = 2023 AND WTFA_A > 0"
    assert check(sql, CODEBOOK) == []


# ---------------------------------------------------------------------------
# Property 6: SQL verifier correctness
# ---------------------------------------------------------------------------
@given(codes=st.lists(st.integers(min_value=0, max_value=200), min_size=1, max_size=6))
def test_property_6_verifier_accepts_iff_all_codes_defined(codes):
    """Feature: differ-platform, Property 6: SQL verifier correctness.

    For a query referencing a set of codes against a known column, check()
    returns no unknown_code problem iff every referenced code is a defined
    value label for that column.
    """
    code_list = ", ".join(str(c) for c in codes)
    sql = f"SELECT count(*) FROM survey_2023 WHERE HISPALLP_A IN ({code_list})"
    problems = check(sql, CODEBOOK)
    unknown = {p.code for p in problems if p.kind == "unknown_code"}

    expected_unknown = {
        str(c) for c in codes if Decimal(c) not in CODEBOOK["hispallp_a"]
    }
    assert unknown == expected_unknown
    all_defined = all(Decimal(c) in CODEBOOK["hispallp_a"] for c in codes)
    assert (unknown == set()) is all_defined


# ---------------------------------------------------------------------------
# Missing-data exclusion (derived measures such as BMI depend on this)
# ---------------------------------------------------------------------------
SENTINELS = {
    "heighttc_a": frozenset(Decimal(c) for c in (96, 97, 98, 99)),
    "weightlbtc_a": frozenset(Decimal(c) for c in (996, 997, 998, 999)),
    "bmicat_a": frozenset({Decimal(9)}),
}
FULL = {
    **SENTINELS,
    "bmicat_a": frozenset(Decimal(c) for c in (1, 2, 3, 4, 9)),
}

BMI_OK = (
    "SELECT SUM(703.0 * WEIGHTLBTC_A / (HEIGHTTC_A * HEIGHTTC_A) * WTFA_A) "
    "/ SUM(WTFA_A) AS weighted_mean_bmi FROM survey_2023 "
    "WHERE HEIGHTTC_A NOT IN (96, 97, 98, 99) "
    "AND WEIGHTLBTC_A NOT IN (996, 997, 998, 999)"
)


def test_derived_measure_excluding_all_missing_codes_passes():
    assert check(BMI_OK, FULL, SENTINELS) == []


def test_derived_measure_forgetting_a_column_is_rejected():
    """The failure this guards: BMI averaged over raw weights including 999."""
    sql = BMI_OK.replace(
        " AND WEIGHTLBTC_A NOT IN (996, 997, 998, 999)", ""
    )
    problems = check(sql, FULL, SENTINELS)
    assert [p.kind for p in problems] == ["sentinel_not_excluded"]
    assert problems[0].column == "WEIGHTLBTC_A"


def test_partial_exclusion_is_rejected():
    sql = BMI_OK.replace("(996, 997, 998, 999)", "(999)")
    problems = check(sql, FULL, SENTINELS)
    assert {p.column for p in problems} == {"WEIGHTLBTC_A"}


def test_not_equal_chain_counts_as_exclusion():
    sql = (
        "SELECT SUM(BMICAT_A * WTFA_A) / SUM(WTFA_A) FROM survey_2023 "
        "WHERE BMICAT_A != 9"
    )
    assert check(sql, FULL, SENTINELS) == []


def test_filtering_to_one_substantive_category_counts_as_exclusion():
    sql = "SELECT SUM(WTFA_A) FROM survey_2023 WHERE BMICAT_A = 4"
    assert check(sql, FULL, SENTINELS) == []


def test_case_expression_alone_does_not_exclude_anything():
    """CASE picks a numerator; it filters no rows, so the denominator is dirty."""
    sql = (
        "SELECT SUM(CASE WHEN BMICAT_A = 4 THEN WTFA_A ELSE 0 END) / SUM(WTFA_A) "
        "AS proportion FROM survey_2023"
    )
    problems = check(sql, FULL, SENTINELS)
    assert [p.kind for p in problems] == ["sentinel_not_excluded"]


def test_share_in_category_with_clean_denominator_passes():
    sql = (
        "SELECT SUM(CASE WHEN BMICAT_A = 4 THEN WTFA_A ELSE 0 END) / SUM(WTFA_A) "
        "AS proportion FROM survey_2023 WHERE BMICAT_A NOT IN (9)"
    )
    assert check(sql, FULL, SENTINELS) == []


def test_column_not_used_needs_no_exclusion():
    sql = "SELECT SUM(WTFA_A) FROM survey_2023 WHERE BMICAT_A NOT IN (9)"
    assert check(sql, FULL, SENTINELS) == []


def test_without_sentinels_argument_behaviour_is_unchanged():
    sql = "SELECT SUM(WTFA_A) / COUNT(*) FROM survey_2023 WHERE BMICAT_A > 0"
    assert "sentinel_not_excluded" not in {p.kind for p in check(sql, FULL)}


# --- table and year checks (Phase 8) ------------------------------------------

YEARS = {"k6spd_a": [2021], "agep_a": [2019, 2020, 2021, 2022, 2023]}


def _kinds(sql, **kwargs):
    return [p.kind for p in check(sql, {}, table="survey_2023", **kwargs)]


def test_query_must_read_its_own_table():
    assert _kinds("SELECT SUM(AGEP_A * WTFA_A) / SUM(WTFA_A) FROM survey_2023") == []
    assert _kinds("SELECT AVG(AGEP_A) FROM survey_2021") == ["wrong_table", "no_survey_table"]


def test_a_constant_with_no_table_is_not_a_verified_figure():
    """"SELECT 28.03" has no codes to check and would otherwise pass."""
    assert _kinds("SELECT 28.03 AS weighted_mean") == ["no_survey_table", "constant_column"]


def test_other_tables_cannot_be_read():
    assert "wrong_table" in _kinds("SELECT question FROM query_log")
    assert "wrong_table" in _kinds(
        "SELECT a.AGEP_A FROM survey_2023 a JOIN public.messages m ON true"
    )


def test_ctes_subqueries_and_functions_are_not_tables():
    assert _kinds("WITH t AS (SELECT AGEP_A FROM survey_2023) SELECT AVG(AGEP_A) FROM t") == []
    assert _kinds(
        "SELECT C, SUM(WTFA_A) / (SELECT SUM(WTFA_A) FROM survey_2023) FROM survey_2023 GROUP BY C"
    ) == []
    assert _kinds("SELECT EXTRACT(YEAR FROM now()) FROM survey_2023") == []


def test_a_variable_not_asked_that_year_is_named_with_its_years():
    problems = check(
        "SELECT AVG(K6SPD_A) FROM survey_2023", {}, table="survey_2023",
        variable_years=YEARS, year=2023,
    )
    assert [p.message for p in problems] == ["K6SPD_A was not asked in 2023; it was asked in 2021."]


def test_table_and_year_checks_are_off_unless_asked_for():
    assert check("SELECT 1", {}) == []


def test_a_typed_in_number_cannot_be_a_result_column():
    """"SELECT 2023 AS year ... FROM survey_2020" labelled 2020's figure 2023."""
    assert _kinds("SELECT 2023 AS year, AVG(AGEP_A) FROM survey_2023") == ["constant_column"]
    assert _kinds("SELECT AVG(AGEP_A) FROM survey_2023 UNION SELECT 99 FROM survey_2023") == [
        "constant_column"
    ]


def test_constants_inside_expressions_ctes_and_subqueries_are_allowed():
    assert _kinds(
        "SELECT SUM(CASE WHEN C = 1 THEN WTFA_A ELSE 0 END) / SUM(WTFA_A) AS p FROM survey_2023"
    ) == []
    assert _kinds(
        "WITH t AS (SELECT 1 AS one, AGEP_A FROM survey_2023) SELECT AVG(AGEP_A) FROM t"
    ) == []
    assert _kinds("SELECT SUM(703.0 * W / (H * H) * WTFA_A) / SUM(WTFA_A) AS m FROM survey_2023") == []


# --- measured values and averages of codes ------------------------------------

from decimal import Decimal  # noqa: E402

from services.api.domain import Hit, ValueLabel  # noqa: E402
from services.api.rag.verify import (  # noqa: E402
    categorical_from_hits,
    codebook_from_hits,
    sentinels_from_hits,
)


def _hit(name, labels, continuous=False):
    return Hit(
        variable_name=name, survey_year=2021, page=1, similarity=0.5, is_continuous=continuous,
        value_labels=[ValueLabel(code=Decimal(c), label=l, is_sentinel=s) for c, l, s in labels],
    )


AGEP = _hit("AGEP_A", [(85, "85+", False), (97, "Refused", True), (98, "NA", True), (99, "DK", True)], True)
K6 = _hit("K6SPD_A", [(1, "Distress", False), (2, "No distress", False), (8, "NA", True)])


def _year_check(sql):
    hits = [AGEP, K6]
    return [
        p.kind
        for p in check(
            sql,
            codebook_from_hits(hits, 2021),
            sentinels_from_hits(hits, 2021),
            table="survey_2021",
            categorical=categorical_from_hits(hits, 2021),
        )
    ]


def test_a_range_on_a_measured_value_is_not_an_unknown_code():
    """'Code 18 is not a defined value for AGEP_A' blocked a valid query."""
    assert _year_check(
        "SELECT SUM(AGEP_A * WTFA_A) / SUM(WTFA_A) FROM survey_2021 "
        "WHERE AGEP_A >= 18 AND AGEP_A NOT IN (97, 98, 99)"
    ) == []


def test_missing_codes_of_a_measured_value_must_still_be_excluded():
    assert _year_check(
        "SELECT SUM(AGEP_A * WTFA_A) / SUM(WTFA_A) FROM survey_2021 WHERE AGEP_A >= 65"
    ) == ["sentinel_not_excluded"]


def test_an_average_of_answer_codes_is_rejected():
    assert _year_check(
        "SELECT SUM(K6SPD_A * WTFA_A) / SUM(WTFA_A) FROM survey_2021 WHERE K6SPD_A NOT IN (8)"
    ) == ["mean_of_codes"]
    assert _year_check("SELECT AVG(K6SPD_A) FROM survey_2021 WHERE K6SPD_A NOT IN (8)") == [
        "mean_of_codes"
    ]


def test_a_share_in_a_category_is_fine():
    assert _year_check(
        "SELECT SUM(CASE WHEN K6SPD_A = 1 THEN WTFA_A ELSE 0 END) / SUM(WTFA_A) "
        "FROM survey_2021 WHERE K6SPD_A NOT IN (8)"
    ) == []
