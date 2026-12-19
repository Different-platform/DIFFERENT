"""Schema assertions (Task 2.7, Requirement 20.1, Requirement 5.1/5.2).

These guard properties that are easy to break with a careless migration and
expensive to discover later — a non-nullable user_id would block the no-auth
requirement, and an integer code column would silently truncate fractional
sentinels like BMI_A's 99.9.
"""

from __future__ import annotations

import pytest

from services.api.tests.conftest import requires_db

pytestmark = [pytest.mark.integration, requires_db]


def test_conversations_user_id_is_nullable_uuid(db_conn):
    """Req 20.1: reserved for future auth, but no login in this version."""
    with db_conn.cursor() as cur:
        cur.execute(
            """
            SELECT data_type, is_nullable
            FROM information_schema.columns
            WHERE table_name = 'conversations' AND column_name = 'user_id'
            """
        )
        row = cur.fetchone()

    assert row is not None, "conversations.user_id is missing"
    data_type, is_nullable = row
    assert data_type == "uuid"
    assert is_nullable == "YES"


def test_value_label_code_accepts_fractional_sentinel(db_conn):
    """A numeric code column must hold BMI_A's 99.9 without truncation.

    design.md specifies `int` here; that would store 99.9 as 99 and the SQL
    verifier would then compare against the wrong sentinel.
    """
    with db_conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO codebook_variables
                (survey_year, variable_name, description, page, source_era)
            VALUES (2023, '_TEST_BMI', 'test', 1, '2019plus')
            RETURNING id
            """
        )
        variable_id = cur.fetchone()[0]
        cur.execute(
            """
            INSERT INTO value_labels (variable_id, code, label, is_sentinel)
            VALUES (%s, 99.9, 'Unknown', true)
            RETURNING code
            """,
            (variable_id,),
        )
        stored = cur.fetchone()[0]

    assert float(stored) == pytest.approx(99.9), "fractional sentinel was truncated"


def test_same_code_holds_opposite_sentinel_verdicts(db_conn):
    """Req 5.1: sentinel status is per variable, never a global rule.

    Code 7 is a real racial category on HISPALLP_A and a sentinel elsewhere.
    The schema must permit both simultaneously.
    """
    with db_conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO codebook_variables
                (survey_year, variable_name, description, page, source_era)
            VALUES (2023, '_TEST_HISP', 'race', 31, '2019plus'),
                   (2023, '_TEST_OTHER', 'other', 50, '2019plus')
            RETURNING id, variable_name
            """
        )
        ids = {name: vid for vid, name in cur.fetchall()}

        cur.execute(
            """
            INSERT INTO value_labels (variable_id, code, label, is_sentinel)
            VALUES (%s, 7, 'Other single and multiple races', false),
                   (%s, 7, 'Refused', true)
            """,
            (ids["_TEST_HISP"], ids["_TEST_OTHER"]),
        )

        cur.execute(
            """
            SELECT cv.variable_name, vl.is_sentinel
            FROM value_labels vl
            JOIN codebook_variables cv ON cv.id = vl.variable_id
            WHERE vl.code = 7 AND cv.variable_name LIKE '_TEST_%%'
            """
        )
        verdicts = dict(cur.fetchall())

    assert verdicts["_TEST_HISP"] is False
    assert verdicts["_TEST_OTHER"] is True


def test_value_labels_cascade_on_variable_delete(db_conn):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO codebook_variables
                (survey_year, variable_name, description, page, source_era)
            VALUES (2023, '_TEST_CASCADE', 'test', 1, '2019plus')
            RETURNING id
            """
        )
        variable_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO value_labels (variable_id, code, label, is_sentinel)"
            " VALUES (%s, 1, 'Yes', false)",
            (variable_id,),
        )
        cur.execute(
            "DELETE FROM codebook_variables WHERE id = %s", (variable_id,)
        )
        cur.execute(
            "SELECT count(*) FROM value_labels WHERE variable_id = %s",
            (variable_id,),
        )
        assert cur.fetchone()[0] == 0


def test_generated_tsv_column_is_populated(db_conn):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO codebook_variables
                (survey_year, variable_name, description, question_text,
                 keywords, page, source_era)
            VALUES (2023, '_TEST_TSV', 'Body mass index', 'Derived value',
                    'bmi obesity', 88, '2019plus')
            RETURNING tsv::text
            """
        )
        tsv = cur.fetchone()[0]

    assert tsv, "generated tsv column did not populate"
    assert "bmi" in tsv or "bodi" in tsv


def test_source_era_rejects_unknown_value(db_conn):
    import psycopg

    with db_conn.cursor() as cur:
        with pytest.raises(psycopg.errors.CheckViolation):
            cur.execute(
                """
                INSERT INTO codebook_variables
                    (survey_year, variable_name, description, page, source_era)
                VALUES (2023, '_TEST_ERA', 'test', 1, 'not_a_real_era')
                """
            )


def test_retrieval_excludes_design_variables(db_conn):
    """Weights, design vars, and record ids must never be retrieval candidates.

    A researcher never asks "does NHIS measure WTFA_A?"; surfacing the weight
    as a candidate flips the presence judge and makes the weight the headline
    "measure". The exclusion is enforced in the search SQL, so a plain query
    (here with a zero vector, no embedder needed) must return none of them.
    """
    from services.api.store import vector_store

    hits = vector_store.search_variables(
        db_conn, [0.0] * 768, survey_year=2023, limit=50
    )
    names = {h.variable_name for h in hits}
    leaked = names & set(vector_store.NON_SUBSTANTIVE_VARIABLES)
    assert leaked == set(), f"design variables leaked into retrieval: {leaked}"


def test_retrieval_excludes_administrative_flags(db_conn):
    """LSROTATE_FLG (2021 only) ranked first for "loneliness" and was offered
    as the closest related item. No *_FLG variable may be a candidate, at any
    position, while *FLG_A data-processing flags stay searchable."""
    from services.api.store import vector_store

    total = db_conn.execute(
        "SELECT count(*) FROM codebook_variables WHERE survey_year = 2021"
    ).fetchone()[0]
    hits = vector_store.search_variables(
        db_conn, [1.0] + [0.0] * 767, survey_year=2021, limit=total
    )
    names = {h.variable_name for h in hits}
    assert not {n for n in names if n.endswith("_FLG")}
    assert "IMPINCFLG_A" in names


@pytest.mark.parametrize("year", [2019, 2020, 2021, 2022, 2023])
def test_year_filtered_search_returns_the_requested_number_of_rows(db_conn, year):
    """A year filter must not shrink the candidate list.

    Without iterative scan, HNSW picks its nearest candidates across all years
    and then filters, so a request for 10 variables returned 6-7 and dropped
    relevant ones (for example the height variable needed to derive BMI).
    """
    from services.api.store import vector_store

    probe = [1.0] + [0.0] * 767
    hits = vector_store.search_variables(db_conn, probe, survey_year=year, limit=10)
    assert len(hits) == 10
    assert {h.survey_year for h in hits} == {year}


def test_years_for_variables_reports_partial_availability(db_conn):
    from services.api.store import vector_store

    years = vector_store.years_for_variables(
        db_conn, ["SUPPORT_A", "K6SPD_A", "AGEP_A", "NOT_A_VARIABLE"]
    )
    assert years["SUPPORT_A"] == [2020, 2021]
    assert years["K6SPD_A"] == [2021]
    assert years["AGEP_A"] == [2019, 2020, 2021, 2022, 2023]
    assert "NOT_A_VARIABLE" not in years


def test_keyword_search_finds_rare_words_and_respects_exclusions(db_conn):
    from services.api.store import vector_store

    probe = [1.0] + [0.0] * 767
    hits = vector_store.search_keywords(
        db_conn, {"opioid": 5.0}, probe, survey_year=2020, limit=20
    )
    names = [h.variable_name for h in hits]
    assert "OPD12M_A" in names
    assert {h.survey_year for h in hits} == {2020}
    assert all(-1.0 <= h.similarity <= 1.0 for h in hits)
    assert vector_store.search_keywords(db_conn, {}, probe) == []
    flagged = vector_store.search_keywords(
        db_conn, {"rotat": 5.0}, probe, survey_year=2021, limit=50
    )
    assert "LSROTATE_FLG" not in {h.variable_name for h in flagged}


def test_named_variables_are_found_outside_the_selected_year(db_conn):
    from services.api.store import vector_store

    hits = vector_store.get_variables_by_name(
        db_conn, ["k6spd_a", "BMICAT_A", "NOT_A_VARIABLE", "LSROTATE_FLG"], survey_year=2023
    )
    assert [(h.variable_name, h.survey_year) for h in hits] == [
        ("K6SPD_A", 2021),
        ("BMICAT_A", 2023),
    ]
    assert hits[0].value_labels


def test_lexeme_statistics_match_the_stored_text(db_conn):
    from services.api.store import vector_store

    total, frequencies = vector_store.lexeme_frequencies(db_conn)
    assert total >= 3000
    assert 0 < frequencies["veteran"] < frequencies["health"]
    assert vector_store.lexemes_of(db_conn, "the veterans' poverty") == ["poverti", "veteran"]
