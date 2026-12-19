"""pgvector search over the codebook (Requirement 1.1, 1.4).

Retrieval is a SQL query of about fifteen lines, which is exactly why this
project does not wrap it in a framework — when a retrieval result looks wrong,
the query is right here to read.
"""

from __future__ import annotations

import logging
from decimal import Decimal

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from services.api.config import settings
from services.api.domain import Hit, SectionHit, ValueLabel

logger = logging.getLogger(__name__)


def _to_pgvector(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(c)) for c in vector) + "]"


def _enable_iterative_scan(conn: psycopg.Connection) -> None:
    """Make a year-filtered vector search return as many rows as it was asked for.

    An HNSW index collects its nearest candidates over *every* year and only
    then applies `survey_year = X`. With five years in one table, most of the
    candidates are discarded: asking for 10 variables for 2023 returned 6, and
    asking about BMI for 2020 lost the height variable entirely, which turns
    "BMI is computable" into "not measured". Iterative scan (pgvector 0.8+)
    keeps walking the index until the filter is satisfied. `strict_order`
    keeps results in exact distance order.

    Best effort: on an older pgvector the setting does not exist, and the
    failed statement aborts the open transaction, so roll back and carry on
    with the old (lossy) behaviour rather than failing the question.
    """
    try:
        conn.execute("SET hnsw.iterative_scan = 'strict_order'")
    except psycopg.Error:
        conn.rollback()
        logger.warning(
            "pgvector iterative scan unavailable; year-filtered search may "
            "return fewer rows than requested"
        )


def _with_column(template: str) -> sql.Composed:
    """Fill `{col}` in a query with the vector column of the active
    embedding model, as a quoted identifier. The column comes from a fixed
    mapping in config (never from input), and is read per query so the
    setting alone decides which index is searched."""
    return sql.SQL(template).format(col=sql.Identifier(settings.embedding_column))


# Structural / design variables that are never a research concept: survey
# weights, design variables, and record identifiers. They must not surface as
# retrieval candidates — a researcher never asks "does NHIS measure WTFA_A?",
# and when a question contains "weighted" or "average" the weight variable
# otherwise ranks top, flipping the presence judge to RELATED and making the
# weight itself the headline "measure". They remain usable in generated SQL
# (the generator is told about WTFA_A explicitly); this only removes them from
# the retrieval/judge candidate set.
NON_SUBSTANTIVE_VARIABLES: tuple[str, ...] = (
    "WTFA_A",
    "WTIA_A",
    "WTFA_SA",
    "WTIA_SA",
    "PSTRAT",
    "PPSU",
    "HHX",
    "RECTYPE",
    "SRVY_YR",
)

#: Name patterns (SQL LIKE) for survey-administration flags, excluded the same
#: way. HHRESPSA_FLG (who answered for the household) and LSROTATE_FLG (which
#: respondents got the rotating Life Satisfaction section) describe how the
#: interview was run, not anything about the respondent. LSROTATE_FLG ranked
#: first for "loneliness" and was offered as the closest related item.
#: Data-processing flags named *FLG_A (income top-code, insurance
#: reassignment) are deliberately not matched: a researcher can need those.
NON_SUBSTANTIVE_PATTERNS: tuple[str, ...] = ("%\\_FLG",)


def is_non_substantive(variable_name: str) -> bool:
    """Python twin of the search exclusion, for candidates found outside
    vector search (exact-name and keyword lookups)."""
    name = variable_name.upper()
    return name in NON_SUBSTANTIVE_VARIABLES or name.endswith("_FLG")


# 1 - cosine_distance gives cosine similarity, which is what the UI shows.
_SEARCH_VARIABLES = """
SELECT
    id,
    variable_name,
    survey_year,
    page,
    section_code,
    section_name,
    module,
    description,
    question_text,
    keywords,
    universe,
    universe_description,
    data_type,
    is_recode,
    (embed_text LIKE '%%Responses: continuous range of values%%') AS is_continuous,
    1 - ({col} <=> %(query)s::vector) AS similarity
FROM codebook_variables
WHERE {col} IS NOT NULL
  AND (%(survey_year)s::int IS NULL OR survey_year = %(survey_year)s::int)
  AND NOT (variable_name = ANY(%(exclude)s))
  AND variable_name NOT LIKE ALL(%(exclude_patterns)s)
ORDER BY {col} <=> %(query)s::vector
LIMIT %(limit)s
"""

_SEARCH_SECTIONS = """
SELECT
    code,
    name,
    survey_year,
    n_variables,
    1 - ({col} <=> %(query)s::vector) AS similarity
FROM sections
WHERE {col} IS NOT NULL
  AND (%(survey_year)s::int IS NULL OR survey_year = %(survey_year)s::int)
ORDER BY {col} <=> %(query)s::vector
LIMIT %(limit)s
"""

_LOAD_LABELS = """
SELECT variable_id, code, label, is_sentinel, frequency, percent
FROM value_labels
WHERE variable_id = ANY(%(ids)s)
ORDER BY variable_id, code
"""


def search_variables(
    conn: psycopg.Connection,
    query_vector: list[float],
    *,
    survey_year: int | None = None,
    limit: int = 8,
) -> list[Hit]:
    """Nearest codebook variables, with their value labels attached.

    Value labels come along because every downstream stage needs them: the
    judge reasons about response options, and SQL verification compares
    generated codes against them.
    """
    vector = _to_pgvector(query_vector)
    params = {
        "query": vector,
        "survey_year": survey_year,
        "limit": limit,
        "exclude": list(NON_SUBSTANTIVE_VARIABLES),
        "exclude_patterns": list(NON_SUBSTANTIVE_PATTERNS),
    }

    _enable_iterative_scan(conn)

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(_with_column(_SEARCH_VARIABLES), params)
        return _hits_from_rows(cur, cur.fetchall())


#: Columns every candidate query selects, so `_hits_from_rows` can build Hits.
_HIT_COLUMNS = """
    id, variable_name, survey_year, page, section_code, section_name, module,
    description, question_text, keywords, universe, universe_description,
    data_type, is_recode,
    (embed_text LIKE '%%Responses: continuous range of values%%') AS is_continuous
"""

# Keyword search over the generated `tsv` column (description, question text,
# keywords). A row scores the sum of the weights of the query lexemes it
# contains; the caller weights rare words above common ones (IDF), because
# Postgres's own ts_rank has no such weighting and let "health" (in 935 of
# 3,057 rows) count as much as "rural" (in 5). Ties, such as every row that
# matches one common word, are broken by cosine similarity to the question,
# which is also returned so the judge sees a real similarity for every
# candidate.
_SEARCH_KEYWORDS = f"""
WITH q AS (
    SELECT lex, w FROM unnest(%(lexemes)s::text[], %(weights)s::float8[]) AS t(lex, w)
),
ranked AS (
    SELECT cv.id, sum(q.w) AS text_rank
    FROM codebook_variables cv
    JOIN q ON cv.tsv @@ quote_literal(q.lex)::tsquery
    WHERE cv.{{col}} IS NOT NULL
      AND (%(survey_year)s::int IS NULL OR cv.survey_year = %(survey_year)s::int)
      AND NOT (cv.variable_name = ANY(%(exclude)s))
      AND cv.variable_name NOT LIKE ALL(%(exclude_patterns)s)
    GROUP BY cv.id
)
SELECT {_HIT_COLUMNS},
       1 - ({{col}} <=> %(query)s::vector) AS similarity,
       ranked.text_rank
FROM ranked JOIN codebook_variables USING (id)
ORDER BY ranked.text_rank DESC, similarity DESC, variable_name, survey_year
LIMIT %(limit)s
"""


def lexeme_frequencies(conn: psycopg.Connection) -> tuple[int, dict[str, int]]:
    """(number of codebook rows, rows containing each lexeme) over `tsv`.

    About a second to compute, and fixed between ingestion runs, so the
    caller caches it for the life of the process.
    """
    total = conn.execute("SELECT count(*) FROM codebook_variables").fetchone()[0]
    rows = conn.execute(
        "SELECT word, ndoc FROM ts_stat('SELECT tsv FROM codebook_variables')"
    ).fetchall()
    return total, {word: ndoc for word, ndoc in rows}


def lexemes_of(conn: psycopg.Connection, text: str) -> list[str]:
    """The normalized lexemes Postgres's English configuration makes of
    `text` (stopwords removed, words stemmed), as `tsv` stores them."""
    row = conn.execute(
        "SELECT tsvector_to_array(to_tsvector('english', %s))", (text,)
    ).fetchone()
    return list(row[0] or [])

_GET_BY_NAMES = f"""
SELECT {_HIT_COLUMNS},
       CASE WHEN %(query)s::vector IS NULL OR {{col}} IS NULL THEN 1.0
            ELSE 1 - ({{col}} <=> %(query)s::vector) END AS similarity
FROM codebook_variables
WHERE variable_name = ANY(%(names)s)
ORDER BY variable_name, survey_year DESC
"""


def search_keywords(
    conn: psycopg.Connection,
    weighted_lexemes: dict[str, float],
    query_vector: list[float],
    *,
    survey_year: int | None = None,
    limit: int = 20,
) -> list[Hit]:
    """Variables whose description, question text or keywords contain any of
    the lexemes, highest total weight first. Same year filter and exclusions
    as vector search. Empty when no lexemes are given."""
    if not weighted_lexemes:
        return []
    params = {
        "lexemes": list(weighted_lexemes),
        "weights": list(weighted_lexemes.values()),
        "query": _to_pgvector(query_vector),
        "survey_year": survey_year,
        "limit": limit,
        "exclude": list(NON_SUBSTANTIVE_VARIABLES),
        "exclude_patterns": list(NON_SUBSTANTIVE_PATTERNS),
    }
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(_with_column(_SEARCH_KEYWORDS), params)
        return _hits_from_rows(cur, cur.fetchall())


def get_variables_by_name(
    conn: psycopg.Connection,
    names: list[str],
    *,
    survey_year: int | None = None,
    query_vector: list[float] | None = None,
) -> list[Hit]:
    """Variables a researcher typed by name, e.g. "K6SPD_A".

    For each name, the row for `survey_year` when it exists there; otherwise
    every year it does exist in. A named variable is never hidden by the year
    filter: K6SPD_A typed with the selector on 2023 must still be found (it
    was asked only in 2021) so the answer can say which year it covers.
    Unknown names and non-substantive variables return nothing.
    """
    wanted = [n.upper() for n in names if not is_non_substantive(n)]
    if not wanted:
        return []
    params = {
        "names": wanted,
        "query": _to_pgvector(query_vector) if query_vector is not None else None,
    }
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(_with_column(_GET_BY_NAMES), params)
        rows = cur.fetchall()
        by_name: dict[str, list[dict]] = {}
        for row in rows:
            by_name.setdefault(row["variable_name"], []).append(row)
        chosen: list[dict] = []
        for name in wanted:
            found = by_name.get(name, [])
            in_year = [r for r in found if r["survey_year"] == survey_year]
            chosen.extend(in_year or found)
        return _hits_from_rows(cur, chosen)


def _hits_from_rows(cur: psycopg.Cursor, rows: list[dict]) -> list[Hit]:
    """Build Hits from candidate rows, with their value labels attached."""
    if not rows:
        return []
    cur.execute(_LOAD_LABELS, {"ids": [row["id"] for row in rows]})
    labels: dict[int, list[ValueLabel]] = {}
    for label_row in cur.fetchall():
        labels.setdefault(label_row["variable_id"], []).append(
            ValueLabel(
                code=label_row["code"],
                label=label_row["label"],
                is_sentinel=label_row["is_sentinel"],
                frequency=label_row["frequency"],
                percent=label_row["percent"],
            )
        )
    return [
        Hit(
            variable_name=row["variable_name"],
            survey_year=row["survey_year"],
            page=row["page"],
            similarity=float(row["similarity"]),
            section_code=row["section_code"],
            section_name=row["section_name"],
            module=row["module"],
            description=row["description"],
            question_text=row["question_text"],
            keywords=row["keywords"],
            universe=row["universe"],
            universe_description=row["universe_description"],
            data_type=row["data_type"],
            is_recode=row["is_recode"],
            is_continuous=bool(row.get("is_continuous")),
            value_labels=labels.get(row["id"], []),
        )
        for row in rows
    ]


def search_sections(
    conn: psycopg.Connection,
    query_vector: list[float],
    *,
    survey_year: int | None = None,
    limit: int = 3,
) -> list[SectionHit]:
    vector = _to_pgvector(query_vector)
    params = {"query": vector, "survey_year": survey_year, "limit": limit}

    _enable_iterative_scan(conn)

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(_with_column(_SEARCH_SECTIONS), params)
        return [
            SectionHit(
                code=row["code"],
                name=row["name"],
                survey_year=row["survey_year"],
                similarity=float(row["similarity"]),
                n_variables=row["n_variables"],
            )
            for row in cur.fetchall()
        ]


def years_for_variable(conn: psycopg.Connection, variable_name: str) -> list[int]:
    """Every survey year this exact variable name appears in.

    Backs a follow-up like "is that available every year from 2019 to
    2023?" about a variable already cited — a question the system has every
    fact needed to answer (each row already carries its own survey_year) but
    previously had no path that looked it up, so it fell through to an LLM
    reasoning step with none of this in its context and came back with "I'd
    need to check the codebooks", a non-answer for something already known.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT survey_year FROM codebook_variables WHERE variable_name = %s "
            "ORDER BY survey_year",
            (variable_name,),
        )
        return [row[0] for row in cur.fetchall()]


def years_for_variables(
    conn: psycopg.Connection, variable_names: list[str]
) -> dict[str, list[int]]:
    """`years_for_variable` for many names in one query.

    Read from codebook_variables, not variable_availability: each row there
    is a parsed codebook entry, so the years cannot drift from what search
    and citations actually return.
    """
    if not variable_names:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT variable_name, array_agg(DISTINCT survey_year ORDER BY survey_year)
            FROM codebook_variables
            WHERE variable_name = ANY(%s)
            GROUP BY variable_name
            """,
            (list(variable_names),),
        )
        return {row[0]: list(row[1]) for row in cur.fetchall()}


def all_variable_years(conn: psycopg.Connection) -> dict[str, list[int]]:
    """Every codebook variable (lower-cased) -> the years it was asked.
    About 1,100 names; the caller caches it between ingestion runs."""
    rows = conn.execute(
        """
        SELECT lower(variable_name), array_agg(DISTINCT survey_year ORDER BY survey_year)
        FROM codebook_variables GROUP BY 1
        """
    ).fetchall()
    return {name: list(years) for name, years in rows}


def get_variable(
    conn: psycopg.Connection, survey_year: int, variable_name: str
) -> Hit | None:
    """Fetch one variable by name, for the detail endpoint."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT id, variable_name, survey_year, page, section_code,
                   section_name, module, description, question_text, keywords,
                   universe, universe_description, data_type, is_recode,
                   (embed_text LIKE '%%Responses: continuous range of values%%') AS is_continuous
            FROM codebook_variables
            WHERE survey_year = %s AND variable_name = %s
            """,
            (survey_year, variable_name),
        )
        row = cur.fetchone()
        if row is None:
            return None

        cur.execute(_LOAD_LABELS, {"ids": [row["id"]]})
        value_labels = [
            ValueLabel(
                code=r["code"],
                label=r["label"],
                is_sentinel=r["is_sentinel"],
                frequency=r["frequency"],
                percent=r["percent"],
            )
            for r in cur.fetchall()
        ]

    return Hit(
        variable_name=row["variable_name"],
        survey_year=row["survey_year"],
        page=row["page"],
        similarity=1.0,
        section_code=row["section_code"],
        section_name=row["section_name"],
        module=row["module"],
        description=row["description"],
        question_text=row["question_text"],
        keywords=row["keywords"],
        universe=row["universe"],
        universe_description=row["universe_description"],
        data_type=row["data_type"],
        is_recode=row["is_recode"],
        is_continuous=bool(row.get("is_continuous")),
        value_labels=value_labels,
    )


def search_variables_by_text(
    conn: psycopg.Connection,
    query: str,
    *,
    survey_year: int | None = None,
    limit: int = 20,
) -> list[dict]:
    """Lexical search for the variable browser, using the generated tsvector.

    Separate from vector search on purpose: when a researcher types an exact
    variable name they want that variable, not its nearest neighbours.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT variable_name, survey_year, page, section_name, description
            FROM codebook_variables
            WHERE (%(survey_year)s::int IS NULL
                   OR survey_year = %(survey_year)s::int)
              AND (variable_name ILIKE %(like)s
                   OR tsv @@ plainto_tsquery('english', %(query)s))
            ORDER BY
                (variable_name ILIKE %(like)s) DESC,
                variable_name
            LIMIT %(limit)s
            """,
            {
                "survey_year": survey_year,
                "query": query,
                "like": f"%{query}%",
                "limit": limit,
            },
        )
        return [dict(row) for row in cur.fetchall()]


def survey_table_exists(conn: psycopg.Connection, survey_year: int) -> bool:
    """Whether the microdata table for a year has been ingested.

    The verified-statistics path can only run against a loaded year; the
    orchestrator checks this before attempting SQL generation so an un-loaded
    year yields an honest limitation rather than a failed query.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f"public.survey_{survey_year}",))
        return cur.fetchone()[0] is not None


def embedding_column_problems(
    conn: psycopg.Connection, column: str, model: str
) -> list[str]:
    """Why `column` cannot be searched with vectors from `model`; empty if it can.

    Checked at API startup. Searching a column that is partly empty silently
    hides variables, and searching one filled by another model returns
    plausible nonsense, so either must stop the API rather than degrade it.
    """
    present = {
        (row[0], row[1])
        for row in conn.execute(
            """
            SELECT table_name, column_name FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name IN ('codebook_variables', 'sections')
            """
        ).fetchall()
    }
    problems: list[str] = []
    for table in ("codebook_variables", "sections"):
        if (table, column) not in present:
            problems.append(f"{table}.{column} does not exist; run db/run_migrations.py")
            continue
        missing = conn.execute(
            sql.SQL("SELECT count(*) FROM {t} WHERE {c} IS NULL").format(
                t=sql.Identifier(table), c=sql.Identifier(column)
            )
        ).fetchone()[0]
        if missing:
            problems.append(
                f"{missing} rows of {table} have no {column} vector; run "
                f"jobs/ingest/backfill_embeddings.py --column {column}"
            )
    if problems:
        return problems

    has_record_table = conn.execute(
        "SELECT to_regclass('public.embedding_columns')"
    ).fetchone()[0]
    recorded = None
    if has_record_table is not None:
        row = conn.execute(
            "SELECT model FROM embedding_columns WHERE column_name = %s", (column,)
        ).fetchone()
        recorded = row[0] if row else None
    if recorded is None and column != "embedding":
        # Only the original column predates the record table.
        problems.append(f"no record of which model filled {column}")
    elif recorded is not None and recorded != model:
        problems.append(f"{column} was filled by {recorded}, not {model}")
    return problems


def loaded_survey_years(conn: psycopg.Connection) -> list[int]:
    """Which years have a `survey_YYYY` microdata table loaded.

    Distinct from `available_years`, which reports *codebook* coverage. A year
    can have its codebook indexed (so Q&A works) without its microdata loaded
    (so verified statistics do not). Surfacing this on /api/health lets an
    operator see at a glance which years can answer a `data` question.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT regexp_replace(table_name, '^survey_', '')::int AS year
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_name ~ '^survey_[0-9]+$'
            ORDER BY year
            """
        )
        return [row[0] for row in cur.fetchall()]


def available_years(conn: psycopg.Connection) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            _with_column(
                """
                SELECT survey_year,
                       count(*) AS n_variables,
                       count(*) FILTER (WHERE {col} IS NOT NULL) AS n_embedded
                FROM codebook_variables
                GROUP BY survey_year
                ORDER BY survey_year
                """
            )
        )
        return [dict(row) for row in cur.fetchall()]


def decimal_to_number(value: Decimal) -> float | int:
    """Render a numeric code for JSON without trailing-zero noise."""
    if value == value.to_integral_value():
        return int(value)
    return float(value)
