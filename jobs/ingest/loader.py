"""Load parsed codebook records into Postgres.

One survey year is loaded in a single transaction. Either the whole year
lands or none of it does — the same principle the abort guard enforces
upstream, applied to the write path so a mid-load failure cannot leave a
half-indexed year behind.

Re-ingesting a year replaces it, so the job is safe to re-run after a parser
fix.
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg
from psycopg import sql

from jobs.ingest.embedder import Embedder, to_pgvector
from services.api.config import EMBEDDING_COLUMNS, column_for_model
from jobs.ingest.records import ParsedVariable, build_embed_text


@dataclass
class LoadSummary:
    survey_year: int
    sections: int
    variables: int
    value_labels: int

    def __str__(self) -> str:
        return (
            f"loaded {self.survey_year}: {self.variables} variables, "
            f"{self.value_labels} value labels, {self.sections} sections"
        )


def _derive_sections(variables: list[ParsedVariable]) -> dict[str, tuple[str, int]]:
    """Map section_code -> (section_name, variable_count)."""
    sections: dict[str, tuple[str, int]] = {}
    for variable in variables:
        if not variable.section_code:
            continue
        name, count = sections.get(
            variable.section_code, (variable.section_name or variable.section_code, 0)
        )
        sections[variable.section_code] = (name, count + 1)
    return sections


def vector_columns_in(conn: psycopg.Connection) -> list[str]:
    """The configured vector columns that exist in this database, in the
    order of EMBEDDING_COLUMNS (`embedding_v2` exists only after 004)."""
    rows = conn.execute(
        """
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'codebook_variables'
        """
    ).fetchall()
    present = {row[0] for row in rows}
    return [column for column in EMBEDDING_COLUMNS if column in present]


def embedders_for(conn: psycopg.Connection) -> dict[str, Embedder]:
    """One embedder per vector column present, each with that column's
    model, so a newly loaded year is searchable whichever model is active."""
    return {
        column: Embedder(EMBEDDING_COLUMNS[column]) for column in vector_columns_in(conn)
    }


def _check_recorded_models(
    conn: psycopg.Connection, embedders: dict[str, Embedder]
) -> None:
    """Refuse to write a column whose recorded model differs: that would mix
    two models' vectors in one index."""
    exists = conn.execute("SELECT to_regclass('public.embedding_columns')").fetchone()[0]
    if exists is None:
        return
    recorded = dict(
        conn.execute("SELECT column_name, model FROM embedding_columns").fetchall()
    )
    for column, embedder in embedders.items():
        if column in recorded and recorded[column] != embedder.model_name:
            raise ValueError(
                f"{column} holds {recorded[column]} vectors; refusing to add "
                f"{embedder.model_name} vectors to it"
            )


def load_year(
    conn: psycopg.Connection,
    survey_year: int,
    variables: list[ParsedVariable],
    embedder: Embedder | dict[str, Embedder],
) -> LoadSummary:
    """Replace all stored data for `survey_year` with `variables`.

    `embedder` is either one Embedder, which fills its own model's column, or
    a mapping of vector column to Embedder that fills each (`embedders_for`).
    """
    if not variables:
        raise ValueError("refusing to load zero variables; check the abort guard")
    embedders = (
        embedder
        if isinstance(embedder, dict)
        else {column_for_model(embedder.model_name): embedder}
    )
    _check_recorded_models(conn, embedders)
    columns = list(embedders)

    # Embed in bulk: one model call for variables, one for sections, per model.
    embed_texts = [build_embed_text(variable) for variable in variables]
    variable_vectors = {c: embedders[c].encode(embed_texts) for c in columns}

    sections = _derive_sections(variables)
    section_codes = sorted(sections)
    section_texts = [f"{sections[code][0]} ({code})" for code in section_codes]
    section_vectors = {
        c: embedders[c].encode(section_texts) if section_texts else [] for c in columns
    }
    vector_list = sql.SQL(", ").join(sql.Identifier(c) for c in columns)
    vector_slots = sql.SQL(", ").join(sql.SQL("%s::vector") for _ in columns)

    with conn.cursor() as cur:
        # Idempotent re-ingest. value_labels cascade from codebook_variables.
        cur.execute(
            "DELETE FROM codebook_variables WHERE survey_year = %s", (survey_year,)
        )
        cur.execute("DELETE FROM sections WHERE survey_year = %s", (survey_year,))

        for index, code in enumerate(section_codes):
            name, count = sections[code]
            cur.execute(
                sql.SQL(
                    """
                    INSERT INTO sections (survey_year, code, name, n_variables, {cols})
                    VALUES (%s, %s, %s, %s, {slots})
                    """
                ).format(cols=vector_list, slots=vector_slots),
                (survey_year, code, name, count)
                + tuple(to_pgvector(section_vectors[c][index]) for c in columns),
            )

        label_count = 0
        for index, (variable, embed_text) in enumerate(
            zip(variables, embed_texts, strict=True)
        ):
            cur.execute(
                sql.SQL(
                    """
                    INSERT INTO codebook_variables (
                        survey_year, variable_name, section_code, section_name,
                        module, description, question_text, keywords, data_type,
                        universe, universe_description, page, is_recode,
                        source_era, embed_text, {cols}
                    ) VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, {slots}
                    )
                    RETURNING id
                    """
                ).format(cols=vector_list, slots=vector_slots),
                (
                    variable.survey_year,
                    variable.variable_name,
                    variable.section_code,
                    variable.section_name,
                    variable.module,
                    variable.description,
                    variable.question_text,
                    variable.keywords,
                    variable.data_type,
                    variable.universe,
                    variable.universe_description,
                    variable.page,
                    variable.is_recode,
                    variable.source_era,
                    embed_text,
                )
                + tuple(to_pgvector(variable_vectors[c][index]) for c in columns),
            )
            variable_id = cur.fetchone()[0]

            if variable.value_labels:
                cur.executemany(
                    """
                    INSERT INTO value_labels
                        (variable_id, code, label, frequency, percent, is_sentinel)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            variable_id,
                            vl.code,
                            vl.label,
                            vl.frequency,
                            vl.percent,
                            vl.is_sentinel,
                        )
                        for vl in variable.value_labels
                    ],
                )
                label_count += len(variable.value_labels)

        _refresh_variable_availability(cur)

    return LoadSummary(
        survey_year=survey_year,
        sections=len(section_codes),
        variables=len(variables),
        value_labels=label_count,
    )


def _refresh_variable_availability(cur: psycopg.Cursor) -> None:
    """Recompute which years each variable appears in.

    Derived from stored records, never from search results — an answer
    implying a variable was dropped when it was merely absent from a result
    set would be misleading.
    """
    cur.execute("DELETE FROM variable_availability")
    cur.execute(
        """
        INSERT INTO variable_availability (variable_name, years)
        SELECT variable_name, array_agg(DISTINCT survey_year ORDER BY survey_year)
        FROM codebook_variables
        GROUP BY variable_name
        """
    )
