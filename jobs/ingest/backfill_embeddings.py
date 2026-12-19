"""Fill a vector column with a new embedding model, from the stored text.

Re-embeds what is already in the database (`codebook_variables.embed_text`,
and each section's "name (code)" exactly as ingestion builds it), so no
codebook PDF is needed. Writes only the named column and records the model in
`embedding_columns`, all in one transaction: a failure leaves the column as
it was.

Refuses to overwrite the column the API is currently searching, unless
`--allow-active` is given, because the running site would then mix vectors
from two models while the job runs.

Usage, from the repo root:
    .venv/bin/python -m jobs.ingest.backfill_embeddings --column embedding_v2 --dry-run
    .venv/bin/python -m jobs.ingest.backfill_embeddings --column embedding_v2
"""

from __future__ import annotations

import argparse
import sys
import time

import psycopg
from psycopg import sql

from jobs.ingest.embedder import Embedder, to_pgvector
from services.api.config import EMBEDDING_COLUMNS, settings

BATCH_SIZE = 64


def section_text(name: str, code: str) -> str:
    """The text ingestion embeds for a section (jobs/ingest/loader.py)."""
    return f"{name} ({code})"


def backfill(
    conn: psycopg.Connection,
    column: str,
    embedder: Embedder,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Embed every variable and section into `column`. Returns row counts."""
    if column not in EMBEDDING_COLUMNS:
        raise ValueError(f"unknown vector column {column!r}")
    with conn.cursor() as cur:
        cur.execute("SELECT id, embed_text FROM codebook_variables ORDER BY id")
        variables = cur.fetchall()
        cur.execute("SELECT id, name, code FROM sections ORDER BY id")
        sections = cur.fetchall()

    missing_text = [row_id for row_id, text in variables if not text]
    if missing_text:
        raise ValueError(
            f"{len(missing_text)} variables have no embed_text (e.g. id "
            f"{missing_text[0]}); re-run ingestion for their years first"
        )

    variable_vectors = embedder.encode([text for _, text in variables], BATCH_SIZE)
    section_vectors = embedder.encode(
        [section_text(name, code) for _, name, code in sections], BATCH_SIZE
    )
    counts = {"variables": len(variables), "sections": len(sections)}
    if dry_run:
        return counts

    with conn.transaction(), conn.cursor() as cur:
        for table, rows, vectors in (
            ("codebook_variables", variables, variable_vectors),
            ("sections", sections, section_vectors),
        ):
            statement = sql.SQL(
                "UPDATE {table} SET {col} = %s::vector WHERE id = %s"
            ).format(
                table=sql.Identifier(table),
                col=sql.Identifier(column),
            )
            cur.executemany(
                statement,
                [(to_pgvector(v), row[0]) for row, v in zip(rows, vectors, strict=True)],
            )
        cur.execute(
            """
            INSERT INTO embedding_columns (column_name, model, filled_at)
            VALUES (%s, %s, now())
            ON CONFLICT (column_name)
            DO UPDATE SET model = EXCLUDED.model, filled_at = now()
            """,
            (column, embedder.model_name),
        )
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--column", required=True, choices=sorted(EMBEDDING_COLUMNS))
    parser.add_argument("--dry-run", action="store_true", help="embed but write nothing")
    parser.add_argument(
        "--allow-active",
        action="store_true",
        help="allow overwriting the column EMBEDDING_MODEL currently uses",
    )
    args = parser.parse_args()

    model = EMBEDDING_COLUMNS[args.column]
    if args.column == settings.embedding_column and not args.allow_active:
        print(
            f"Refusing: {args.column} is the column the API searches now "
            f"(EMBEDDING_MODEL={settings.embedding_model}). Pass --allow-active "
            "to overwrite it anyway.",
            file=sys.stderr,
        )
        return 1

    host = settings.database_url.rsplit("@", 1)[-1]
    print(f"Database: {host}")
    print(f"Column:   {args.column}  <-  {model}")
    started = time.monotonic()
    with psycopg.connect(settings.database_url) as conn:
        counts = backfill(conn, args.column, Embedder(model), dry_run=args.dry_run)
    verb = "Embedded (dry run, nothing written)" if args.dry_run else "Filled"
    print(
        f"{verb}: {counts['variables']} variables, {counts['sections']} sections "
        f"in {time.monotonic() - started:.0f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
