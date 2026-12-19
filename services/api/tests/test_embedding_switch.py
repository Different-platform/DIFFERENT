"""Switching embedding models by setting (Phase 4): column mapping, prefixes,
the startup check, and the backfill job's guards."""

from __future__ import annotations

import numpy as np
import pytest

from jobs.ingest import backfill_embeddings
from jobs.ingest.embedder import Embedder
from services.api import config, main
from services.api.store import db, vector_store

from .conftest import requires_db


# --- mapping and prefixes ------------------------------------------------


def test_each_model_has_its_own_column():
    assert config.column_for_model("sentence-transformers/all-mpnet-base-v2") == "embedding"
    assert config.column_for_model("intfloat/e5-base-v2") == "embedding_v2"


def test_an_unmapped_model_is_refused():
    with pytest.raises(ValueError, match="has no vector column"):
        config.column_for_model("some/other-model")


def test_settings_follow_the_model(monkeypatch):
    monkeypatch.setattr(config.settings, "embedding_model", "intfloat/e5-base-v2")
    assert config.settings.embedding_column == "embedding_v2"


class _FakeModel:
    def __init__(self):
        self.seen: list[str] = []

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        return np.ones((len(texts), 768)) / np.sqrt(768)


def test_e5_gets_query_and_passage_prefixes():
    embedder = Embedder("intfloat/e5-base-v2")
    embedder._model = _FakeModel()
    embedder.encode_query("veteran status")
    embedder.encode(["AFVET_A: Ever serve active duty military"])
    assert embedder._model.seen == [
        "query: veteran status",
        "passage: AFVET_A: Ever serve active duty military",
    ]


def test_mpnet_text_is_unchanged():
    embedder = Embedder("sentence-transformers/all-mpnet-base-v2")
    embedder._model = _FakeModel()
    embedder.encode_query("veteran status")
    embedder.encode_one("AFVET_A")
    assert embedder._model.seen == ["veteran status", "AFVET_A"]


# --- startup check -------------------------------------------------------


async def _run_check(monkeypatch, *, reachable: bool, problems: list[str]):
    async def fake_safe():
        return reachable

    async def fake_run_db(operation, *args, **kwargs):
        assert operation is vector_store.embedding_column_problems
        return problems

    monkeypatch.setattr(db, "run_db_safe", fake_safe)
    monkeypatch.setattr(db, "run_db", fake_run_db)
    await main.check_embedding_column()


async def test_startup_refuses_an_incomplete_column(monkeypatch):
    with pytest.raises(RuntimeError, match="not ready: 12 rows"):
        await _run_check(monkeypatch, reachable=True, problems=["12 rows of x"])


async def test_startup_passes_a_ready_column(monkeypatch):
    await _run_check(monkeypatch, reachable=True, problems=[])


async def test_startup_tolerates_an_unreachable_database(monkeypatch):
    await _run_check(monkeypatch, reachable=False, problems=["never asked"])


@requires_db
def test_column_problems_against_the_database(db_conn):
    assert vector_store.embedding_column_problems(
        db_conn, "embedding", "sentence-transformers/all-mpnet-base-v2"
    ) == []
    migrated = db_conn.execute(
        "SELECT to_regclass('public.embedding_columns')"
    ).fetchone()[0]
    wrong = vector_store.embedding_column_problems(db_conn, "embedding", "intfloat/e5-base-v2")
    v2 = vector_store.embedding_column_problems(db_conn, "embedding_v2", "intfloat/e5-base-v2")
    if migrated:
        assert wrong == [
            "embedding was filled by sentence-transformers/all-mpnet-base-v2, "
            "not intfloat/e5-base-v2"
        ]
    else:
        # Before 004 there is no record, and the original column is trusted.
        assert wrong == []
        assert any("does not exist" in problem for problem in v2)


# --- backfill guards -----------------------------------------------------


def test_backfill_refuses_the_active_column(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["backfill", "--column", config.settings.embedding_column])
    assert backfill_embeddings.main() == 1
    assert "Refusing" in capsys.readouterr().err


def test_backfill_refuses_an_unknown_column():
    with pytest.raises(ValueError, match="unknown vector column"):
        backfill_embeddings.backfill(None, "embedding_v9", Embedder("intfloat/e5-base-v2"))


@requires_db
def test_backfill_dry_run_embeds_every_row_and_writes_nothing(db_conn):
    embedder = Embedder("intfloat/e5-base-v2")
    embedder._model = _FakeModel()
    counts = backfill_embeddings.backfill(db_conn, "embedding_v2", embedder, dry_run=True)
    total = db_conn.execute("SELECT count(*) FROM codebook_variables").fetchone()[0]
    assert counts["variables"] == total
    assert len(embedder._model.seen) == total + counts["sections"]
    assert all(text.startswith("passage: ") for text in embedder._model.seen)


def test_the_image_bakes_in_every_mapped_model():
    """A model missing from the image would make switching back fail on
    Railway, where Hugging Face is offline at runtime."""
    import re

    dockerfile = (config.REPO_ROOT / "Dockerfile").read_text()
    baked = set(re.search(r'ARG EMBEDDING_MODELS="([^"]+)"', dockerfile).group(1).split())
    assert baked == set(config.EMBEDDING_COLUMNS.values())
