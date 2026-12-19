"""Hybrid retrieval: exact names + vector + keyword search (rag/retrieval.py)."""

from __future__ import annotations

import math

import pytest

from services.api.domain import Hit
from services.api.rag import retrieval
from services.api.store import db, vector_store


def _hit(name: str, similarity: float = 0.5, year: int = 2023) -> Hit:
    return Hit(variable_name=name, survey_year=year, page=1, similarity=similarity)


@pytest.fixture
def fake_db(monkeypatch):
    """A database where each search returns what the test puts in `state`."""
    state = {
        "vector": [],
        "keyword": [],
        "named": {},
        "frequencies": (1000, {}),
        "keyword_calls": [],
        "name_calls": [],
    }

    async def fake_run_db(operation, *args, **kwargs):
        if operation is vector_store.search_variables:
            return list(state["vector"])
        if operation is vector_store.search_keywords:
            state["keyword_calls"].append(args[0])
            return list(state["keyword"])
        if operation is vector_store.get_variables_by_name:
            state["name_calls"].append((list(args[0]), kwargs))
            hits = [state["named"][n] for n in args[0] if n in state["named"]]
            vector = kwargs.get("query_vector")
            if vector and "similarity_by_vector" in state:
                for hit in hits:
                    hit.similarity = state["similarity_by_vector"][(hit.variable_name, vector[0])]
            return hits
        if operation is vector_store.lexeme_frequencies:
            return state["frequencies"]
        if operation is vector_store.lexemes_of:
            return args[0].lower().split()
        if operation is vector_store.years_for_variables:
            return {}
        raise AssertionError(operation)

    retrieval.reset_lexeme_cache()
    monkeypatch.setattr(db, "run_db", fake_run_db)
    yield state
    retrieval.reset_lexeme_cache()


async def test_a_typed_variable_name_ranks_first(fake_db):
    fake_db["vector"] = [_hit("AGEP_A", 0.6), _hit("INTV_MON", 0.5)]
    fake_db["named"] = {"K6SPD_A": _hit("K6SPD_A", 0.3, 2021)}
    hits = await retrieval.search_concept(
        "average K6SPD_A each year", [0.0], survey_year=2023, limit=3
    )
    assert [h.variable_name for h in hits] == ["K6SPD_A", "AGEP_A", "INTV_MON"]
    assert hits[0].survey_year == 2021
    assert hits[0].score == retrieval.NAMED_SCORE


async def test_a_concept_that_is_only_a_name_returns_only_that_variable(fake_db):
    fake_db["vector"] = [_hit("AGEP_A")]
    fake_db["named"] = {"FDSCAT4_A": _hit("FDSCAT4_A")}
    hits = await retrieval.search_concept("FDSCAT4_A", [0.0], survey_year=2023, limit=5)
    assert [h.variable_name for h in hits] == ["FDSCAT4_A"]


async def test_a_keyword_only_match_reaches_the_candidates(fake_db):
    fake_db["vector"] = [_hit(f"V{i}_A", 0.5 - i / 100) for i in range(10)]
    fake_db["keyword"] = [_hit("AFVET_A", 0.2)]
    fake_db["frequencies"] = (1000, {"veteran": 10})
    hits = await retrieval.search_concept(
        "veteran status", [0.0], survey_year=2023, limit=3
    )
    assert "AFVET_A" in [h.variable_name for h in hits]
    assert fake_db["keyword_calls"] == [{"veteran": math.log(100)}]


async def test_keyword_search_is_skipped_when_every_word_is_common(fake_db):
    fake_db["vector"] = [_hit("HICOV_A")]
    fake_db["frequencies"] = (1000, {"insur": 300})
    await retrieval.search_concept("insurance", [0.0], survey_year=2023, limit=3)
    assert fake_db["keyword_calls"] == []


def test_weigh_lexemes_uses_idf_and_drops_common_and_unknown_words():
    weights = retrieval.weigh_lexemes(["veteran", "health", "zzz"], 1000, {"veteran": 10, "health": 300})
    assert weights == {"veteran": math.log(100)}


async def test_a_name_dropped_by_decomposition_goes_to_the_closest_concept(fake_db, monkeypatch):
    async def fake_embed(text, embedder):
        return [1.0] if "food" in text else [2.0]

    monkeypatch.setattr(retrieval, "embed_question", fake_embed)
    fake_db["named"] = {"FDSCAT4_A": _hit("FDSCAT4_A")}
    fake_db["similarity_by_vector"] = {("FDSCAT4_A", 1.0): 0.7, ("FDSCAT4_A", 2.0): 0.1}
    assigned = await retrieval._names_for_concepts(
        "Which is used more, FDSCAT4_A or the other?",
        ["food security status", "researcher preference"],
        embedder=None,
    )
    assert assigned == {"food security status": ["FDSCAT4_A"]}
