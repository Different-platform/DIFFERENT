"""Survey wording (Phase 5): the router and decomposition word each topic the
way the codebook would, and those phrasings are searched alongside it."""

from __future__ import annotations

import json

import pytest

from eval import retrieval_scorer
from services.api.domain import Hit
from services.api.llm.gateway import FakeLLMGateway
from services.api.rag import decompose, retrieval, router
from services.api.store import db, vector_store


def _hit(name: str, similarity: float = 0.5) -> Hit:
    return Hit(variable_name=name, survey_year=2023, page=1, similarity=similarity)


# --- parsing -------------------------------------------------------------


def test_route_carries_intent_and_survey_terms():
    route = router.parse_route(
        '{"intent": "codebook", "survey_terms": ["social and emotional support", '
        '"Social and  emotional support", 7, "", "feel isolated", "x", "y"]}'
    )
    assert route == router.Route(
        intent="codebook",
        survey_terms=("social and emotional support", "feel isolated", "x"),
    )


def test_an_intent_only_reply_still_routes():
    assert router.parse_route('{"intent": "data"}') == router.Route(intent="data")


async def test_route_makes_one_call():
    gateway = FakeLLMGateway(
        responses=['{"intent": "codebook", "survey_terms": ["social support"]}']
    )
    route = await router.route("Does NHIS measure loneliness?", gateway=gateway)
    assert route.survey_terms == ("social support",)
    assert [c["stage"] for c in gateway.calls] == ["router"]
    assert await router.classify(
        "q", gateway=FakeLLMGateway(responses=['{"intent": "both"}'])
    ) == "both"


def test_decomposition_accepts_terms_per_concept_and_plain_strings():
    concepts, terms = decompose._parse_detailed(
        json.dumps(
            {
                "concepts": [
                    {"concept": "food insecurity", "survey_terms": ["food ran out"]},
                    "veteran status",
                    {"concept": "veteran status", "survey_terms": ["dup"]},
                    {"no concept": 1},
                ]
            }
        ),
        "q",
    )
    assert concepts == ["food insecurity", "veteran status"]
    assert terms == {"food insecurity": ("food ran out",)}


def test_prompt_examples_do_not_answer_test_questions():
    """An example that matches a test question would inflate the score."""
    tested = " ".join(q["question"].lower() for q in retrieval_scorer.load_questions())
    for topic in ("heart attack", "caregiver", "trouble walking"):
        assert topic not in tested
    for leaked in ("loneliness", "veteran", "vaping", "blood pressure"):
        assert leaked not in router.SURVEY_TERMS_INSTRUCTIONS.lower()


# --- which concept gets which phrasings ----------------------------------


def test_router_terms_apply_to_the_question_and_its_bare_topic():
    concepts = ["Does NHIS measure loneliness?", "loneliness"]
    terms = retrieval.terms_for_concepts(
        concepts, decomposed_terms=None, route_terms=("social support",)
    )
    assert terms == {c: ("social support",) for c in concepts}


def test_decomposed_questions_use_their_own_terms():
    terms = retrieval.terms_for_concepts(
        ["food insecurity", "veteran status"],
        decomposed_terms={"veteran status": ("active duty",)},
        route_terms=("ignored",),
    )
    assert terms == {"veteran status": ("active duty",)}


# --- search --------------------------------------------------------------


@pytest.fixture
def fake_db(monkeypatch):
    by_vector: dict[float, list[Hit]] = {}

    async def fake_run_db(operation, *args, **kwargs):
        if operation is vector_store.search_variables:
            return list(by_vector.get(args[0][0], []))
        if operation is vector_store.search_keywords:
            return []
        if operation is vector_store.lexeme_frequencies:
            return (1000, {})
        if operation is vector_store.lexemes_of:
            return []
        if operation is vector_store.years_for_variables:
            return {}
        raise AssertionError(operation)

    retrieval.reset_lexeme_cache()
    monkeypatch.setattr(db, "run_db", fake_run_db)
    yield by_vector
    retrieval.reset_lexeme_cache()


async def test_a_variable_found_only_by_a_phrasing_is_a_candidate(fake_db):
    fake_db[1.0] = [_hit(f"MARITAL{i}_A") for i in range(6)]
    fake_db[2.0] = [_hit("SUPPORT_A", 0.7)]
    hits = await retrieval.search_concept(
        "loneliness",
        [1.0],
        survey_year=None,
        limit=5,
        phrasings=[("social and emotional support", [2.0])],
    )
    names = [h.variable_name for h in hits]
    assert names[:2] == ["MARITAL0_A", "SUPPORT_A"]
    assert len(names) == 5


async def test_the_setting_picks_the_prompt(monkeypatch):
    from services.api.config import settings

    for enabled, expected in ((False, router.SYSTEM_PROMPT), (True, router.SYSTEM_PROMPT_WITH_TERMS)):
        monkeypatch.setattr(settings, "survey_terms_enabled", enabled)
        gateway = FakeLLMGateway(responses=['{"intent": "codebook"}', '{"concepts": ["a"]}'])
        await router.route("q", gateway=gateway)
        await decompose.decompose_with_terms("q", gateway=gateway)
        assert gateway.calls[0]["system"] == expected
        assert ("survey_terms" in gateway.calls[1]["system"]) is enabled


def test_survey_terms_are_off_by_default():
    from services.api.config import Settings

    assert Settings().survey_terms_enabled is False
