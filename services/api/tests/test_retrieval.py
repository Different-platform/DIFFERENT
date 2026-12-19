"""Retrieval dedup for a multi-year comparison question (rag/retrieval.py)."""

from __future__ import annotations

from services.api.domain import Hit
from services.api.rag.retrieval import dedupe_by_variable_and_year


def _hit(name: str, year: int, similarity: float) -> Hit:
    return Hit(variable_name=name, survey_year=year, page=1, similarity=similarity)


def test_the_same_variable_in_two_different_years_is_kept_as_two_hits():
    """K6SPD_A only exists in 2021 within the loaded corpus; a dedupe that
    collapses across years the way dedupe_by_variable does would lose that
    fact entirely for a question comparing 2021 to 2023."""
    hits = [_hit("K6SPD_A", 2021, 0.6), _hit("AGEP_A", 2023, 0.5)]
    result = dedupe_by_variable_and_year(hits)
    assert {(h.variable_name, h.survey_year) for h in result} == {
        ("K6SPD_A", 2021), ("AGEP_A", 2023),
    }


def test_the_same_variable_and_year_pair_keeps_only_the_higher_similarity():
    hits = [_hit("AGEP_A", 2023, 0.3), _hit("AGEP_A", 2023, 0.7)]
    result = dedupe_by_variable_and_year(hits)
    assert len(result) == 1
    assert result[0].similarity == 0.7


def test_results_are_sorted_by_similarity_descending():
    hits = [_hit("A", 2021, 0.2), _hit("B", 2022, 0.9), _hit("C", 2023, 0.5)]
    result = dedupe_by_variable_and_year(hits)
    assert [h.variable_name for h in result] == ["B", "C", "A"]


def test_empty_input_returns_empty_output():
    assert dedupe_by_variable_and_year([]) == []


def test_administrative_flags_and_design_variables_are_non_substantive():
    from services.api.store.vector_store import is_non_substantive

    assert is_non_substantive("LSROTATE_FLG")
    assert is_non_substantive("hhrespsa_flg")
    assert is_non_substantive("WTFA_A")
    # Data-processing flags a researcher may need stay searchable.
    assert not is_non_substantive("IMPINCFLG_A")
    assert not is_non_substantive("SUPPORT_A")


async def test_all_years_search_returns_distinct_variables(monkeypatch):
    """The same variable from five years must not fill every candidate slot."""
    from services.api.rag import retrieval
    from services.api.store import db, vector_store

    requested: list[int] = []
    rows = [
        _hit(name, year, 0.9 - i * 0.01)
        for i, (name, year) in enumerate(
            [(n, y) for n in ("A", "B", "C", "D", "E", "F", "G", "H", "I")
             for y in (2019, 2020, 2021, 2022, 2023)]
        )
    ]

    async def fake_run_db(operation, *args, **kwargs):
        if operation is vector_store.search_variables:
            requested.append(kwargs["limit"])
            return rows[: kwargs["limit"]]
        if operation is vector_store.lexeme_frequencies:
            return (3000, {})
        if operation is vector_store.lexemes_of:
            return args[0].lower().split()
        if operation is vector_store.search_keywords:
            return []
        if operation is vector_store.years_for_variables:
            return {}
        raise AssertionError(operation)

    retrieval.reset_lexeme_cache()

    async def fake_embed(text, embedder):
        return [0.0]

    monkeypatch.setattr(db, "run_db", fake_run_db)
    monkeypatch.setattr(retrieval, "embed_question", fake_embed)
    result = await retrieval.retrieve(
        "food insecurity", ["food insecurity"], intent="codebook",
        survey_year=None, embedder=None,
    )
    assert requested == [retrieval.CANDIDATE_POOL * retrieval.ALL_YEARS_OVERFETCH]
    assert [h.variable_name for h in result.hits] == list("ABCDEFGH")
