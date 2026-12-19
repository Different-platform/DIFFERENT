"""Reciprocal rank fusion (rag/fusion.py), including property tests."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from services.api.domain import Hit
from services.api.rag import fusion


def _hit(name: str, similarity: float = 0.5, year: int = 2023) -> Hit:
    return Hit(variable_name=name, survey_year=year, page=1, similarity=similarity)


def _names(hits: list[Hit]) -> list[str]:
    return [h.variable_name for h in hits]


names = st.sampled_from(list("ABCDEFGH"))
ranking = st.lists(names, max_size=8).map(lambda ns: [_hit(n) for n in ns])


def test_a_single_list_keeps_its_order_without_duplicates():
    hits = [_hit("B"), _hit("A"), _hit("B"), _hit("C")]
    assert _names(fusion.rrf([hits])) == ["B", "A", "C"]


def test_an_item_found_by_both_lists_beats_items_found_by_one():
    vector = [_hit("A"), _hit("B"), _hit("C")]
    keyword = [_hit("D"), _hit("C")]
    assert _names(fusion.rrf([vector, keyword]))[0] == "C"


def test_scores_are_reciprocal_ranks():
    fused = fusion.rrf([[_hit("A"), _hit("B")], [_hit("B")]])
    by_name = {h.variable_name: h.score for h in fused}
    assert by_name["A"] == 1 / 61
    assert by_name["B"] == 1 / 62 + 1 / 61


def test_the_highest_similarity_copy_represents_an_item():
    low, high = _hit("A", 0.2, 2019), _hit("A", 0.9, 2021)
    fused = fusion.rrf([[low], [high]])
    assert fused[0].survey_year == 2021
    assert fused[0].similarity == 0.9


def test_years_kept_apart_when_keyed_by_variable_and_year():
    fused = fusion.rrf(
        [[_hit("A", year=2020), _hit("A", year=2021)]],
        key=fusion.by_variable_and_year,
    )
    assert [(h.variable_name, h.survey_year) for h in fused] == [("A", 2020), ("A", 2021)]


@given(st.lists(ranking, max_size=4))
def test_property_order_of_the_input_lists_does_not_matter(rankings):
    forward = fusion.rrf(rankings)
    backward = fusion.rrf(list(reversed(rankings)))
    assert _names(forward) == _names(backward)


@given(st.lists(ranking, max_size=4))
def test_property_every_item_appears_once_with_scores_descending(rankings):
    fused = fusion.rrf(rankings)
    expected = {h.variable_name for r in rankings for h in r}
    assert sorted(_names(fused)) == sorted(expected)
    scores = [h.score for h in fused]
    assert scores == sorted(scores, reverse=True)


@given(st.lists(ranking, min_size=1, max_size=4))
def test_property_inputs_are_not_modified(rankings):
    fusion.rrf(rankings)
    assert all(h.score is None for r in rankings for h in r)
