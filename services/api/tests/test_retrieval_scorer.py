"""Search-only scorer (eval/retrieval_scorer.py) and its question file."""

from __future__ import annotations

from eval import retrieval_scorer as scorer
from services.api.domain import Hit
from services.api.rag import retrieval


def _hit(name: str, similarity: float, year: int = 2023) -> Hit:
    return Hit(variable_name=name, survey_year=year, page=1, similarity=similarity)


def _result(hits: list[Hit], by_concept: dict[str, list[Hit]] | None = None):
    return retrieval.RetrievalResult(
        concepts=list(by_concept or {"q": hits}),
        hits=hits,
        hits_by_concept=by_concept or {"q": hits},
        search_years=[2023],
    )


# --- ranking -------------------------------------------------------------


def test_best_rank_is_one_based_and_takes_the_best_acceptable_name():
    rankings = [["A", "B", "C"]]
    assert scorer.best_rank(["C", "B"], rankings) == 2


def test_best_rank_is_none_when_nothing_acceptable_was_retrieved():
    assert scorer.best_rank(["Z"], [["A", "B"]]) is None


def test_best_rank_takes_the_best_position_across_lists():
    assert scorer.best_rank(["C"], [["A", "B", "C"], ["C"]]) == 1


def test_concept_lists_are_ranked_by_similarity_not_by_search_order():
    """A concept searched across years is a concatenation of per-year
    searches; its ranks must come from similarity order."""
    concept_hits = [_hit("A", 0.3, 2021), _hit("B", 0.9, 2023)]
    result = _result(
        concept_hits + [_hit("C", 0.5)],
        {"first": concept_hits, "second": [_hit("C", 0.5)]},
    )
    rankings = scorer.rankings_of(result)
    assert ["B", "A"] in rankings


# --- scoring -------------------------------------------------------------


def test_every_expected_concept_must_be_within_k_to_pass():
    spec = {
        "id": "q",
        "expect_verdict": "MEASURED",
        "expect_groups": [["A"], ["C"]],
    }
    result = _result([_hit("A", 0.9), _hit("B", 0.8), _hit("C", 0.7)])
    score = scorer.score_question(spec, "all-years", result)
    assert score.group_ranks == [1, 3]
    assert not score.passed_at(1)
    assert score.passed_at(5)


def test_a_missing_concept_fails_at_every_cutoff():
    spec = {"id": "q", "expect_verdict": "MEASURED", "expect_groups": [["A"], ["Z"]]}
    score = scorer.score_question(spec, "all-years", _result([_hit("A", 0.9)]))
    assert score.group_ranks == [1, None]
    assert not any(score.passed_at(k) for k in scorer.CUTOFFS)


def test_absent_questions_are_not_counted_in_pass_rates():
    absent = {"id": "x", "expect_verdict": "ABSENT", "expect_groups": [], "nice_to_have": ["A"]}
    found = {"id": "q", "expect_verdict": "MEASURED", "expect_groups": [["A"]]}
    result = _result([_hit("A", 0.9)])
    scores = [
        scorer.score_question(absent, "all-years", result),
        scorer.score_question(found, "all-years", result),
    ]
    summary = scorer.summarize(scores)["all-years"]
    assert summary["scored"] == 1
    assert summary["top1"] == 1
    assert scores[0].nice_ranks == {"A": 1}


def test_summary_counts_questions_with_a_concept_not_retrieved():
    spec = {"id": "q", "expect_verdict": "MEASURED", "expect_groups": [["Z"]]}
    scores = [scorer.score_question(spec, "selector-2023", _result([_hit("A", 0.9)]))]
    assert scorer.summarize(scores)["selector-2023"]["not_found"] == 1


# --- concepts ------------------------------------------------------------


def test_build_concepts_adds_the_bare_topic_of_a_measure_question():
    concepts = retrieval.build_concepts("Does NHIS ask about sleep duration?")
    assert concepts == ["Does NHIS ask about sleep duration?", "sleep duration"]


def test_build_concepts_keeps_decomposed_concepts():
    assert retrieval.build_concepts("long question", ["a", "b"]) == ["a", "b"]


# --- the question file ---------------------------------------------------


def test_question_file_is_well_formed():
    questions = scorer.load_questions()
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for q in questions:
        assert q["intent"] in {"codebook", "data", "both"}, q["id"]
        assert q["expect_verdict"] in {"MEASURED", "RELATED", "ABSENT"}, q["id"]
        groups = q["expect_groups"]
        if q["expect_verdict"] == "ABSENT":
            assert groups == [], q["id"]
        else:
            assert groups and all(groups), q["id"]
