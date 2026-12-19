"""Optional cross-encoder reranking (rag/rerank.py)."""

from __future__ import annotations

from decimal import Decimal

from services.api.config import Settings, settings
from services.api.domain import Hit, ValueLabel
from services.api.rag import rerank


def _hit(name: str, score: float = 0.01) -> Hit:
    return Hit(
        variable_name=name, survey_year=2023, page=1, similarity=0.5, score=score,
        description=f"about {name}", section_name="S", question_text=f"q {name}",
        value_labels=[ValueLabel(code=Decimal(1), label="Yes", is_sentinel=False),
                      ValueLabel(code=Decimal(9), label="Don't know", is_sentinel=True)],
    )


class FakeReranker:
    def __init__(self, preferred: list[str]):
        self.preferred = preferred
        self.seen: list[tuple[str, int]] = []

    def scores(self, query, passages):
        self.seen.append((query, len(passages)))
        return [
            next((10.0 - i for i, n in enumerate(self.preferred) if p.startswith(n + ":")), 0.0)
            for p in passages
        ]


def test_off_by_default():
    assert Settings().reranker_model == ""
    assert rerank.get_reranker() is None or settings.reranker_model


def test_passage_text_matches_the_indexed_fields_without_missing_codes():
    text = rerank.passage_text(_hit("SUPPORT_A"))
    assert text.splitlines()[0] == "SUPPORT_A: about SUPPORT_A"
    assert "Question: q SUPPORT_A" in text
    assert "Responses: Yes" in text and "Don't know" not in text


async def test_reorders_the_pool_and_keeps_the_rest_after_it(monkeypatch):
    monkeypatch.setattr(rerank, "RERANK_POOL", 3)
    hits = [_hit(n) for n in ("A_A", "B_A", "C_A", "D_A", "E_A")]
    fake = FakeReranker(["C_A", "A_A"])
    out = await rerank.rerank("question", hits, fake)
    assert [h.variable_name for h in out] == ["C_A", "A_A", "B_A", "D_A", "E_A"]
    scores = [h.score for h in out]
    assert scores == sorted(scores, reverse=True) and max(scores) < 1.0
    assert fake.seen == [("question", 3)]
    assert hits[0].score == 0.01  # inputs untouched


async def test_named_variables_stay_first_with_a_reranker(monkeypatch):
    from services.api.rag import retrieval
    from services.api.store import db, vector_store

    async def fake_run_db(operation, *args, **kwargs):
        if operation is vector_store.get_variables_by_name:
            return [_hit("K6SPD_A")]
        if operation is vector_store.search_variables:
            return [_hit("AGEP_A"), _hit("INTV_MON")]
        if operation in (vector_store.search_keywords,):
            return []
        if operation is vector_store.lexeme_frequencies:
            return (1000, {})
        if operation is vector_store.lexemes_of:
            return []
        raise AssertionError(operation)

    retrieval.reset_lexeme_cache()
    monkeypatch.setattr(db, "run_db", fake_run_db)
    monkeypatch.setattr(rerank, "get_reranker", lambda: FakeReranker(["INTV_MON"]))
    hits = await retrieval.search_concept("average K6SPD_A", [0.0], survey_year=2023, limit=3)
    assert [h.variable_name for h in hits] == ["K6SPD_A", "INTV_MON", "AGEP_A"]
    retrieval.reset_lexeme_cache()
