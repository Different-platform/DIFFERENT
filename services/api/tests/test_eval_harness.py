"""Eval harness scoring, question sets, and in-memory writes (eval/harness.py)."""

from __future__ import annotations

from uuid import UUID

from eval import harness
from services.api.domain import Citation
from services.api.store import db, relational_store, vector_store


# --- scoring -------------------------------------------------------------


def _score(spec, verdict, citations=(), strict=False):
    return harness._score(
        spec, verdict, list(citations), None, False, None, "", strict=strict
    )


def test_related_and_absent_are_interchangeable_by_default():
    spec = {"id": "q", "question": "?", "expect_verdict": "RELATED"}
    assert _score(spec, "ABSENT").passed


def test_strict_scoring_treats_a_false_absent_as_a_failure():
    spec = {"id": "q", "question": "?", "expect_verdict": "RELATED"}
    result = _score(spec, "ABSENT", strict=True)
    assert not result.passed
    assert "verdict 'ABSENT' != expected 'RELATED'" in result.reasons


def test_the_main_concept_must_be_cited():
    spec = {
        "id": "q",
        "question": "?",
        "expect_verdict": "RELATED",
        "expect_groups": [["SUPPORT_A", "CMPSUPPORT_A"], ["SEX_A"]],
    }
    assert not _score(spec, "RELATED", ["SOCSCLPAR_A"], strict=True).passed
    assert _score(spec, "RELATED", ["CMPSUPPORT_A"], strict=True).passed


def test_absent_questions_need_no_citations():
    spec = {"id": "q", "question": "?", "expect_verdict": "ABSENT", "expect_groups": []}
    assert _score(spec, "ABSENT", strict=True).passed


# --- question sets -------------------------------------------------------


def test_retrieval_set_is_strict_and_can_be_filtered():
    qs = harness.load_questions(
        harness.RETRIEVAL_QUESTIONS_PATH, {"a01-loneliness", "x02-gambling"}
    )
    assert qs.strict_related_absent
    assert [q["id"] for q in qs.questions] == ["a01-loneliness", "x02-gambling"]


def test_original_set_keeps_soft_scoring():
    assert not harness.load_questions().strict_related_absent


class FakeOrchestrator:
    def __init__(self, verdict: str, citations: list[str]):
        self.verdict = verdict
        self.citations = citations
        self.calls: list[tuple[str, int | None]] = []

    async def handle_question(self, question, *, conversation_id=None, survey_year=None):
        self.calls.append((question, survey_year))
        yield {"type": "verdict", "verdict": self.verdict}
        yield {
            "type": "citations",
            "citations": [{"variable_name": name} for name in self.citations],
        }
        yield {"type": "done"}


async def test_run_eval_sends_the_chosen_year_and_scores_strictly():
    qs = harness.load_questions(harness.RETRIEVAL_QUESTIONS_PATH, {"a01-loneliness"})
    fake = FakeOrchestrator("ABSENT", [])
    results = await harness.run_eval(
        qs, survey_year=2023, orchestrator=fake, spacing_seconds=0
    )
    assert fake.calls == [("Does NHIS measure loneliness?", 2023)]
    assert not results[0].passed


# --- in-memory writes ----------------------------------------------------


async def test_isolated_writes_keep_conversations_out_of_the_database(monkeypatch):
    passed_through: list = []

    async def fake_real_run_db(operation, *args, **kwargs):
        passed_through.append(operation)
        return "from-db"

    monkeypatch.setattr(db, "run_db", fake_real_run_db)
    store = harness.MemoryStore()
    with harness.isolated_writes(store):
        conversation = await db.run_db(
            relational_store.ensure_conversation, None, title="t"
        )
        await db.run_db(
            relational_store.insert_message, conversation, role="user", content="hi"
        )
        await db.run_db(
            relational_store.insert_message,
            conversation,
            role="assistant",
            content="answer",
            citations=[
                Citation(variable_name="A", section="S", page=1, survey_year=2023)
            ],
            generated_sql="SELECT 1",
            sql_verified=True,
        )
        await db.run_db(relational_store.write_query_log, question="hi")
        history = await db.run_db(relational_store.load_history, conversation)
        last = await db.run_db(relational_store.load_last_assistant, conversation)
        searched = await db.run_db(vector_store.get_variable, 2023, "A")

    assert isinstance(conversation, UUID)
    assert [m.content for m in history] == ["hi", "answer"]
    assert last["generated_sql"] == "SELECT 1"
    assert last["citations"][0]["variable_name"] == "A"
    assert len(store.query_log) == 1
    assert searched == "from-db"
    assert passed_through == [vector_store.get_variable]
    assert db.run_db is fake_real_run_db


def test_related_counts_a_right_variable_in_the_shortlist():
    spec = {"id": "q", "question": "?", "expect_verdict": "RELATED",
            "expect_groups": [["SUPPORT_A"]]}
    found = harness._score(spec, "RELATED", ["SOCSCLPAR_A"], None, False, None, "",
                           strict=True, candidates=["SOCSCLPAR_A", "SUPPORT_A"])
    assert found.passed
    measured = dict(spec, expect_verdict="MEASURED")
    not_enough = harness._score(measured, "MEASURED", ["SOCSCLPAR_A"], None, False, None, "",
                                strict=True, candidates=["SUPPORT_A"])
    assert not not_enough.passed
