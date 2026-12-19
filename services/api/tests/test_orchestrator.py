"""Orchestrator tests (Requirements 3.2, 3.3, 15.1), including Properties 1, 3, 10.

The database and every LLM-backed stage are replaced with recorders, so these
run with no Postgres and no provider account. What is under test is the
pipeline's *shape*: which stages run, in what order, and what the response
carries for each verdict.
"""

from __future__ import annotations

from uuid import UUID

import pytest

from services.api import orchestrator as orch
from services.api.domain import Hit, ValueLabel
from services.api.llm.gateway import FakeLLMGateway
from services.api.llm.gateway import Message
from services.api.rag import (
    cite_explain,
    citation_followup,
    decompose,
    explain,
    followup,
    generate,
    guidance,
    judge,
    retrieval,
    router,
    rewrite,
    sql_gen,
)
from services.api.store import readonly_store, relational_store, vector_store

CONVERSATION_UUID = UUID("11111111-1111-1111-1111-111111111111")


def make_hit(name: str, similarity: float = 0.6, page: int = 10) -> Hit:
    from decimal import Decimal

    return Hit(
        variable_name=name,
        survey_year=2023,
        page=page,
        similarity=similarity,
        section_code="FDS",
        section_name="Food Security",
        description=f"description of {name}",
        question_text=f"question for {name}",
        value_labels=[
            ValueLabel(code=Decimal(1), label="Yes", is_sentinel=False),
            ValueLabel(code=Decimal(2), label="No", is_sentinel=False),
            ValueLabel(code=Decimal(7), label="Refused", is_sentinel=True),
        ],
    )


class FakeEmbedder:
    def encode_one(self, text: str) -> list[float]:
        del text
        return [0.0] * 768

    encode_query = encode_one


@pytest.fixture
def pipeline(monkeypatch):
    """Patch the DB and every stage, recording the order stages are entered."""
    order: list[str] = []
    db_ops: list[str] = []  # kept apart from `order`, which Property 10 pins
    hits = [make_hit("FDSCAT4_A", 0.62), make_hit("FDSRUNOUT_A", 0.55)]

    state = {
        "intent": "codebook",
        "verdict": "MEASURED",
        "hits": hits,
        "logged": [],
        "survey_table_exists": False,
        "sql_result": None,
        "generated_sql": "SELECT 1",
        "searched_year": "unset",
        "fetched": [],
        "fetchable": {},
        "sql_gen_hits": None,
        "history": [],
        "prior": None,
        "followup_kind": "new",
        "classifier_calls": 0,
        "guidance_kwargs": None,
        "citation_followup_kind": "new",
        "citation_classifier_calls": 0,
        "cite_explain_kwargs": None,
        # Query decomposition (rag/decompose.py). Defaults keep every test
        # above on the single-concept path unchanged.
        "compound": False,
        "concepts": None,
        "concept_hits": {},  # concept -> list[Hit], only used when compound
        "concept_verdicts": {},  # concept -> (verdict, hit_name_or_None, why)
        "last_embedded": None,
        "decompose_calls": 0,
        # Cross-year comparison (scope.infer_years + multi-year retrieval).
        "loaded_years": [2019, 2020, 2021, 2022, 2023],
        "year_hits": {},
        "searched_years": [],
    }

    async def fake_classify_followup(question, prior_q, prior_a, *, gateway, earlier=""):
        del question, prior_q, prior_a, gateway
        state["classifier_earlier"] = earlier
        state["classifier_calls"] += 1
        return state["followup_kind"]

    async def fake_classify_citation_followup(question, prior_q, prior_a, *, gateway):
        del question, prior_q, prior_a, gateway
        state["citation_classifier_calls"] += 1
        return state["citation_followup_kind"]

    async def fake_explain_compose(**kwargs):
        order.append("explain")
        return "It is 703 times weight over height squared."

    async def fake_guidance_compose(**kwargs):
        order.append("guidance")
        state["guidance_kwargs"] = kwargs
        return "Use it as a descriptive point estimate; it has no standard error."

    async def fake_cite_explain_compose(**kwargs):
        order.append("cite_explain")
        state["cite_explain_kwargs"] = kwargs
        return "FDSCAT4_A is the one most researchers use."

    async def fake_run_db(operation, *args, **kwargs):
        if operation is relational_store.ensure_conversation:
            return CONVERSATION_UUID
        if operation is relational_store.insert_message:
            db_ops.append(f"insert_{kwargs.get('role')}")
            return 42
        if operation is relational_store.load_history:
            db_ops.append("load_history")
            return list(state["history"])
        if operation is relational_store.load_last_assistant:
            return state["prior"]
        if operation is vector_store.search_variables:
            order.append("retrieve")
            year = kwargs.get("survey_year")
            state["searched_year"] = year
            state["searched_years"].append(year)
            concept = state["last_embedded"]
            if (concept, year) in state["year_hits"]:
                return list(state["year_hits"][(concept, year)])
            if state["compound"] and concept in state["concept_hits"]:
                return list(state["concept_hits"][concept])
            return list(state["hits"])
        if operation is vector_store.lexeme_frequencies:
            return state.get("lexeme_frequencies", (3000, {}))
        if operation is vector_store.lexemes_of:
            return args[0].lower().split()
        if operation is vector_store.search_keywords:
            state.setdefault("keyword_terms", []).append(args[0])
            return list(state.get("keyword_hits", {}).get(state["last_embedded"], []))
        if operation is vector_store.get_variables_by_name:
            # Like the real lookup: that year's row when it exists, else
            # every year the variable exists in.
            named = state.get("named", {})
            year = kwargs.get("survey_year")
            found = []
            for name in args[0]:
                rows = named.get(name, [])
                rows = rows if isinstance(rows, list) else [rows]
                in_year = [h for h in rows if h.survey_year == year]
                found.extend(in_year or rows)
            return found
        if operation is vector_store.survey_table_exists:
            return state["survey_table_exists"]
        if operation is vector_store.loaded_survey_years:
            return state["loaded_years"]
        if operation is vector_store.get_variable:
            name = args[1]
            state["fetched"].append(name)
            return state["fetchable"].get(name)
        if operation is vector_store.years_for_variable:
            name = args[0]
            return state.get("years_by_variable", {}).get(name, [])
        if operation is vector_store.all_variable_years:
            return dict(state.get("variable_years", {}))
        if operation is vector_store.years_for_variables:
            known = state.get("years_by_variables", {})
            return {name: known[name] for name in args[0] if name in known}
        if operation is readonly_store.execute:
            order.append("execute")
            return state["sql_result"]
        if operation is relational_store.write_query_log:
            order.append("log")
            state["logged"].append(kwargs)
            return 1
        raise AssertionError(f"unexpected db operation: {operation}")

    async def fake_rewrite(question, history, *, gateway):
        del history, gateway
        order.append("rewrite")
        return question

    async def fake_route(question, *, gateway):
        del question, gateway
        order.append("route")
        return state["intent"]

    async def fake_embed(question, embedder):
        del embedder
        state["last_embedded"] = question
        return [0.0] * 768

    def fake_looks_compound(question):
        del question
        return state["compound"]

    async def fake_decompose(question, *, gateway):
        del gateway
        state["decompose_calls"] += 1
        return state["concepts"] or [question]

    async def fake_route_with_terms(question, *, gateway):
        return router.Route(
            intent=await fake_route(question, gateway=gateway),
            survey_terms=tuple(state.get("survey_terms", ())),
        )

    async def fake_decompose_with_terms(question, *, gateway):
        concepts = await fake_decompose(question, gateway=gateway)
        return concepts, dict(state.get("concept_terms", {}))

    async def fake_judge(question, hits_arg, *, gateway):
        del gateway
        order.append("judge")
        if question in state["concept_verdicts"]:
            return state["concept_verdicts"][question]
        verdict = state["verdict"]
        closest = hits_arg[0] if hits_arg and verdict != "ABSENT" else None
        return verdict, closest, "because", ([closest] if closest else [])

    async def fake_compose(question, hits_arg, verdict, *, gateway):
        del question, verdict, gateway
        state["compose_hits"] = [h.variable_name for h in hits_arg]
        order.append("generate")
        for token in ["Answer ", "about ", "FDSCAT4_A."]:
            yield token

    async def fake_sql_gen(question, survey_year, hits_arg, *, gateway, feedback=None, prefer=None):
        del question, survey_year, gateway, feedback
        state.setdefault("sql_gen_prefer", []).append(prefer)
        state["sql_gen_hits"] = [h.variable_name for h in hits_arg]
        order.append("sql_gen")
        return state["generated_sql"]

    retrieval.reset_lexeme_cache()
    monkeypatch.setattr(orch.db, "run_db", fake_run_db)
    monkeypatch.setattr(rewrite, "to_standalone", fake_rewrite)
    monkeypatch.setattr(router, "classify", fake_route)
    monkeypatch.setattr(router, "route", fake_route_with_terms)
    monkeypatch.setattr(retrieval, "embed_question", fake_embed)
    monkeypatch.setattr(judge, "classify_presence", fake_judge)
    monkeypatch.setattr(generate, "compose", fake_compose)
    monkeypatch.setattr(sql_gen, "generate", fake_sql_gen)
    monkeypatch.setattr(followup, "classify", fake_classify_followup)
    monkeypatch.setattr(explain, "compose", fake_explain_compose)
    monkeypatch.setattr(guidance, "compose", fake_guidance_compose)
    monkeypatch.setattr(citation_followup, "classify", fake_classify_citation_followup)
    monkeypatch.setattr(cite_explain, "compose", fake_cite_explain_compose)
    monkeypatch.setattr(decompose, "looks_compound", fake_looks_compound)
    monkeypatch.setattr(decompose, "decompose", fake_decompose)
    monkeypatch.setattr(decompose, "decompose_with_terms", fake_decompose_with_terms)

    return {"order": order, "state": state, "db_ops": db_ops}


async def run(
    pipeline,
    question: str = "How is food insecurity measured?",
    survey_year: int | None = 2023,
) -> list[dict]:
    orchestrator = orch.Orchestrator(
        gateway=FakeLLMGateway(responses=["unused"]), embedder=FakeEmbedder()
    )
    return [
        event
        async for event in orchestrator.handle_question(
            question, survey_year=survey_year
        )
    ]


def types_of(events: list[dict]) -> list[str]:
    return [event["type"] for event in events]


def answer_of(events: list[dict]) -> str:
    return "".join(e["text"] for e in events if e["type"] == "token")


# ---------------------------------------------------------------------------
# Property 10: Pipeline stage ordering
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("intent", ["codebook", "data", "both"])
@pytest.mark.parametrize("verdict", ["MEASURED", "RELATED", "ABSENT"])
async def test_property_10_pipeline_stage_ordering(pipeline, intent, verdict):
    """Feature: differ-platform, Property 10: Pipeline stage ordering.

    For all combinations of intent and verdict, the recorded sequence of stage
    invocations must match the fixed order defined for that combination.
    """
    pipeline["state"]["intent"] = intent
    pipeline["state"]["verdict"] = verdict

    events = await run(pipeline)
    order = pipeline["order"]

    # The stages that always run, always in this order.
    assert order[:4] == ["rewrite", "route", "retrieve", "judge"]
    # Telemetry is always last.
    assert order[-1] == "log"

    # Generation runs only where an LLM-composed answer is called for:
    # never for ABSENT (nothing to ground), and never for a data-intent
    # MEASURED turn (which returns the statistics limitation instead).
    expects_generate = verdict == "RELATED" or (
        verdict == "MEASURED" and intent == "codebook"
    )
    assert ("generate" in order) is expects_generate

    # Event order is fixed too: route, then verdict, then the rest.
    event_types = types_of(events)
    assert event_types[0] == "route"
    assert event_types[1] == "verdict"
    assert event_types[-1] == "done"


async def test_citations_always_precede_tokens(pipeline):
    """The UI renders citations above the answer, so they must arrive first."""
    pipeline["state"]["verdict"] = "MEASURED"
    pipeline["state"]["intent"] = "codebook"

    event_types = types_of(await run(pipeline))
    assert "citations" in event_types
    assert event_types.index("citations") < event_types.index("token")


# ---------------------------------------------------------------------------
# Property 3: Verdict-conditioned response shape
# ---------------------------------------------------------------------------
async def test_property_3_absent_carries_no_citation(pipeline):
    """Feature: differ-platform, Property 3: Verdict-conditioned response shape.

    If the verdict is ABSENT the response must never include a cited variable
    presented as the answer (Requirement 3.2).
    """
    pipeline["state"]["verdict"] = "ABSENT"
    events = await run(pipeline, "Does NHIS measure firearm ownership?")

    assert "citations" not in types_of(events)
    assert "Not measured in NHIS" in answer_of(events)


async def test_property_3_related_carries_exactly_the_top_candidate(pipeline):
    """Feature: differ-platform, Property 3: Verdict-conditioned response shape.

    If the verdict is RELATED the response must include exactly the single
    top-ranked candidate (Requirement 3.3).
    """
    pipeline["state"]["verdict"] = "RELATED"
    events = await run(pipeline, "Does NHIS measure loneliness?")

    citation_events = [e for e in events if e["type"] == "citations"]
    assert len(citation_events) == 1
    citations = citation_events[0]["citations"]
    assert len(citations) == 1
    assert citations[0]["variable_name"] == "FDSCAT4_A"


async def test_related_answer_is_written_from_the_judges_variable(pipeline):
    """The card and the text must name the same variable. The judge can pick
    a candidate other than the top search hit (loneliness: the judge chose
    SOCSCLPAR_A while the text was written from LSROTATE_FLG)."""
    state = pipeline["state"]
    question = "Does NHIS measure loneliness?"
    chosen = state["hits"][1]
    # The question is searched as itself and as its bare topic.
    for concept in (question, "loneliness"):
        state["concept_verdicts"][concept] = ("RELATED", chosen, "closest", [chosen])

    events = await run(pipeline, question)

    cited = next(e for e in events if e["type"] == "citations")["citations"]
    assert [c["variable_name"] for c in cited] == ["FDSRUNOUT_A"]
    assert state["compose_hits"] == ["FDSRUNOUT_A"]


async def test_data_intent_without_loaded_microdata_returns_no_number(pipeline):
    """When the survey_YYYY table is absent, no number — an honest limitation."""
    pipeline["state"]["intent"] = "data"
    pipeline["state"]["verdict"] = "MEASURED"
    pipeline["state"]["survey_table_exists"] = False

    events = await run(pipeline, "What is the average BMI?")
    event_types = types_of(events)

    assert "result" not in event_types
    assert "sql" not in event_types
    assert "not loaded" in answer_of(events)


async def test_data_intent_with_failed_verification_shows_sql_but_no_number(pipeline):
    """Feature: differ-platform, Property 5: Verification gates numeric output.

    An invented code must produce a `sql` event tagged verified:false, a prose
    warning, and crucially NO `result` event and NO execution.
    """
    pipeline["state"]["intent"] = "data"
    pipeline["state"]["verdict"] = "MEASURED"
    pipeline["state"]["survey_table_exists"] = True
    # Code 99 is not defined on the fixture variable (only 1, 2, 7 are).
    pipeline["state"]["generated_sql"] = (
        "SELECT FDSCAT4_A, WTFA_A FROM survey_2023 WHERE FDSCAT4_A NOT IN (99)"
    )

    events = await run(pipeline, "What share are food insecure?")
    event_types = types_of(events)
    order = pipeline["order"]

    sql_event = next(e for e in events if e["type"] == "sql")
    assert sql_event["sql"]["verified"] is False
    assert sql_event["sql"]["problems"]
    assert "result" not in event_types
    assert "execute" not in order  # never executed
    assert "did not pass verification" in answer_of(events)
    assert pipeline["state"]["logged"][0]["sql_verified"] is False


async def test_data_intent_with_verified_sql_returns_a_result(pipeline):
    """Feature: differ-platform, Property 5: Verification gates numeric output.

    When the generated SQL references only defined codes and executes, a
    `result` event is emitted — this is the one path that yields a number.
    """
    pipeline["state"]["intent"] = "data"
    pipeline["state"]["verdict"] = "MEASURED"
    pipeline["state"]["survey_table_exists"] = True
    pipeline["state"]["generated_sql"] = (
        "SELECT FDSCAT4_A, WTFA_A FROM survey_2023 WHERE FDSCAT4_A IN (1, 2)"
    )
    pipeline["state"]["sql_result"] = readonly_store.SqlResult(
        columns=["fdscat4_a", "wtfa_a"], rows=[[1, 1234.5], [2, 987.0]]
    )

    events = await run(pipeline, "What share are food insecure?")
    event_types = types_of(events)
    order = pipeline["order"]

    sql_event = next(e for e in events if e["type"] == "sql")
    assert sql_event["sql"]["verified"] is True
    result_event = next(e for e in events if e["type"] == "result")
    # Codes are labelled for the reader ("Yes", not a bare 1), and the column
    # is headed by what it is about, not by its variable code.
    assert result_event["result"]["columns"][0] == "Description of FDSCAT4_A"
    assert [row[0] for row in result_event["result"]["rows"]] == ["Yes", "No"]
    assert result_event["result"]["weight_variable"] == "WTFA_A"
    assert event_types.index("sql") < event_types.index("result")
    assert "sql_gen" in order and "execute" in order
    assert pipeline["state"]["logged"][0]["sql_verified"] is True


# ---------------------------------------------------------------------------
# Property 1 / 2: grounding and citation completeness
# ---------------------------------------------------------------------------
async def test_property_2_citations_carry_all_four_fields(pipeline):
    """Feature: differ-platform, Property 2: Citation completeness."""
    events = await run(pipeline)
    citations = next(e for e in events if e["type"] == "citations")["citations"]

    for citation in citations:
        assert citation["variable_name"]
        assert citation["section"]
        assert isinstance(citation["page"], int)
        assert isinstance(citation["survey_year"], int)


async def test_emitted_citations_are_a_subset_of_retrieved(pipeline):
    """Feature: differ-platform, Property 1: Grounding filter.

    A variable that was never retrieved can never be cited.
    """
    events = await run(pipeline)
    citations = next(e for e in events if e["type"] == "citations")["citations"]
    retrieved = {hit.variable_name for hit in pipeline["state"]["hits"]}

    assert {c["variable_name"] for c in citations} <= retrieved


async def test_every_turn_writes_one_query_log_row(pipeline):
    """Requirement 17.1: one row per assistant turn, with latency."""
    await run(pipeline)
    logged = pipeline["state"]["logged"]

    assert len(logged) == 1
    assert logged[0]["verdict"] == "MEASURED"
    assert logged[0]["latency_ms"] is not None
    assert logged[0]["top_variable"] == "FDSCAT4_A"


async def test_gateway_failure_yields_error_and_logs_it(pipeline, monkeypatch):
    """A failed turn must surface an error and still be recorded."""
    from services.api.llm.gateway import LLMGatewayError

    async def exploding_route(question, *, gateway):
        del question, gateway
        raise LLMGatewayError("provider timeout")

    monkeypatch.setattr(router, "route", exploding_route)

    events = await run(pipeline)
    event_types = types_of(events)

    assert "error" in event_types
    assert event_types[-1] == "done"
    logged = pipeline["state"]["logged"]
    assert len(logged) == 1
    assert logged[0]["verdict"] is None
    assert "provider timeout" in logged[0]["error"]


# ---------------------------------------------------------------------------
# Conversation memory and year handling
# ---------------------------------------------------------------------------
async def test_history_is_read_before_the_question_is_saved(pipeline):
    """A follow-up is rewritten from *earlier* turns, never from itself."""
    await run(pipeline)
    ops = pipeline["db_ops"]
    assert ops.index("load_history") < ops.index("insert_user")


async def test_year_named_in_the_question_beats_the_selector(pipeline):
    pipeline["state"]["intent"] = "codebook"
    await run(pipeline, "How is food insecurity measured in 2021?", survey_year=2023)
    assert pipeline["state"]["searched_year"] == 2021


async def test_statistics_question_without_a_year_uses_the_latest(pipeline):
    pipeline["state"]["intent"] = "data"
    await run(pipeline, "What is the average age of adults?", survey_year=None)
    assert pipeline["state"]["searched_year"] == 2023


async def test_codebook_question_without_a_year_stays_cross_year(pipeline):
    pipeline["state"]["intent"] = "codebook"
    await run(pipeline, "How is food insecurity measured?", survey_year=None)
    assert pipeline["state"]["searched_year"] is None


async def test_codebook_question_ignores_the_year_selector(pipeline):
    pipeline["state"]["intent"] = "codebook"
    await run(pipeline, "Does NHIS ask about sleep duration?", survey_year=2023)
    assert set(pipeline["state"]["searched_years"]) == {None}


async def test_citations_carry_the_years_a_variable_was_asked(pipeline):
    state = pipeline["state"]
    state["intent"] = "codebook"
    state["years_by_variables"] = {"FDSCAT4_A": [2019, 2020, 2021, 2022, 2023]}
    state["hits"] = [make_hit("FDSCAT4_A", 0.62)]
    events = await run(pipeline, "How is food insecurity measured?", survey_year=None)
    cited = next(e for e in events if e["type"] == "citations")["citations"]
    assert cited[0]["years"] == [2019, 2020, 2021, 2022, 2023]


async def test_a_keyword_only_match_reaches_the_judge(pipeline, monkeypatch):
    """Vector search alone ranked AFVET_A 225th for veteran status."""
    state = pipeline["state"]
    state["intent"] = "codebook"
    state["lexeme_frequencies"] = (3000, {"veteran": 10})
    question = "Does NHIS ask about veteran status?"
    state["keyword_hits"] = {
        question: [make_hit("AFVET_A", 0.2)],
        "veteran status": [make_hit("AFVET_A", 0.2)],
    }
    seen: list[list[str]] = []

    async def judge_records(question, hits_arg, *, gateway):
        seen.append([h.variable_name for h in hits_arg])
        return "MEASURED", hits_arg[0], "why", [hits_arg[0]]

    monkeypatch.setattr(judge, "classify_presence", judge_records)
    await run(pipeline, question)
    assert any("AFVET_A" in names for names in seen)


async def test_rejected_sql_gets_one_repair_attempt(pipeline):
    """A first attempt that fails verification is retried once with feedback."""
    state = pipeline["state"]
    state["intent"] = "data"
    state["survey_table_exists"] = True
    # Always invalid (99 is not a code of the fixture variable), so both
    # attempts are rejected: exactly two generations, never an execution.
    state["generated_sql"] = (
        "SELECT FDSCAT4_A, WTFA_A FROM survey_2023 WHERE FDSCAT4_A NOT IN (99)"
    )
    await run(pipeline, "What share are food insecure?")
    order = pipeline["order"]
    assert order.count("sql_gen") == 2
    assert "execute" not in order


async def test_empty_result_is_never_presented_as_a_number(pipeline):
    state = pipeline["state"]
    state["intent"] = "data"
    state["survey_table_exists"] = True
    state["generated_sql"] = (
        "SELECT SUM(CASE WHEN FDSCAT4_A = 1 THEN WTFA_A ELSE 0 END) / SUM(WTFA_A) "
        "AS proportion FROM survey_2023 WHERE FDSCAT4_A NOT IN (7)"
    )
    state["sql_result"] = readonly_store.SqlResult(
        columns=["weighted_mean"], rows=[[None]]
    )
    events = await run(pipeline, "What is the average food security?")
    assert "result" not in types_of(events)
    assert "matched no respondents" in answer_of(events)


async def test_bmi_statistics_question_pulls_in_height_and_weight(pipeline):
    """BMI is computable only if both inputs are candidates, whatever retrieval ranked."""
    state = pipeline["state"]
    state["intent"] = "data"
    state["survey_table_exists"] = True
    state["fetchable"] = {
        "HEIGHTTC_A": make_hit("HEIGHTTC_A", 1.0),
        "WEIGHTLBTC_A": make_hit("WEIGHTLBTC_A", 1.0),
    }
    state["generated_sql"] = "SELECT 1"
    events = await run(pipeline, "What is the average body mass index of adults?")
    assert sorted(state["fetched"]) == ["HEIGHTTC_A", "WEIGHTLBTC_A"]
    assert {"HEIGHTTC_A", "WEIGHTLBTC_A"} <= set(state["sql_gen_hits"] or [])
    # With both inputs present the verdict comes from the derivation table, not
    # from a model call that can flip between runs on identical wording.
    assert "judge" not in pipeline["order"]
    assert next(e for e in events if e["type"] == "verdict")["verdict"] == "MEASURED"


async def test_missing_derivation_input_leaves_the_decision_to_the_judge(pipeline):
    """If the file lacks one input, 'computable' is not established."""
    state = pipeline["state"]
    state["intent"] = "data"
    state["fetchable"] = {"WEIGHTLBTC_A": make_hit("WEIGHTLBTC_A", 1.0)}  # no height
    state["verdict"] = "RELATED"
    events = await run(pipeline, "What is the average BMI?")
    assert "judge" in pipeline["order"]
    assert next(e for e in events if e["type"] == "verdict")["verdict"] == "RELATED"


async def test_non_derived_data_question_still_uses_the_judge(pipeline):
    pipeline["state"]["intent"] = "data"
    await run(pipeline, "What is the average age of adults?")
    assert "judge" in pipeline["order"]


async def test_derivation_inputs_are_not_fetched_when_already_retrieved(pipeline):
    state = pipeline["state"]
    state["intent"] = "data"
    state["hits"] = [make_hit("HEIGHTTC_A", 0.4), make_hit("WEIGHTLBTC_A", 0.5)]
    await run(pipeline, "What is the average BMI?")
    assert state["fetched"] == []


async def test_codebook_question_about_bmi_does_not_fetch_derivation_inputs(pipeline):
    pipeline["state"]["intent"] = "codebook"
    await run(pipeline, "How is BMI measured?")
    assert pipeline["state"]["fetched"] == []


# ---------------------------------------------------------------------------
# "Explain that" follow-ups answer from the computation that ran
# ---------------------------------------------------------------------------
PRIOR_SQL = (
    "SELECT SUM(703.0 * WEIGHTLBTC_A / (HEIGHTTC_A * HEIGHTTC_A) * WTFA_A) / "
    "SUM(WTFA_A) AS weighted_mean_bmi FROM survey_2023 WHERE HEIGHTTC_A NOT IN "
    "(96) AND WEIGHTLBTC_A NOT IN (996)"
)


def computed_turn(state, with_sql=True):
    state["history"] = [
        Message(role="user", content="What is the weighted mean BMI in 2023?"),
        Message(role="assistant", content="The weighted mean is 28.03."),
    ]
    state["prior"] = {
        "id": 1,
        "content": "The weighted mean is 28.03.",
        "citations": [
            {
                "variable_name": "HEIGHTTC_A",
                "section": "Height",
                "page": 3,
                "survey_year": 2023,
                "description": "Height",
                "question_text": None,
            }
        ],
        "verdict": "MEASURED",
        "generated_sql": PRIOR_SQL if with_sql else None,
        "sql_verified": True if with_sql else None,
    }


async def test_explain_request_is_answered_from_the_saved_computation(pipeline):
    state = pipeline["state"]
    computed_turn(state)
    state["followup_kind"] = "explain"

    events = await run(pipeline, "Explain me in detail")
    kinds = types_of(events)
    order = pipeline["order"]

    # It never goes back through retrieval or the judge, which cannot see the
    # computation and previously contradicted it ("BMI cannot be computed").
    assert "retrieve" not in order and "judge" not in order
    assert "sql_gen" not in order and "execute" not in order
    assert "explain" in order
    # The SQL it describes is shown again, verified; no new number is produced.
    sql_event = next(e for e in events if e["type"] == "sql")
    assert sql_event["sql"]["sql"] == PRIOR_SQL and sql_event["sql"]["verified"] is True
    assert "result" not in kinds
    assert "703 times weight" in answer_of(events)
    assert kinds[0] == "route" and kinds[-1] == "done"
    # The turn is logged as an explanation, once.
    assert len(state["logged"]) == 1 and state["logged"][0]["intent"] == "explain"


async def test_a_non_explain_follow_up_takes_the_normal_pipeline(pipeline):
    state = pipeline["state"]
    computed_turn(state)
    state["followup_kind"] = "new"

    await run(pipeline, "What about 2021?")
    assert state["classifier_calls"] == 1
    order = pipeline["order"]
    assert "retrieve" in order
    assert "explain" not in order and "guidance" not in order


async def test_research_guidance_is_answered_without_recomputing(pipeline):
    """'How can I use this BMI in my research?' re-ran the query and repeated
    the same number. It must give advice about the saved figure instead."""
    state = pipeline["state"]
    computed_turn(state)
    state["followup_kind"] = "guidance"

    events = await run(pipeline, "How can I use this BMI in my research?")
    kinds = types_of(events)
    order = pipeline["order"]

    assert "guidance" in order
    assert "rewrite" not in order and "retrieve" not in order
    assert "judge" not in order and "sql_gen" not in order and "execute" not in order
    # No new number and no repeat of the SQL panel the last answer showed.
    assert "result" not in kinds and "sql" not in kinds
    assert "standard error" in answer_of(events)
    assert kinds[0] == "route" and kinds[-1] == "done"
    # The advice is about the saved computation.
    assert state["guidance_kwargs"]["sql"] == PRIOR_SQL
    assert state["guidance_kwargs"]["message"] == "How can I use this BMI in my research?"
    # The conversation so far is passed on, so "why did it go up from 2022 to
    # 2023?" can see both years' figures.
    assert state["guidance_kwargs"]["earlier"] == state["history"]
    # Logged once, as guidance, against the SQL it is about.
    assert len(state["logged"]) == 1
    logged = state["logged"][0]
    assert logged["intent"] == "guidance" and logged["generated_sql"] == PRIOR_SQL


async def test_classifier_is_not_called_when_the_last_answer_has_no_computation(pipeline):
    """Nothing to explain after a codebook answer; don't spend a call asking."""
    state = pipeline["state"]
    computed_turn(state, with_sql=False)
    state["followup_kind"] = "explain"

    await run(pipeline, "Explain me in detail")
    assert state["classifier_calls"] == 0
    assert "explain" not in pipeline["order"]


async def test_classifier_is_not_called_on_the_first_message(pipeline):
    await run(pipeline, "How is food insecurity measured?")
    assert pipeline["state"]["classifier_calls"] == 0


def citation_turn(state, verdict="MEASURED"):
    """A prior turn that named a codebook variable, with no computed SQL."""
    state["history"] = [
        Message(role="user", content="Does NHIS measure loneliness or social isolation?"),
        Message(
            role="assistant",
            content=(
                "The closest NHIS item is RJWRKCLSSD_A, which asks how often a "
                "worker had to stay within six feet of others during COVID-19 "
                "social distancing. It captures workplace proximity, not "
                "personal feelings of loneliness."
            ),
        ),
    ]
    state["prior"] = {
        "id": 1,
        "content": state["history"][-1].content,
        "citations": [
            {
                "variable_name": "RJWRKCLSSD_A",
                "section": "Social distancing at work",
                "page": 576,
                "survey_year": 2020,
                "description": "Work close to others with social distancing in effect",
                "question_text": None,
            }
        ],
        "verdict": verdict,
        "generated_sql": None,
        "sql_verified": None,
    }


async def test_about_citations_is_answered_without_retrieval_or_the_judge(pipeline):
    """The exact bug: 'which one is most used' was judged ABSENT instead of
    being answered from the variables already named."""
    state = pipeline["state"]
    citation_turn(state)
    state["citation_followup_kind"] = "about_citations"

    events = await run(pipeline, "Which of those is the one most researchers use?")
    order = pipeline["order"]
    kinds = types_of(events)

    assert "retrieve" not in order and "judge" not in order
    assert "rewrite" not in order
    assert "cite_explain" in order
    # The verdict is echoed from the prior turn, never re-decided.
    assert next(e for e in events if e["type"] == "verdict")["verdict"] == "MEASURED"
    assert "most researchers use" in answer_of(events)
    assert kinds[0] == "route" and kinds[-1] == "done"
    assert len(state["logged"]) == 1 and state["logged"][0]["intent"] == "codebook"


async def test_about_citations_is_grounded_in_the_specific_variable_already_named(pipeline):
    """The exact bug: 'why doesn't that one count' drifted to a different,
    merely similar variable (RJCLSSD1_A) than the one just named."""
    state = pipeline["state"]
    citation_turn(state, verdict="RELATED")
    state["citation_followup_kind"] = "about_citations"
    state["fetchable"] = {"RJWRKCLSSD_A": make_hit("RJWRKCLSSD_A", page=576)}

    events = await run(pipeline, "Why doesn't that one count as measuring it?")

    assert pipeline["order"].count("cite_explain") == 1
    # The composer was given exactly the previously-cited variable to work
    # from — never a fresh retrieval result that could resolve to something
    # else with a similar name.
    variables = state["cite_explain_kwargs"]["variables"]
    assert [v.variable_name for v in variables] == ["RJWRKCLSSD_A"]
    assert state["fetched"] == ["RJWRKCLSSD_A"]


async def test_a_metadata_question_about_citations_skips_the_llm_entirely(pipeline):
    state = pipeline["state"]
    citation_turn(state)
    state["citation_followup_kind"] = "about_citations"

    events = await run(pipeline, "What page is that on?")
    assert "cite_explain" not in pipeline["order"]
    # No re-fetch either: the answer comes straight from the citation record.
    assert state["fetched"] == []
    assert "576" in answer_of(events)


async def test_a_new_concept_after_a_citation_answer_takes_the_normal_pipeline(pipeline):
    state = pipeline["state"]
    citation_turn(state)
    state["citation_followup_kind"] = "new"

    await run(pipeline, "How is poverty measured?")
    assert state["citation_classifier_calls"] == 1
    order = pipeline["order"]
    assert "retrieve" in order
    assert "cite_explain" not in order


async def test_citation_classifier_is_not_called_after_a_computed_statistic(pipeline):
    """A prior turn with SQL uses the stats classifier, never this one."""
    state = pipeline["state"]
    computed_turn(state)
    state["followup_kind"] = "new"

    await run(pipeline, "What about 2021?")
    assert state["citation_classifier_calls"] == 0


async def test_citation_classifier_is_not_called_when_there_is_no_prior_turn(pipeline):
    await run(pipeline, "How is food insecurity measured?")
    assert pipeline["state"]["citation_classifier_calls"] == 0


def make_decomposition_fixture_hit(name: str, similarity: float, description: str) -> Hit:
    return Hit(
        variable_name=name, survey_year=2021, page=1, similarity=similarity,
        description=description,
    )


# K6SPD_A at 0.41 similarity for the full compound sentence, 0.61 for the
# concept alone — the real numbers measured against the live corpus.
K6SPD_A_DILUTED = make_decomposition_fixture_hit("K6SPD_A", 0.41, "Serious psychological distress")
K6SPD_A_CLEAN = make_decomposition_fixture_hit("K6SPD_A", 0.61, "Serious psychological distress")
DISTRACTOR_1 = make_decomposition_fixture_hit("FAMCARECVD_A", 0.53, "Caregiving during COVID")
DISTRACTOR_2 = make_decomposition_fixture_hit("RJCLSSD1_A", 0.52, "Social distancing at work")


async def test_a_compound_question_is_decomposed_and_retrieved_per_concept(pipeline):
    """Reproduces the professor's exact question: 'serious psychological
    distress' buried in a compound sentence ranked K6SPD_A outside the top
    10; decomposed and retrieved alone it ranks first."""
    state = pipeline["state"]
    state["compound"] = True
    state["concepts"] = ["serious psychological distress", "race (Black vs White)"]
    # The pooled, non-decomposed retrieval a flat embedding would have
    # returned — K6SPD_A diluted below two distractors.
    state["hits"] = [DISTRACTOR_1, DISTRACTOR_2, K6SPD_A_DILUTED]
    state["concept_hits"] = {
        "serious psychological distress": [K6SPD_A_CLEAN],
        "race (Black vs White)": [DISTRACTOR_1],
    }
    state["concept_verdicts"] = {
        "serious psychological distress": (
            "MEASURED", K6SPD_A_CLEAN, "because", [K6SPD_A_CLEAN],
        ),
        "race (Black vs White)": ("MEASURED", DISTRACTOR_1, "because", [DISTRACTOR_1]),
    }
    state["intent"] = "data"

    events = await run(
        pipeline,
        "I want to know whether rates of serious psychological distress "
        "differ between blacks and whites.",
    )

    assert state["decompose_calls"] == 1
    # The judge ran once per concept, against that concept's OWN candidates —
    # never the pooled, diluted set.
    assert pipeline["order"].count("judge") == 2
    assert next(e for e in events if e["type"] == "verdict")["verdict"] == "MEASURED"
    citations = next(e for e in events if e["type"] == "citations")["citations"]
    # K6SPD_A has a guaranteed slot: it is the concept's own best match, not
    # out-competed by distractors from an unrelated concept in the same hits
    # pool, which is exactly what happened before this fix.
    assert "K6SPD_A" in {c["variable_name"] for c in citations}


async def test_absent_requires_every_concept_to_be_absent(pipeline):
    """The exact false claim: naming the K6 scale and declaring it unmeasured
    when at least one concept genuinely has no NHIS variable must not drag a
    question with a real answer down to a blanket refusal — and the reverse
    must also hold: ABSENT only when nothing, anywhere, was measured."""
    state = pipeline["state"]
    state["compound"] = True
    state["concepts"] = ["concept A", "concept B"]
    state["concept_hits"] = {"concept A": [], "concept B": []}
    state["concept_verdicts"] = {
        "concept A": ("ABSENT", None, "No variable records this.", []),
        "concept B": ("ABSENT", None, "Nothing in the codebook addresses this.", []),
    }
    state["hits"] = []

    events = await run(pipeline, "A question about two genuinely unmeasured things.")
    assert next(e for e in events if e["type"] == "verdict")["verdict"] == "ABSENT"
    answer = answer_of(events)
    # Both concepts' reasons are present, not just one of them silently
    # dropped.
    assert "No variable records this." in answer
    assert "Nothing in the codebook addresses this." in answer


async def test_one_measured_concept_outweighs_an_absent_one(pipeline):
    state = pipeline["state"]
    state["compound"] = True
    state["concepts"] = ["measured concept", "absent concept"]
    hit = make_decomposition_fixture_hit("REAL_VAR_A", 0.6, "A real variable")
    state["concept_hits"] = {"measured concept": [hit], "absent concept": []}
    state["concept_verdicts"] = {
        "measured concept": ("MEASURED", hit, "because", [hit]),
        "absent concept": ("ABSENT", None, "not measured", []),
    }
    state["hits"] = [hit]
    state["intent"] = "codebook"

    events = await run(pipeline, "A question bundling one real thing and one absent thing.")
    assert next(e for e in events if e["type"] == "verdict")["verdict"] == "MEASURED"


async def test_a_simple_question_never_calls_decompose(pipeline):
    """The common case must cost nothing extra — decompose() is never even
    called when the question does not look compound."""
    await run(pipeline, "How is food insecurity measured?")
    assert pipeline["state"]["decompose_calls"] == 0


def _year_hit(name: str, year: int, similarity: float = 0.6) -> Hit:
    return Hit(variable_name=name, survey_year=year, page=1, similarity=similarity)


async def test_a_two_year_comparison_retrieves_against_both_years(pipeline):
    """K6SPD_A only exists in 2021; a question comparing 2021 to 2023 must
    search 2021 too, not just the single year scope.resolve_year() would
    otherwise pick."""
    state = pipeline["state"]
    k6_2021 = _year_hit("K6SPD_A", 2021)
    age_2023 = _year_hit("AGEP_A", 2023)
    state["year_hits"] = {
        ("compare psychological distress between 2021 and 2023", 2021): [k6_2021],
        ("compare psychological distress between 2021 and 2023", 2023): [age_2023],
    }
    state["intent"] = "codebook"

    await run(pipeline, "compare psychological distress between 2021 and 2023")

    assert 2021 in pipeline["state"]["searched_years"]
    assert 2023 in pipeline["state"]["searched_years"]


async def test_years_outside_the_loaded_range_produce_a_coverage_note(pipeline):
    """2017-2018 use the pre-redesign questionnaire (not loaded); 2024-2025
    have not been released by NHIS. Both must be named, not silently
    dropped, and distinguished from each other."""
    state = pipeline["state"]
    state["intent"] = "data"
    state["survey_table_exists"] = True
    state["generated_sql"] = "SELECT 1"
    state["sql_result"] = readonly_store.SqlResult(columns=["x"], rows=[[1]])

    events = await run(
        pipeline, "compare rates in 2017-2019 against 2023-2025 accounting for X"
    )
    answer = answer_of(events)
    assert "2017, 2018" in answer
    assert "pre-2019 questionnaire" in answer
    assert "2024, 2025" in answer
    assert "not been surveyed or released" in answer


def _fds_hit(year: int) -> Hit:
    hit = make_hit("FDSCAT4_A", 0.6)
    hit.survey_year = year
    return hit


def _multi_year_state(state, years_asked=(2019, 2020, 2021, 2022, 2023)):
    state["intent"] = "data"
    state["survey_table_exists"] = True
    state["variable_years"] = {"fdscat4_a": list(years_asked), "wtfa_a": [2019, 2020, 2021, 2022, 2023]}
    state["named"] = {"FDSCAT4_A": [_fds_hit(y) for y in years_asked]}
    state["hits"] = [_fds_hit(2023)]
    state["generated_sql"] = (
        "SELECT FDSCAT4_A, SUM(WTFA_A) AS weighted_count FROM survey_2023 "
        "WHERE FDSCAT4_A NOT IN (7) GROUP BY FDSCAT4_A"
    )
    state["sql_result"] = readonly_store.SqlResult(
        columns=["fdscat4_a", "weighted_count"], rows=[[1, 100.0], [2, 50.0]]
    )


async def test_a_two_year_statistics_question_runs_one_query_per_year(pipeline):
    """Generated once, run against each year's table, stacked with a year column."""
    state = pipeline["state"]
    _multi_year_state(state)

    events = await run(pipeline, "compare food security in 2019 against 2023")
    answer = answer_of(events)

    assert pipeline["order"].count("sql_gen") == 1
    assert pipeline["order"].count("execute") == 2
    sqls = [e["sql"] for e in events if e["type"] == "sql"]
    assert [("survey_2019" in q["sql"], q["verified"]) for q in sqls] == [(True, True), (False, True)]
    assert "survey_2023" in sqls[1]["sql"]
    result = next(e for e in events if e["type"] == "result")["result"]
    assert result["columns"][0] == "Survey year"
    assert [row[0] for row in result["rows"]] == [2019, 2019, 2023, 2023]
    assert "**2019**:" in answer and "**2023**:" in answer
    assert "statistical software" in answer


async def test_a_year_the_variable_was_not_asked_is_named_with_no_number(pipeline):
    state = pipeline["state"]
    _multi_year_state(state, years_asked=(2021, 2023))

    events = await run(pipeline, "How has food security changed over time?")
    answer = answer_of(events)

    sqls = [e["sql"]["sql"] for e in events if e["type"] == "sql"]
    assert len(sqls) == 2  # 2021 and 2023 only
    assert "No figure for 2019, 2020, 2022: not asked that year." in answer
    assert answer.count("FDSCAT4_A was asked only in 2021 and 2023.") == 1
    result = next(e for e in events if e["type"] == "result")["result"]
    assert sorted({row[0] for row in result["rows"]}) == [2021, 2023]


async def test_a_year_whose_codes_differ_gets_its_own_query(pipeline):
    """2019's FDSCAT4_A here has no code 7, so the shared query fails there
    and that year alone is regenerated."""
    state = pipeline["state"]
    _multi_year_state(state)
    old_2019 = _fds_hit(2019)
    old_2019.value_labels = [vl for vl in old_2019.value_labels if vl.code != 7]
    state["named"]["FDSCAT4_A"][0] = old_2019

    events = await run(pipeline, "compare food security in 2019 against 2023")

    assert pipeline["order"].count("sql_gen") == 3  # 2023, then 2019 twice
    sql_2019 = next(e["sql"] for e in events if e["type"] == "sql")
    assert sql_2019["verified"] is False
    assert "No figure for 2019: the query did not pass verification." in answer_of(events)


async def test_a_variable_from_another_year_is_not_run_against_this_year(pipeline):
    """K6SPD_A exists only in 2021. With the selector on 2023 the query must
    not run, must say which year it was asked, and must not burn a repair."""
    state = pipeline["state"]
    state["intent"] = "data"
    state["survey_table_exists"] = True
    state["variable_years"] = {"k6spd_a": [2021], "wtfa_a": [2019, 2020, 2021, 2022, 2023]}
    state["generated_sql"] = (
        "SELECT SUM(K6SPD_A * WTFA_A) / SUM(WTFA_A) AS weighted_mean FROM survey_2023"
    )
    events = await run(pipeline, "What is the average K6SPD_A?", survey_year=2023)
    assert pipeline["order"].count("sql_gen") == 1
    assert "execute" not in pipeline["order"]
    assert "K6SPD_A was not asked in 2023; it was asked in 2021." in answer_of(events)


async def test_when_no_requested_year_is_loaded_the_single_year_default_is_used(pipeline):
    """A comparison entirely outside the loaded range (e.g. 1990 vs 1995)
    must still get an answer, not silently produce nothing."""
    state = pipeline["state"]
    state["intent"] = "codebook"

    await run(pipeline, "compare rates between 1990 and 1995", survey_year=None)
    # Falls back to the single resolved year, exactly like an ordinary
    # question with no year named at all.
    assert pipeline["state"]["searched_years"] == [None]


async def test_a_single_year_question_is_unaffected_by_multi_year_logic(pipeline):
    """The common case: one search, exactly as before this feature existed."""
    await run(pipeline, "How is food insecurity measured in 2021?")
    assert pipeline["state"]["searched_years"] == [2021]


async def test_usage_limit_is_reported_as_such_with_the_wait(pipeline, monkeypatch):
    """'The language model did not respond' hid a spent quota behind a vague error."""
    from services.api.llm.gateway import LLMRateLimitError

    async def limited_route(question, *, gateway):
        del question, gateway
        raise LLMRateLimitError("cap", retry_after_seconds=582, daily=True)

    monkeypatch.setattr(router, "route", limited_route)

    events = await run(pipeline)
    error = next(e for e in events if e["type"] == "error")["message"]
    assert "daily usage limit" in error
    assert "about 10 minutes" in error
    assert "did not respond" not in error
    assert types_of(events)[-1] == "done"
    # Recorded as a failed turn, not as if it had succeeded.
    assert pipeline["state"]["logged"][0]["verdict"] is None


async def test_survey_terms_reach_retrieval_without_extra_judge_calls(pipeline, monkeypatch):
    """Phrasings are extra search lists for a concept, never extra concepts:
    each concept costs a judge call, and the free tier has 100 a day."""
    state = pipeline["state"]
    state["intent"] = "codebook"
    question = "Does NHIS measure loneliness?"
    seen: dict = {}
    real_retrieve = retrieval.retrieve

    async def recording_retrieve(*args, **kwargs):
        seen.update(kwargs)
        return await real_retrieve(*args, **kwargs)

    monkeypatch.setattr(retrieval, "retrieve", recording_retrieve)
    await run(pipeline, question)
    judged_without = pipeline["order"].count("judge")

    pipeline["order"].clear()
    state["survey_terms"] = ("social and emotional support",)
    await run(pipeline, question)

    assert seen["survey_terms"] == {
        question: ("social and emotional support",),
        "loneliness": ("social and emotional support",),
    }
    assert pipeline["order"].count("judge") == judged_without


async def test_related_sends_a_shortlist_after_the_citation(pipeline):
    state = pipeline["state"]
    state["verdict"] = "RELATED"
    events = await run(pipeline, "Does NHIS measure loneliness?")
    kinds = types_of(events)
    assert kinds.index("citations") < kinds.index("candidates") < kinds.index("token")
    group = next(e for e in events if e["type"] == "candidates")["groups"][0]
    assert [c["variable_name"] for c in group["candidates"]] == ["FDSCAT4_A", "FDSRUNOUT_A"]
    assert group["candidates"][0]["chosen"] is True
    # The citation stays the single closest variable (Requirement 3.3).
    cited = next(e for e in events if e["type"] == "citations")["citations"]
    assert len(cited) == 1


async def test_absent_and_single_pick_measured_send_no_shortlist(pipeline):
    for verdict in ("ABSENT", "MEASURED"):
        pipeline["state"]["verdict"] = verdict
        events = await run(pipeline, "How is food insecurity measured?")
        assert "candidates" not in types_of(events), verdict


async def test_each_part_of_a_decomposed_question_gets_its_own_shortlist(pipeline):
    state = pipeline["state"]
    state["intent"] = "codebook"
    state["compound"] = True
    state["concepts"] = ["loneliness", "sex"]
    lonely = [make_hit("SOCSCLPAR_A"), make_hit("SUPPORT_A")]
    state["concept_hits"] = {"loneliness": lonely, "sex": [make_hit("SEX_A")]}
    state["concept_verdicts"] = {
        "loneliness": ("RELATED", lonely[1], "closest", [lonely[1]]),
        "sex": ("MEASURED", make_hit("SEX_A"), "direct", [make_hit("SEX_A")]),
    }
    events = await run(pipeline, "Is loneliness measured, and is it broken down by sex?")
    groups = next(e for e in events if e["type"] == "candidates")["groups"]
    assert [g["concept"] for g in groups] == ["loneliness"]
    assert [c["variable_name"] for c in groups[0]["candidates"]] == ["SUPPORT_A", "SOCSCLPAR_A"]



async def test_an_average_of_answer_codes_is_never_shown(pipeline):
    """"Stress level over the years" produced SUM(K6SPD_A * WTFA_A) / SUM(WTFA_A),
    an average of 1 = distress / 2 = none."""
    state = pipeline["state"]
    state["intent"] = "data"
    state["survey_table_exists"] = True
    state["generated_sql"] = (
        "SELECT SUM(FDSCAT4_A * WTFA_A) / SUM(WTFA_A) AS weighted_mean "
        "FROM survey_2023 WHERE FDSCAT4_A NOT IN (7)"
    )
    events = await run(pipeline, "What is the average food security level?")
    assert "execute" not in pipeline["order"]
    assert pipeline["order"].count("sql_gen") == 2  # rejected, then repaired once
    assert "holds answer codes" in answer_of(events)


async def test_scope_only_concepts_are_not_searched(pipeline):
    state = pipeline["state"]
    state["intent"] = "codebook"
    state["compound"] = True
    state["concepts"] = ["psychological distress", "age 18 years and older", "survey year (2019-2023)"]
    await run(pipeline, "How has psychological distress among adults changed in 2019-2023?")
    assert state["last_embedded"] == "psychological distress"
    assert {c for c in state.get("concept_verdicts", {})} <= {"psychological distress"}


async def test_the_judge_sees_each_variable_once_across_years(pipeline, monkeypatch):
    """A five-year search returned every variable once per year; the judge
    prompt grew past the free tier's 8,000 tokens a minute."""
    state = pipeline["state"]
    state["intent"] = "codebook"
    question = "How has distress changed between 2019 and 2023?"
    state["year_hits"] = {
        (question, year): [_year_hit(f"V{i}_A", year) for i in range(12)]
        for year in (2019, 2020, 2021, 2022, 2023)
    }
    seen: list[list[str]] = []

    async def judge_records(q, hits_arg, *, gateway):
        seen.append([h.variable_name for h in hits_arg])
        return "MEASURED", hits_arg[0], "why", [hits_arg[0]]

    monkeypatch.setattr(judge, "classify_presence", judge_records)
    await run(pipeline, question)
    assert seen and all(len(names) == len(set(names)) <= retrieval.JUDGE_LIMIT for names in seen)



async def test_the_figure_uses_the_variable_the_answer_cites(pipeline):
    """The card cited ANXFREQ_A, GAD71_A and K6SPD_A, but the SQL computed
    PHQ43_A, asked only in 2023, so four of five years had no figure."""
    state = pipeline["state"]
    _multi_year_state(state)
    await run(pipeline, "compare food security in 2019 against 2023")
    assert state["sql_gen_prefer"] == [["FDSCAT4_A"]]


async def test_a_derived_measure_gets_no_variable_hint(pipeline):
    state = pipeline["state"]
    state["intent"] = "data"
    state["survey_table_exists"] = True
    state["fetchable"] = {
        "HEIGHTTC_A": make_hit("HEIGHTTC_A", 1.0),
        "WEIGHTLBTC_A": make_hit("WEIGHTLBTC_A", 1.0),
    }
    await run(pipeline, "What is the average body mass index of adults?")
    assert state["sql_gen_prefer"] == [None, None]
