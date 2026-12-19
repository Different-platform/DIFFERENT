"""The fixed pipeline (Requirement 15.1, 15.2, 15.3).

Every question travels the same ordered stages:

    rewrite -> route -> retrieve -> judge -> (answer | statistics) -> log

Branching is a plain `if/else` on `intent` and `verdict`. There is no planner
and no agent choosing its own next action, and nothing here imports CrewAI,
LangChain, or LangGraph. That is not stylistic preference: if the same
question could take different paths on different runs, the eval baseline
would stop being comparable and we would lose the ability to tell whether a
change helped.

The `data` intent is deliberately incomplete in this version. SQL generation,
verification against codebook codes, and the weighted-statistics engine are a
later phase, so a question asking for a number gets an explicit statement of
that limitation. Returning an unverified figure instead would invert the one
promise the product makes.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from uuid import UUID

from services.api import events
from services.api.domain import SURVEY_YEARS_MAX, Citation, Hit, RouteIntent, Verdict
from services.api.llm.gateway import LLMGateway, LLMGatewayError, LLMRateLimitError
from services.api.rag import (
    cite_explain,
    citation_followup,
    decompose,
    derivations,
    explain,
    followup,
    generate,
    guidance,
    judge,
    present,
    retrieval,
    rewrite,
    router,
    scope,
    shortlist,
    sql_gen,
    style,
    verify,
)
from services.api.store import db, readonly_store, relational_store, vector_store

logger = logging.getLogger(__name__)

#: Extra attempts to repair SQL the verifier rejected. The repaired query must
#: still pass the verifier; this only buys a second chance at a valid one.
MAX_SQL_REPAIRS = 1


class Orchestrator:
    """Holds the long-lived dependencies a request needs.

    The embedding model is injected rather than constructed per request: it is
    ~420 MB and must stay resident for the process lifetime (Requirement
    13.2), and it must be the same model used at ingestion (Requirement 13.3).
    """

    def __init__(self, *, gateway: LLMGateway, embedder):
        self.gateway = gateway
        self.embedder = embedder

    async def handle_question(
        self,
        question: str,
        *,
        conversation_id: UUID | str | None = None,
        survey_year: int | None = None,
    ) -> AsyncIterator[dict]:
        """Run the pipeline, yielding SSE event payloads in fixed order."""
        started = time.perf_counter()

        standalone = question
        intent: RouteIntent | None = None
        verdict: Verdict | None = None
        hits: list[Hit] = []
        citations: list[Citation] = []
        answer_parts: list[str] = []
        assistant_message_id: int | None = None
        conversation_uuid = None
        # Populated only on the verified-statistics path, for query_log.
        sql_state: dict = {"sql": None, "verified": None, "notes": None}

        try:
            # --- persist the turn so history survives a reload ---
            conversation_uuid = await db.run_db(
                relational_store.ensure_conversation,
                conversation_id,
                default_year=survey_year,
                title=question[:120],
            )
            # Read history BEFORE saving this question, so the turn being asked
            # can never appear in its own context. (The old approach saved
            # first and then filtered by text, which also threw away any
            # earlier turn that happened to repeat the same words.)
            history = await db.run_db(relational_store.load_history, conversation_uuid)
            await db.run_db(
                relational_store.insert_message,
                conversation_uuid,
                role="user",
                content=question,
            )

            # --- a follow-up about the previous answer: answer from what was
            # already said, not from a fresh search ---
            # A request about the previous answer must not go back through
            # retrieval and the judge, which never saw that answer and can
            # contradict it, nor re-run a query and repeat the number. Two
            # shapes of prior answer get this treatment, each with its own
            # classifier because the examples that distinguish "about this"
            # from "a new question" differ between them:
            #   - a computed, verified statistic (rag/followup.py)
            #   - a codebook citation with no SQL (rag/citation_followup.py)
            prior = (
                await db.run_db(relational_store.load_last_assistant, conversation_uuid)
                if history
                else None
            )
            if prior:
                prior_question = next(
                    (m.content for m in reversed(history) if m.role == "user"), ""
                )
                if prior.get("generated_sql") and prior.get("sql_verified"):
                    # Earlier answers let "why did it go up from 2022 to
                    # 2023?" be recognised as a question about figures
                    # already shown.
                    earlier = " | ".join(
                        m.content[:200]
                        for m in history[:-1][-guidance.EARLIER_MESSAGES:]
                        if m.role == "assistant"
                    )
                    kind = await followup.classify(
                        question,
                        prior_question,
                        prior["content"],
                        gateway=self.gateway,
                        earlier=earlier,
                    )
                    if kind == "explain":
                        async for event in self._explain_previous(
                            question,
                            prior,
                            prior_question,
                            conversation_uuid,
                            started,
                            sql_state,
                        ):
                            yield event
                        return
                    if kind == "guidance":
                        async for event in self._guide_previous(
                            question,
                            prior,
                            prior_question,
                            conversation_uuid,
                            started,
                            sql_state,
                            history,
                        ):
                            yield event
                        return
                elif prior.get("citations"):
                    kind = await citation_followup.classify(
                        question,
                        prior_question,
                        prior["content"],
                        gateway=self.gateway,
                    )
                    if kind == "about_citations":
                        async for event in self._explain_citations(
                            question,
                            prior,
                            prior_question,
                            conversation_uuid,
                            started,
                            sql_state,
                        ):
                            yield event
                        return

            # --- stage 1: rewrite follow-ups into a standalone question ---
            standalone = await rewrite.to_standalone(
                question, history, gateway=self.gateway
            )

            # --- stage 2: route ---
            # One call returns the intent and codebook-style wording of the
            # topic ("loneliness" -> "social and emotional support"), which
            # is searched alongside the question's own words.
            route = await router.route(standalone, gateway=self.gateway)
            intent = route.intent
            yield events.route(intent)

            # A year named in the question beats the selector; a statistics
            # question with neither uses the latest year rather than mixing
            # years (and says so in the answer).
            survey_year, year_assumed = scope.resolve_year(
                standalone, survey_year, intent
            )

            # --- stage 3: retrieve ---
            # A compound question ("...rates of X between blacks and whites
            # ... accounting for education, marital status, and insurance
            # type") embeds as one blurred vector that matches no single
            # concept well. "Serious psychological distress" asked alone
            # ranks K6SPD_A #1; buried in that sentence it falls out of the
            # top 10 entirely. Decomposing into separate concepts and
            # retrieving each on its own is what keeps that from happening.
            # `looks_compound` gates the extra LLM call, so a normal
            # single-concept question pays nothing extra and this reduces to
            # exactly the single-embedding behavior below.
            decomposed = None
            decomposed_terms = None
            if decompose.looks_compound(standalone):
                decomposed, decomposed_terms = await decompose.decompose_with_terms(
                    standalone, gateway=self.gateway
                )
            concepts = retrieval.build_concepts(standalone, decomposed)
            survey_terms = retrieval.terms_for_concepts(
                concepts,
                decomposed_terms=decomposed_terms,
                route_terms=route.survey_terms,
            )

            found = await retrieval.retrieve(
                standalone,
                concepts,
                intent=intent,
                survey_year=survey_year,
                embedder=self.embedder,
                survey_terms=survey_terms,
            )
            hits = found.hits
            hits_by_concept = found.hits_by_concept
            search_years = found.search_years
            missing_years = found.missing_years

            # --- stage 4: presence judge ---
            # A known derivation (BMI = height + weight) is decided by the
            # table, not the model. The same question used to come back
            # MEASURED one minute and "no BMI variable exists" the next,
            # because the judge is a language model and flips on borderline
            # wording. When every input of the derivation is present for the
            # chosen year the concept is measured by definition.
            inputs = (
                derivations.required_inputs(standalone)
                if intent in ("data", "both")
                else []
            )
            by_name = {hit.variable_name: hit for hit in hits}
            concept_verdicts: (
                dict[str, tuple[Verdict, Hit | None, str, list[Hit]]] | None
            ) = None
            best_hits: list[Hit] = []
            if inputs and all(name in by_name for name in inputs):
                verdict = "MEASURED"
                closest = by_name[inputs[0]]
                why = "Derived from " + " and ".join(inputs) + "."
                best_hits = [closest]
            elif len(concepts) == 1:
                verdict, closest, why, best_hits = await judge.classify_presence(
                    standalone, retrieval.for_judge(hits), gateway=self.gateway
                )
            else:
                # Judge each concept against its OWN retrieved candidates,
                # never the pooled set — the entire point is that a judge
                # given all 5-6 concepts' candidates at once sees the same
                # diluted pool retrieval just escaped.
                concept_verdicts = {
                    concept: await judge.classify_presence(
                        concept,
                        retrieval.for_judge(hits_by_concept[concept]),
                        gateway=self.gateway,
                    )
                    for concept in concepts
                }
                verdict = _aggregate_verdict(concept_verdicts)
                closest = _primary_closest(concept_verdicts)
                why = _combine_why(concept_verdicts)
            yield events.verdict(verdict)
            # The variables the answer cites, which a computed figure must
            # use too. Not set for a derived measure (BMI): its inputs are
            # combined by formula, and the SQL prompt already says how.
            derived_measure = bool(inputs and all(name in by_name for name in inputs))
            chosen_names = (
                []
                if derived_measure
                else _chosen_names(best_hits, concept_verdicts)
            )

            # --- stage 5: answer, branching on verdict then intent ---
            if verdict == "ABSENT":
                # No citations: offering a variable here is exactly the
                # mistake the judge exists to prevent (Requirement 3.2).
                text = generate.not_measured_message(standalone, why)
                for chunk in _chunk(text):
                    answer_parts.append(chunk)
                    yield events.token(chunk)

            elif verdict == "RELATED":
                # Exactly the closest variable, with an explicit caveat
                # (Requirement 3.3).
                citations = [closest.to_citation()] if closest is not None else []
                if citations:
                    yield events.citations(citations)
                shortlist_groups = _shortlist(
                    standalone, verdict, best_hits, hits, concept_verdicts, hits_by_concept
                )
                if shortlist_groups:
                    yield events.candidates(shortlist_groups)
                # Written from the same variable the card shows. The top
                # search hit is not necessarily the judge's choice.
                async for chunk in generate.compose(
                    standalone,
                    [closest] if closest is not None else hits[:1],
                    verdict,
                    gateway=self.gateway,
                ):
                    chunk = style.plain_chars(chunk)
                    answer_parts.append(chunk)
                    yield events.token(chunk)

            else:  # MEASURED
                # A flat top-3-by-similarity pool is how VIRAPP12M_A (the
                # right answer to "does NHIS measure telehealth use") lost
                # its citation slot to three merely co-retrieved variables
                # that only out-ranked it on raw retrieval similarity, which
                # measures topical closeness, not correctness. `best_hits`
                # is the judge's own answer to which candidate actually
                # answers the question, so it is cited instead. When the
                # question was decomposed, each concept that came back
                # MEASURED/RELATED gets its own guaranteed slot the same way.
                citations = (
                    _citations_from_concept_verdicts(concept_verdicts, hits)
                    if concept_verdicts
                    else (
                        [hit.to_citation() for hit in best_hits]
                        if best_hits
                        else generate.citations_from_hits(hits)
                    )
                )
                yield events.citations(citations)
                shortlist_groups = _shortlist(
                    standalone, verdict, best_hits, hits, concept_verdicts, hits_by_concept
                )
                if shortlist_groups:
                    yield events.candidates(shortlist_groups)

                if intent in ("data", "both"):
                    stats_years = [y for y in search_years if y is not None]
                    if len(stats_years) > 1:
                        async for event, chunk in self._verified_statistics_per_year(
                            standalone,
                            hits,
                            stats_years,
                            missing_years,
                            sql_state,
                            primary=closest,
                            prefer=chosen_names,
                        ):
                            if chunk is not None:
                                answer_parts.append(chunk)
                            yield event
                    else:
                        async for event, chunk in self._verified_statistics(
                            standalone,
                            hits,
                            survey_year,
                            sql_state,
                            year_assumed,
                            prefer=chosen_names,
                        ):
                            if chunk is not None:
                                answer_parts.append(chunk)
                            yield event
                    # Persist the variables the query actually used, not just
                    # the top retrieval hits.
                    citations = sql_state.get("citations") or citations
                else:
                    async for chunk in generate.compose(
                        standalone, retrieval.for_judge(hits), verdict, gateway=self.gateway
                    ):
                        chunk = style.plain_chars(chunk)
                        answer_parts.append(chunk)
                        yield events.token(chunk)

            answer = "".join(answer_parts)

            assistant_message_id = await db.run_db(
                relational_store.insert_message,
                conversation_uuid,
                role="assistant",
                content=answer,
                citations=citations or None,
                verdict=verdict,
                # Kept so "explain that" can answer from what actually ran.
                # Only a query that produced a figure counts as explainable.
                generated_sql=(
                    sql_state["sql"]
                    if sql_state.get("answered") or sql_state.get("sql") is None
                    else None
                ),
                sql_verified=True if sql_state.get("answered") else sql_state["verified"],
            )

            await self._log(
                question=question,
                standalone=standalone,
                conversation_uuid=conversation_uuid,
                message_id=assistant_message_id,
                intent=intent,
                verdict=verdict,
                hits=hits,
                started=started,
                sql_state=sql_state,
            )

            yield events.done(assistant_message_id)

        except LLMRateLimitError as exc:
            # Not an outage: the provider's usage cap is spent. Say so, with
            # the provider's own estimate of when it frees up.
            logger.warning("LLM usage limit reached: %s", exc)
            await self._log_error(
                question, standalone, conversation_uuid, intent, hits, started, str(exc)
            )
            yield events.error(_rate_limit_message(exc))
            yield events.done(None)

        except LLMGatewayError as exc:
            logger.exception("LLM gateway failed")
            await self._log_error(
                question, standalone, conversation_uuid, intent, hits, started, str(exc)
            )
            yield events.error(
                "The language model did not respond, so this question could "
                "not be answered. Nothing was guessed."
            )
            yield events.done(None)

        except Exception as exc:  # noqa: BLE001 - surface, log, never hang
            logger.exception("pipeline failed")
            await self._log_error(
                question, standalone, conversation_uuid, intent, hits, started, str(exc)
            )
            yield events.error(f"This question could not be processed: {exc}")
            yield events.done(None)

    async def _explain_previous(
        self,
        question: str,
        prior: dict,
        prior_question: str,
        conversation_uuid,
        started: float,
        sql_state: dict,
    ) -> AsyncIterator[dict]:
        """Explain the last computed statistic from its saved SQL and summary.

        No retrieval, no judge, no new SQL, no new figure: the SQL panel is
        shown again so the explanation sits next to the query it describes,
        and the explanation is checked for numbers that were not in the
        material it was given (see rag/explain.py).
        """
        sql = prior["generated_sql"]
        verdict = prior.get("verdict") or "MEASURED"
        citations = _citations_of(prior)

        yield events.route("data")
        yield events.verdict(verdict)
        if citations:
            yield events.citations(citations)
        yield events.sql(sql, verified=True, problems=[])

        variables = await self._variables_used(sql)
        text = await explain.compose(
            question=prior_question,
            summary=prior["content"],
            sql=sql,
            variables=variables,
            gateway=self.gateway,
        )
        for chunk in _chunk(text):
            yield events.token(chunk)

        message_id = await self._save_followup(
            text, prior, citations, verdict, conversation_uuid
        )
        sql_state.update(sql=sql, verified=True, notes=None)
        await self._log(
            question=question,
            standalone=question,
            conversation_uuid=conversation_uuid,
            message_id=message_id,
            intent="explain",
            verdict=verdict,
            hits=[],
            started=started,
            sql_state=sql_state,
        )
        yield events.done(message_id)

    async def _explain_citations(
        self,
        question: str,
        prior: dict,
        prior_question: str,
        conversation_uuid,
        started: float,
        sql_state: dict,
    ) -> AsyncIterator[dict]:
        """Answer a follow-up about variables already cited in a codebook
        answer ("which one is better", "why doesn't that one count", "what
        page is that on").

        No retrieval, no judge: the only variables this can ever discuss are
        the ones already cited, fetched again only for their full codebook
        detail (universe, value labels) rather than re-searched. That is what
        makes it structurally impossible to drift to a different, merely
        similar variable than the one the researcher is actually asking
        about.
        """
        verdict = prior.get("verdict") or "MEASURED"
        citations = _citations_of(prior)

        yield events.route("codebook")
        yield events.verdict(verdict)
        if citations:
            yield events.citations(citations)

        # Pure metadata (page/year/section) is answered straight from the
        # citation record, with no DB re-fetch and no LLM call at all.
        text = cite_explain.metadata_answer(citations, question)
        if text is None:
            years_by_variable = {
                c.variable_name: await db.run_db(
                    vector_store.years_for_variable, c.variable_name
                )
                for c in citations
            }
            text = cite_explain.year_availability_answer(
                citations, question, years_by_variable
            )
        if text is None:
            variables = await self._variables_of_citations(citations)
            text = await cite_explain.compose(
                question=question,
                prior_question=prior_question,
                prior_answer=prior["content"],
                variables=variables,
                gateway=self.gateway,
            )
        for chunk in _chunk(text):
            yield events.token(chunk)

        message_id = await self._save_followup(
            text, prior, citations, verdict, conversation_uuid
        )
        sql_state.update(sql=None, verified=None, notes=None)
        await self._log(
            question=question,
            standalone=question,
            conversation_uuid=conversation_uuid,
            message_id=message_id,
            intent="codebook",
            verdict=verdict,
            hits=[],
            started=started,
            sql_state=sql_state,
        )
        yield events.done(message_id)

    async def _variables_of_citations(self, citations: list[Citation]) -> list[Hit]:
        """Full codebook detail for variables already cited, re-fetched by
        name/year rather than re-retrieved by meaning."""
        variables: list[Hit] = []
        for citation in citations:
            found = await db.run_db(
                vector_store.get_variable, citation.survey_year, citation.variable_name
            )
            if found is not None:
                variables.append(found)
        return variables

    async def _guide_previous(
        self,
        question: str,
        prior: dict,
        prior_question: str,
        conversation_uuid,
        started: float,
        sql_state: dict,
        history: list | None = None,
    ) -> AsyncIterator[dict]:
        """Answer a question about figures already shown ("how do I use this",
        "why did it go up").

        No retrieval, no judge, no new SQL, and no repeat of the SQL panel or
        result table that the previous answer already shows. The reply is
        grounded in notes built from the saved SQL plus the earlier messages,
        and checked for numbers that were not in its material
        (rag/guidance.py).
        """
        sql = prior["generated_sql"]
        verdict = prior.get("verdict") or "MEASURED"
        citations = _citations_of(prior)

        yield events.route("codebook")
        yield events.verdict(verdict)
        if citations:
            yield events.citations(citations)

        variables = await self._variables_used(sql)
        text = await guidance.compose(
            message=question,
            prior_question=prior_question,
            summary=prior["content"],
            sql=sql,
            variables=variables,
            gateway=self.gateway,
            earlier=list(history or []),
        )
        for chunk in _chunk(text):
            yield events.token(chunk)

        message_id = await self._save_followup(
            text, prior, citations, verdict, conversation_uuid
        )
        # Logged with the SQL the advice is about, but nothing new ran.
        sql_state.update(sql=sql, verified=True, notes=None)
        await self._log(
            question=question,
            standalone=question,
            conversation_uuid=conversation_uuid,
            message_id=message_id,
            intent="guidance",
            verdict=verdict,
            hits=[],
            started=started,
            sql_state=sql_state,
        )
        yield events.done(message_id)

    async def _variables_used(self, sql: str) -> list[Hit]:
        """Codebook details for the variables a saved query used."""
        year = explain.year_of(sql)
        variables: list[Hit] = []
        if year is not None:
            for name in explain.variable_names(sql):
                found = await db.run_db(vector_store.get_variable, year, name)
                if found is not None:
                    variables.append(found)
        return variables

    async def _save_followup(
        self,
        text: str,
        prior: dict,
        citations: list[Citation],
        verdict: Verdict,
        conversation_uuid,
    ) -> int:
        """Save a reply about the previous answer.

        The SQL (if any) is carried forward so a further "explain more" or
        "how do I use this" still has the computation to talk about.
        `sql_verified` is taken from `prior` rather than hardcoded: a
        citation-only prior has no SQL, and claiming one was verified here
        would be false.
        """
        return await db.run_db(
            relational_store.insert_message,
            conversation_uuid,
            role="assistant",
            content=text,
            citations=citations or None,
            verdict=verdict,
            generated_sql=prior["generated_sql"],
            sql_verified=prior.get("sql_verified"),
        )

    async def _verified_statistics(
        self,
        question: str,
        hits: list[Hit],
        survey_year: int | None,
        sql_state: dict,
        year_assumed: bool = False,
        prefer: list[str] | None = None,
    ) -> AsyncIterator[tuple[dict, str | None]]:
        """The verified-statistics path: generate -> verify -> execute -> compute.

        Yields (event, answer_chunk) pairs; `answer_chunk` is the text to
        accumulate into the stored answer, or None for non-token events.

        The one rule that governs every branch: a number is emitted only after
        `verify.check()` returns no problems AND read-only execution succeeds.
        Every other path yields prose and no `result` event.
        """
        if survey_year is None:
            text = generate.statistics_unavailable_message(hits)
            for chunk in _chunk(text):
                yield events.token(chunk), chunk
            return

        has_table = await db.run_db(vector_store.survey_table_exists, survey_year)
        if not has_table:
            text = generate.statistics_unavailable_message(hits)
            for chunk in _chunk(text):
                yield events.token(chunk), chunk
            return

        # --- generate (codes injected, not recalled) and verify ---
        variable_years = await db.run_db(vector_store.all_variable_years)
        sql, problems = await self._generate_verified(
            question, hits, survey_year, variable_years, prefer=prefer
        )
        verified = not problems
        sql_state["sql"] = sql
        sql_state["verified"] = verified
        sql_state["notes"] = [p.to_dict() for p in problems]

        # Cite the variables the query actually used. Retrieval ranking is a
        # guess about relevance; the SQL is what produced the number.
        used = present.variables_in(sql, hits)
        if used:
            cited = [hit.to_citation() for hit in used]
            sql_state["citations"] = cited
            yield events.citations(cited), None

        yield (
            events.sql(sql, verified=verified, problems=[p.message for p in problems]),
            None,
        )

        if problems:
            text = generate.verification_failed_message(problems)
            for chunk in _chunk(text):
                yield events.token(chunk), chunk
            return

        # --- execute under differ_ro, read-only ---
        try:
            result = await db.run_db(readonly_store.execute, sql)
        except readonly_store.ReadOnlyExecutionError as exc:
            logger.warning("verified SQL failed to execute: %s", exc)
            sql_state["notes"] = (sql_state["notes"] or []) + [
                {"kind": "execution_error", "message": str(exc)}
            ]
            text = generate.execution_failed_message()
            for chunk in _chunk(text):
                yield events.token(chunk), chunk
            return

        # An average over nobody is NULL. Never present that as a figure.
        if present.is_empty(result.rows):
            text = generate.empty_result_message(survey_year)
            for chunk in _chunk(text):
                yield events.token(chunk), chunk
            return

        # --- label the codes, format the numbers, describe what was computed ---
        presented = present.present_result(
            result.columns,
            result.rows,
            sql=sql,
            hits=hits,
            year=survey_year,
            year_assumed=year_assumed,
        )
        yield (
            events.result(presented.columns, presented.rows, sql_gen.WEIGHT_COLUMN),
            None,
        )
        sql_state["answered"] = True
        text = presented.summary
        if result.truncated:
            text += f" Only the first {readonly_store.MAX_ROWS} rows are shown."
        for chunk in _chunk(text):
            yield events.token(chunk), chunk

    async def _generate_verified(
        self,
        question: str,
        hits: list[Hit],
        year: int,
        variable_years: dict[str, list[int]],
        *,
        feedback: list[str] | None = None,
        prefer: list[str] | None = None,
    ) -> tuple[str, list[verify.Problem]]:
        """Generate SQL for one year and verify it, with one repair attempt.

        The verifier is the gate. If it rejects the first attempt, the model
        gets the reasons once and tries again; whatever is finally shown and
        run is whichever SQL the verifier last judged. A variable that was
        not asked that year is not repaired: swapping in another variable
        would silently change what is measured, so the answer says which
        years it covers instead.
        """
        sql = ""
        problems: list[verify.Problem] = []
        # Only chosen variables that exist this year (and are candidates the
        # generator can see), so the hint can never point at a missing column.
        available = {hit.variable_name for hit in hits if hit.survey_year == year}
        hint = [
            name
            for name in prefer or []
            if name in available and year in variable_years.get(name.lower(), [year])
        ]
        for attempt in range(1 + MAX_SQL_REPAIRS):
            sql = await sql_gen.generate(
                question,
                year,
                hits,
                gateway=self.gateway,
                feedback=feedback,
                **({"prefer": hint} if hint else {}),
            )
            problems = await self._check_for_year(sql, hits, year, variable_years)
            if not problems or any(p.kind == "column_not_in_year" for p in problems):
                break
            feedback = [p.message for p in problems]
            logger.info(
                "SQL attempt %d for %d rejected by the verifier: %s",
                attempt + 1, year, feedback,
            )
        return sql, problems

    async def _check_for_year(
        self,
        sql: str,
        hits: list[Hit],
        year: int,
        variable_years: dict[str, list[int]],
    ) -> list[verify.Problem]:
        """`verify.check` for one year: that year's codes and missing-data
        codes, that year's table, and only variables asked that year."""
        return verify.check(
            sql,
            verify.codebook_from_hits(hits, year),
            verify.sentinels_from_hits(hits, year),
            table=sql_gen._table_name(year),
            variable_years=variable_years,
            year=year,
            categorical=verify.categorical_from_hits(hits, year),
        )

    async def _hits_for_year(
        self,
        sql: str,
        hits: list[Hit],
        year: int,
        variable_years: dict[str, list[int]],
    ) -> list[Hit]:
        """That year's retrieved hits plus that year's edition of every
        variable the query uses, so its codes are checked against the right
        codebook even when retrieval for that year did not return it."""
        own = [hit for hit in hits if hit.survey_year == year]
        have = {hit.variable_name for hit in own}
        wanted = [
            name
            for name in verify.variables_used(sql, variable_years)
            if name not in have and year in variable_years.get(name.lower(), [])
        ]
        if wanted:
            found = await db.run_db(
                vector_store.get_variables_by_name, wanted, survey_year=year
            )
            own += [hit for hit in found if hit.survey_year == year]
        for hit in own:
            if not hit.years_available:
                hit.years_available = list(variable_years.get(hit.variable_name.lower(), []))
        return own

    async def _verified_statistics_per_year(
        self,
        question: str,
        hits: list[Hit],
        years: list[int],
        missing_years: list[int],
        sql_state: dict,
        primary: Hit | None = None,
        prefer: list[str] | None = None,
    ) -> AsyncIterator[tuple[dict, str | None]]:
        """A comparison across years: one verified, read-only query per year,
        stacked into one table with a year column.

        - SQL is generated once, for the latest requested year in which the
          main variable (`primary`, the judge's choice) was asked, and the
          same query is run against each other year's table. Years are then
          compared on identical logic, and the free-tier request budget pays
          for one generation instead of one per year.
        - Each year's query passes the verifier against that year's
          codebook. A year that fails is regenerated once from that year's
          own candidates; a year where a variable was not asked is named,
          with no number.
        - Code writes every sentence with a number in it. No test of whether
          a difference between years is real rather than chance is computed:
          that needs survey-design-aware software this tool does not have.
        """
        variable_years = await db.run_db(vector_store.all_variable_years)
        primary_years = (
            variable_years.get(primary.variable_name.lower(), []) if primary else []
        )
        asked = [y for y in years if y in primary_years]
        template_year = max(asked) if asked else max(years)

        runs: dict[int, _YearRun] = {}
        template: str | None = None
        for year in [template_year] + sorted(y for y in years if y != template_year):
            run = _YearRun(year)
            runs[year] = run
            if not await db.run_db(vector_store.survey_table_exists, year):
                run.status = "no_table"
                continue
            if primary_years and year not in primary_years:
                run.status = "not_asked"
                run.note = (
                    f"{primary.variable_name} was asked only in "  # type: ignore[union-attr]
                    f"{verify._years_text(primary_years)}."
                )
                continue
            if template is None:
                year_hits = [hit for hit in hits if hit.survey_year == year]
                run.sql, run.problems = await self._generate_verified(
                    question, year_hits, year, variable_years, prefer=prefer
                )
                run.hits = await self._hits_for_year(run.sql, year_hits, year, variable_years)
                template = run.sql
            else:
                run.sql = sql_gen.retarget(template, year)
                run.hits = await self._hits_for_year(run.sql, hits, year, variable_years)
                run.problems = await self._check_for_year(
                    run.sql, run.hits, year, variable_years
                )
                if run.problems and not _not_asked(run.problems):
                    # The shared query does not fit this year's codebook
                    # (codes differ): write one from this year's own codes.
                    run.sql, run.problems = await self._generate_verified(
                        question,
                        run.hits,
                        year,
                        variable_years,
                        feedback=[p.message for p in run.problems],
                        prefer=prefer,
                    )
                    run.hits = await self._hits_for_year(run.sql, run.hits, year, variable_years)
            if run.problems:
                if _not_asked(run.problems):
                    run.status = "not_asked"
                    run.note = " ".join(
                        f"{p.column} was asked only in "
                        f"{verify._years_text(variable_years.get((p.column or '').lower(), []))}."
                        for p in run.problems
                    )
                else:
                    run.status = "not_verified"
                    run.note = " ".join(dict.fromkeys(p.message for p in run.problems))
                continue
            try:
                result = await db.run_db(readonly_store.execute, run.sql)
            except readonly_store.ReadOnlyExecutionError as exc:
                logger.warning("verified SQL for %d failed to execute: %s", year, exc)
                run.status = "failed"
                run.problems = [verify.Problem("execution_error", str(exc))]
                continue
            if present.is_empty(result.rows):
                run.status = "empty"
                continue
            run.presented = present.present_result(
                result.columns, result.rows, sql=run.sql, hits=run.hits, year=year
            )
            run.truncated = result.truncated
            run.status = "answered"

        ordered = [runs[y] for y in sorted(runs)]
        answered = [run for run in ordered if run.status == "answered"]

        # Citations: every variable an answered query used, once.
        cited: dict[str, Citation] = {}
        for run in answered:
            for hit in present.variables_in(run.sql, run.hits):
                cited.setdefault(hit.variable_name, hit.to_citation())
        if cited:
            sql_state["citations"] = list(cited.values())
            yield events.citations(list(cited.values())), None

        for run in ordered:
            if run.sql:
                yield (
                    events.sql(
                        run.sql,
                        verified=not run.problems,
                        problems=[p.message for p in run.problems],
                    ),
                    None,
                )

        stacked = _stack(answered)
        if stacked is not None:
            columns, rows = stacked
            yield events.result(columns, rows, sql_gen.WEIGHT_COLUMN), None

        # query_log and "explain that" keep the generated (template) query.
        template_run = runs[template_year]
        sql_state["sql"] = template_run.sql or (answered[0].sql if answered else None)
        sql_state["verified"] = bool(answered)
        sql_state["notes"] = [
            dict(p.to_dict(), year=run.year) for run in ordered for p in run.problems
        ] or None
        if answered:
            sql_state["answered"] = True

        text = _per_year_text(ordered, stacked is not None, missing_years)
        for chunk in _chunk(text):
            yield events.token(chunk), chunk

    async def _log(
        self,
        *,
        question: str,
        standalone: str,
        conversation_uuid,
        message_id: int | None,
        intent: RouteIntent | None,
        verdict: Verdict | None,
        hits: list[Hit],
        started: float,
        sql_state: dict | None = None,
    ) -> None:
        sql_state = sql_state or {}
        await db.run_db(
            relational_store.write_query_log,
            question=question,
            conversation_id=conversation_uuid,
            message_id=message_id,
            rewritten_question=standalone if standalone != question else None,
            intent=intent,
            verdict=verdict,
            top_variable=hits[0].variable_name if hits else None,
            top_similarity=hits[0].similarity if hits else None,
            generated_sql=sql_state.get("sql"),
            sql_verified=sql_state.get("verified"),
            verification_notes=sql_state.get("notes") or None,
            retrieved=_retrieved_summary(hits),
            latency_ms=_elapsed_ms(started),
        )

    async def _log_error(
        self,
        question: str,
        standalone: str,
        conversation_uuid,
        intent: RouteIntent | None,
        hits: list[Hit],
        started: float,
        error: str,
    ) -> None:
        """Record a failed turn with verdict NULL (see relational_store)."""
        try:
            await db.run_db(
                relational_store.write_query_log,
                question=question,
                conversation_id=conversation_uuid,
                rewritten_question=standalone if standalone != question else None,
                intent=intent,
                verdict=None,
                top_variable=hits[0].variable_name if hits else None,
                top_similarity=hits[0].similarity if hits else None,
                retrieved=_retrieved_summary(hits),
                error=error[:2000],
                latency_ms=_elapsed_ms(started),
            )
        except Exception:  # noqa: BLE001
            # Telemetry must never mask the original failure.
            logger.exception("failed to write the error row to query_log")


def _rate_limit_message(exc: LLMRateLimitError) -> str:
    wait = ""
    if exc.retry_after_seconds:
        minutes = max(1, round(exc.retry_after_seconds / 60))
        wait = f" Try again in about {minutes} minute{'s' if minutes != 1 else ''}."
    scope = "daily " if exc.daily else ""
    return (
        f"The AI service's {scope}usage limit has been reached, so this question "
        f"could not be answered.{wait} Nothing was guessed."
    )


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _retrieved_summary(hits: list[Hit]) -> list[dict]:
    return [
        {
            "variable_name": hit.variable_name,
            "score": round(hit.similarity, 4),
            "section": hit.section_name,
            "page": hit.page,
        }
        for hit in hits
    ]


#: (verdict, closest, why, best_hits) — classify_presence's full return
#: shape, one entry per decomposed concept.
ConceptVerdict = tuple[Verdict, "Hit | None", str, "list[Hit]"]


def _chosen_names(
    best_hits: list[Hit], concept_verdicts: dict[str, ConceptVerdict] | None
) -> list[str]:
    """The judge's picks: its best variables for an undivided question, or
    each measured part's closest variable for a decomposed one."""
    if concept_verdicts:
        picks = [
            closest.variable_name
            for verdict, closest, _, _ in concept_verdicts.values()
            if verdict != "ABSENT" and closest is not None
        ]
    else:
        picks = [hit.variable_name for hit in best_hits]
    return list(dict.fromkeys(picks))


def _shortlist(
    question: str,
    verdict: Verdict,
    best_hits: list[Hit],
    hits: list[Hit],
    concept_verdicts: dict[str, ConceptVerdict] | None,
    hits_by_concept: dict[str, list[Hit]],
) -> list[dict]:
    """Shortlist groups for the `candidates` event: one for an undivided
    question, one per qualifying part of a decomposed one."""
    if concept_verdicts:
        groups = [
            shortlist.build_group(
                concept, v, best, retrieval.for_judge(hits_by_concept.get(concept, []))
            )
            for concept, (v, _closest, _why, best) in concept_verdicts.items()
        ]
    else:
        groups = [
            shortlist.build_group(question, verdict, best_hits, retrieval.for_judge(hits))
        ]
    return [group.to_dict() for group in groups if group is not None]


def _aggregate_verdict(concept_verdicts: dict[str, ConceptVerdict]) -> Verdict:
    """ABSENT only if every concept came back ABSENT.

    A compound question is answerable in part whenever any one of its
    concepts is measured — "is race measured? is insurance type measured?
    is psychological distress measured?" each has its own true answer, and
    the question should report what IS there rather than let one absent
    concept (or one that was never asked, if the researcher's sentence
    bundles five ideas) drag the whole thing down to a blanket refusal.
    """
    verdicts = [v for v, _, _, _ in concept_verdicts.values()]
    if any(v == "MEASURED" for v in verdicts):
        return "MEASURED"
    if any(v == "RELATED" for v in verdicts):
        return "RELATED"
    return "ABSENT"


def _primary_closest(concept_verdicts: dict[str, ConceptVerdict]) -> Hit | None:
    """The best non-ABSENT match, for the RELATED branch's single citation.

    Property 3 requires RELATED to carry exactly one citation regardless of
    how many concepts were judged, so this picks one rather than letting the
    multi-concept case grow that list.
    """
    candidates = [c for v, c, _, _ in concept_verdicts.values() if v != "ABSENT" and c]
    return max(candidates, key=lambda hit: hit.similarity, default=None)


def _combine_why(concept_verdicts: dict[str, ConceptVerdict]) -> str:
    """A short combined rationale, for the ABSENT message when every concept
    was absent. Joins rather than picking one, so a question naming several
    genuinely unmeasured concepts doesn't look like only one was checked."""
    reasons = [why for _, _, why, _ in concept_verdicts.values() if why]
    return " ".join(dict.fromkeys(reasons))  # de-duplicated, order preserved


def _citations_from_concept_verdicts(
    concept_verdicts: dict[str, ConceptVerdict],
    hits: list[Hit],
) -> list[Citation]:
    """One citation per concept that came back MEASURED or RELATED, each the
    judge's own best match for that concept — never a pool shared across all
    of them, and never the raw retrieval-similarity ranking, which is what
    let a different concept's higher-scored candidates crowd out the right
    variable for this one.

    Falls back to the ordinary top-similarity selection if every concept
    somehow had no judge-selected match, so this never yields nothing when
    `hits` is non-empty.
    """
    seen: set[str] = set()
    citations: list[Citation] = []
    for verdict, closest, _, _ in concept_verdicts.values():
        if verdict == "ABSENT" or closest is None or closest.variable_name in seen:
            continue
        seen.add(closest.variable_name)
        citations.append(closest.to_citation())
    return citations or generate.citations_from_hits(hits)


#: The year NHIS redesigned its questionnaire. Distinct from
#: SURVEY_YEARS_MIN (2017, the full historical range in theory): 2017-2018
#: exist as real NHIS years but use the pre-redesign format and are not
#: loaded by this version's parser, which only reads 2019 and later.
_REDESIGN_YEAR = 2019


@dataclass
class _YearRun:
    """One year of a multi-year statistics answer."""

    year: int
    sql: str = ""
    problems: list[verify.Problem] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    presented: present.Presented | None = None
    truncated: bool = False
    #: answered | not_asked | not_verified | no_table | empty | failed
    status: str = ""
    note: str = ""


def _not_asked(problems: list[verify.Problem]) -> bool:
    return bool(problems) and all(p.kind == "column_not_in_year" for p in problems)


def _stack(answered: list[_YearRun]) -> tuple[list[str], list[list]] | None:
    """One table with a year column, from every answered year whose table
    has the same columns as the first. None when nothing was answered.
    Years whose table is shaped differently are described in the text."""
    if not answered:
        return None
    headers = answered[0].presented.columns  # type: ignore[union-attr]
    rows: list[list] = []
    for run in answered:
        if run.presented.columns != headers:  # type: ignore[union-attr]
            continue
        rows.extend([run.year, *row] for row in run.presented.rows)  # type: ignore[union-attr]
    return ["Survey year", *headers], rows


def _per_year_text(
    runs: list[_YearRun], stacked: bool, missing_years: list[int]
) -> str:
    """The prose of a multi-year answer, all written by code. Each answered
    year gets its own sentence; every other year says why it has no number."""
    parts: list[str] = []
    answered = [run for run in runs if run.status == "answered"]
    if answered and stacked:
        parts.append("Results for each survey year, from the same query run on each year's data:")
    for run in answered:
        summary = run.presented.summary  # type: ignore[union-attr]
        if run.truncated:
            summary += f" Only the first {readonly_store.MAX_ROWS} rows are shown."
        parts.append(f"**{run.year}**: {summary}")

    reasons = {
        "not_asked": "not asked that year",
        "not_verified": "the query did not pass verification",
        "no_table": "that year's survey data is not loaded",
        "empty": "the query matched no respondents",
        "failed": "the query could not be run",
    }
    for status, reason in reasons.items():
        group = [run for run in runs if run.status == status]
        if not group:
            continue
        years = ", ".join(str(run.year) for run in group)
        details = " ".join(dict.fromkeys(run.note for run in group if run.note))
        parts.append(
            f"No figure for {years}: {reason}. {details}".rstrip()
        )

    if missing_years:
        parts.append(_year_coverage_note(missing_years))
    if len(answered) >= 2:
        parts.append(
            "This does not include a test of whether the difference between "
            "years is larger than would happen by chance; that needs "
            "survey-design-aware statistical software, not this tool."
        )
    elif not answered:
        parts.append("No year produced a verified figure, so no number is shown.")
    return "\n\n".join(parts)


def _year_coverage_note(missing_years: list[int]) -> str:
    """A plain statement of which requested years are not available, and
    why, rather than silently answering as if they were never asked about.

    Two distinct reasons are worth naming separately: years before the
    loaded range use a different, pre-redesign questionnaire NHIS has not
    been parsed for yet; years after it have not been surveyed or released
    by NHIS at all. Conflating the two ("not available") would make 2025
    sound like a data-loading gap rather than a year that does not exist.
    """
    pre = sorted(y for y in missing_years if y < _REDESIGN_YEAR)
    post = sorted(y for y in missing_years if y > SURVEY_YEARS_MAX)
    other = sorted(y for y in missing_years if _REDESIGN_YEAR <= y <= SURVEY_YEARS_MAX)

    parts: list[str] = []
    if pre:
        parts.append(
            f"{_list_years(pre)} use NHIS's pre-2019 questionnaire, which is "
            f"not loaded in this version"
        )
    if post:
        parts.append(f"{_list_years(post)} have not been surveyed or released by NHIS yet")
    if other:
        parts.append(f"{_list_years(other)} are not loaded in this version")
    return "Note: " + "; ".join(parts) + "." if parts else ""


def _list_years(years: list[int]) -> str:
    return ", ".join(str(y) for y in years)


def _citations_of(prior: dict) -> list[Citation]:
    """Rebuild the citations saved with a previous assistant message."""
    fields = Citation.__dataclass_fields__
    return [
        Citation(**{k: v for k, v in c.items() if k in fields})
        for c in (prior.get("citations") or [])
    ]


def _chunk(text: str) -> list[str]:
    """Split locally-composed text so it streams like generated text.

    Without this an ABSENT answer would arrive as one block while a MEASURED
    answer trickles in, and the UI's typing cursor would behave differently
    depending on the verdict.
    """
    return [part for part in re.split(r"(\s+)", text) if part]
