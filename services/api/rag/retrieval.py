"""Question embedding and candidate retrieval (Requirement 1.1, 1.4).

`retrieve()` is the whole retrieval stage of the pipeline: which years to
search, one search per concept per year, dedupe, and the inputs of a derived
measure. The orchestrator and the retrieval scorer (`eval/retrieval_scorer.py`)
both call it, so the scorer measures exactly what production does.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field, replace

import psycopg

from services.api.domain import Hit, RouteIntent, SectionHit
from services.api.rag import decompose, derivations, fusion, lexical, rerank, scope
from services.api.store import db, vector_store

logger = logging.getLogger(__name__)

RETRIEVAL_LIMIT = 8

#: Statistics questions retrieve a few more candidates. A derived measure such
#: as BMI needs every input variable (height AND weight) to be retrieved, and a
#: lower-ranked input silently turns "computable" into "not measured".
RETRIEVAL_LIMIT_DATA = 10

#: Per-concept limit once a question has been decomposed into more than one
#: concept. Lower than RETRIEVAL_LIMIT/RETRIEVAL_LIMIT_DATA on purpose: each
#: concept gets its own clean search rather than competing for a shared pool,
#: so it does not need as many candidates to surface its own best match.
RETRIEVAL_LIMIT_PER_CONCEPT = 6

#: A search across every year returns the same variable once per year it was
#: asked: 8 rows for "food insecurity" were FDSCAT3_A and FDSCAT4_A five times
#: each, leaving the judge two candidates instead of eight. An all-years search
#: therefore fetches this many times the pool and keeps the best row of each
#: distinct variable. Five is the number of loaded years.
ALL_YEARS_OVERFETCH = 5

#: Candidates taken from each of vector and keyword search before they are
#: fused. Larger than the per-concept limit so a variable ranked low by one
#: method but high by the other can still reach the top.
CANDIDATE_POOL = 20

#: Fused score given to a variable the researcher named, above any score
#: reciprocal rank fusion can produce (at most 2 / 61 with two lists).
NAMED_SCORE = 1.0


@dataclass
class RetrievalResult:
    """Everything the later stages need from retrieval."""

    concepts: list[str]
    hits: list[Hit]
    hits_by_concept: dict[str, list[Hit]] = field(default_factory=dict)
    search_years: list[int | None] = field(default_factory=list)
    missing_years: list[int] = field(default_factory=list)


def terms_for_concepts(
    concepts: list[str],
    *,
    decomposed_terms: dict[str, tuple[str, ...]] | None,
    route_terms: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    """Which survey phrasings to search with for each concept.

    A decomposed question uses decomposition's per-concept phrasings. An
    undecomposed one is a single topic searched as the question and as its
    bare phrase ("loneliness"), so the router's phrasings apply to both.
    """
    if decomposed_terms is not None:
        return {c: decomposed_terms[c] for c in concepts if c in decomposed_terms}
    return {c: route_terms for c in concepts} if route_terms else {}


def build_concepts(standalone: str, decomposed: list[str] | None = None) -> list[str]:
    """The texts to search with: the decomposed concepts (or the question
    itself), plus the bare topic of a "does NHIS measure X" question.

    A "does/is NHIS measure/ask/track X" question is one concept, not
    compound, but the template wording itself dilutes the embedding badly
    enough to miss the real variable entirely ("Does NHIS ask about sleep
    duration?" misses SLPHOURS_A outright; the bare phrase "sleep duration"
    ranks it #1). The stripped phrase is an extra retrieval pass; the
    per-concept merge/judge/dedupe logic already treats "measured by any
    concept" as measured, so this costs one more retrieval and no LLM call.
    """
    # Concepts that only restate the population or the period ("age 18 and
    # older", "survey year") are not searched: the year logic handles time,
    # and every respondent is an adult.
    measured = [c for c in decomposed or [] if not scope.is_scope_only(c)]
    concepts = measured or [standalone]
    bare_concept = decompose.extract_bare_concept(standalone)
    if bare_concept and bare_concept not in concepts:
        concepts.append(bare_concept)
    return concepts


async def retrieve(
    standalone: str,
    concepts: list[str],
    *,
    intent: RouteIntent | None,
    survey_year: int | None,
    embedder,
    survey_terms: dict[str, tuple[str, ...]] | None = None,
) -> RetrievalResult:
    """Run the retrieval stage for an already-routed, year-resolved question.

    `survey_terms` maps a concept to codebook-style phrasings of it
    (router.Route.survey_terms, decompose.decompose_with_terms), each
    searched alongside the concept itself.
    """
    survey_terms = survey_terms or {}
    # A question comparing two periods ("2017-2019" vs "2023-2025") needs
    # retrieval against every year actually relevant, not the one year
    # scope.resolve_year() picks for an ordinary question. Without this,
    # K6SPD_A (asked only in 2021) is invisible to a question scoped to 2023
    # by default, regardless of how well it matches the concept — the year
    # filter excludes it before similarity is even considered.
    search_years: list[int | None] = [survey_year]
    missing_years: list[int] = []
    requested_years: list[int] = []
    if scope.asks_for_several_years(standalone):
        loaded_years = await db.run_db(vector_store.loaded_survey_years)
        requested_years = scope.requested_years(standalone, loaded_years)
    if len(requested_years) >= 2:
        usable_years = sorted(set(requested_years) & set(loaded_years))
        if usable_years:
            search_years = usable_years
            missing_years = sorted(set(requested_years) - set(loaded_years))

    per_concept_limit = (
        RETRIEVAL_LIMIT_DATA if intent in ("data", "both") else RETRIEVAL_LIMIT
    )
    if len(concepts) > 1:
        per_concept_limit = RETRIEVAL_LIMIT_PER_CONCEPT

    extra_names = await _names_for_concepts(standalone, concepts, embedder)

    hits_by_concept: dict[str, list[Hit]] = {}
    #: One ranked list per (concept, year), for the cross-concept merge.
    rankings: list[list[Hit]] = []
    for concept in concepts:
        vector = await embed_question(concept, embedder)
        phrasings = [
            (term, await embed_question(term, embedder))
            for term in survey_terms.get(concept, ())
            if term.strip().lower() != concept.strip().lower()
        ]
        db_started = time.monotonic()
        concept_hits: list[Hit] = []
        for year in search_years:
            ranked = await search_concept(
                concept,
                vector,
                survey_year=year,
                limit=per_concept_limit,
                extra_names=extra_names.get(concept, ()),
                phrasings=phrasings,
            )
            rankings.append(ranked)
            concept_hits.extend(ranked)
        logger.info(
            "retrieval concept=%r phrasings=%s db_search=%dms (years=%s) top=%s",
            concept,
            [term for term, _ in phrasings],
            int((time.monotonic() - db_started) * 1000),
            search_years,
            [hit.variable_name for hit in concept_hits[:5]],
        )
        hits_by_concept[concept] = concept_hits

    # Each concept and year is its own ranked list, merged by rank so every
    # concept keeps a fair share of the slots (a strong first concept no
    # longer crowds out "by sex"). Across more than one year, two hits for
    # the same variable are a real fact worth keeping (available in one
    # year, not the other) rather than noise to collapse.
    key = fusion.by_variable_and_year if len(search_years) > 1 else fusion.by_variable
    hits = fusion.rrf(rankings, key=key)
    if intent in ("data", "both") and survey_year is not None:
        hits = await with_derivation_inputs(standalone, hits, survey_year)

    await attach_years(hits, *hits_by_concept.values())

    return RetrievalResult(
        concepts=concepts,
        hits=hits,
        hits_by_concept=hits_by_concept,
        search_years=search_years,
        missing_years=missing_years,
    )


async def search_concept(
    concept: str,
    vector: list[float],
    *,
    survey_year: int | None,
    limit: int,
    extra_names: tuple[str, ...] | list[str] = (),
    phrasings: list[tuple[str, list[float]]] | tuple = (),
) -> list[Hit]:
    """Hybrid search for one concept in one year (or all years).

    1. Exact names typed in the concept ("K6SPD_A"), plus `extra_names`,
       first, found in whatever year they exist.
    2. Vector search and keyword search, `CANDIDATE_POOL` each, for the
       concept and for each of its survey phrasings ((text, vector) pairs),
       all merged by reciprocal rank fusion. A phrasing is one more ranked
       list, never another concept: it costs searches, not a judge call.
    3. With RERANKER_MODEL set, a cross-encoder reorders the top fused
       candidates (rag/rerank.py). Named variables stay first.

    Returns at most `limit` distinct variables, best first, with `score` set.
    """
    names = lexical.variable_names_in(concept) + [
        n for n in extra_names if n not in lexical.variable_names_in(concept)
    ]
    named: list[Hit] = []
    if names:
        named = first_per_variable(
            await db.run_db(
                vector_store.get_variables_by_name,
                names,
                survey_year=survey_year,
                query_vector=vector,
            )
        )
    if lexical.is_variable_name(concept):
        # The concept is nothing but a name: its candidates are that variable.
        return [replace(hit, score=NAMED_SCORE) for hit in named][:limit]

    rankings: list[list[Hit]] = []
    for text, text_vector in [(concept, vector), *phrasings]:
        rankings.extend(await _vector_and_keyword(text, text_vector, survey_year))
    named_set = {hit.variable_name for hit in named}
    fused = [hit for hit in fusion.rrf(rankings) if hit.variable_name not in named_set]
    reranker = rerank.get_reranker()
    if reranker is not None:
        fused = await rerank.rerank(concept, fused, reranker)
    return ([replace(hit, score=NAMED_SCORE) for hit in named] + fused)[:limit]


async def _vector_and_keyword(
    text: str, vector: list[float], survey_year: int | None
) -> list[list[Hit]]:
    """The vector ranking and the keyword ranking for one search text."""
    pool = CANDIDATE_POOL * (ALL_YEARS_OVERFETCH if survey_year is None else 1)
    by_vector = dedupe_by_variable(
        await db.run_db(
            vector_store.search_variables, vector, survey_year=survey_year, limit=pool
        )
    )
    weighted = await keyword_weights(text)
    by_keyword = (
        first_per_variable(
            await db.run_db(
                vector_store.search_keywords,
                weighted,
                vector,
                survey_year=survey_year,
                limit=pool,
            )
        )
        if weighted
        else []
    )
    return [by_vector[:CANDIDATE_POOL], by_keyword[:CANDIDATE_POOL]]


#: A lexeme in more than this share of codebook rows (about 92 of 3,057) is
#: too common to say which variable a question means, and is left to vector
#: search. "insurance" (11%) and "coverage" (7%) matched every HIKIND*_A
#: plan-type variable and pushed HICOV_A out of "any health insurance
#: coverage"; "cancer" (13%) matched every screening question. Words that
#: pick out a topic stay: "veteran" (0.3%), "rural", "poverty", "alcohol",
#: "sleep", "education", "sex". Chosen on the retrieval test set: 3% gave
#: top-5 31/45 versus 30 at 8% and 15%.
MAX_LEXEME_SHARE = 0.03

_lexeme_stats: tuple[int, dict[str, int]] | None = None
_lexeme_cache: dict[str, list[str]] = {}
_LEXEME_CACHE_SIZE = 1024


async def keyword_weights(text: str) -> dict[str, float]:
    """IDF weight, log(rows / rows containing it), for each searchable lexeme
    of `text`. Generic survey words, variable names (found by exact lookup),
    words not in the codebook, and words in more than MAX_LEXEME_SHARE of
    rows are dropped."""
    global _lexeme_stats
    terms = lexical.keyword_terms(text)
    if not terms:
        return {}
    if _lexeme_stats is None:
        _lexeme_stats = await db.run_db(vector_store.lexeme_frequencies)
    lexemes = _lexeme_cache.get(terms)
    if lexemes is None:
        lexemes = await db.run_db(vector_store.lexemes_of, terms)
        if len(_lexeme_cache) >= _LEXEME_CACHE_SIZE:
            _lexeme_cache.clear()
        _lexeme_cache[terms] = lexemes
    return weigh_lexemes(lexemes, *_lexeme_stats)


def weigh_lexemes(
    lexemes: list[str], total_rows: int, frequencies: dict[str, int]
) -> dict[str, float]:
    """Pure part of `keyword_weights`, separated for testing."""
    weights: dict[str, float] = {}
    for lexeme in lexemes:
        count = frequencies.get(lexeme, 0)
        if count == 0 or total_rows == 0 or count / total_rows > MAX_LEXEME_SHARE:
            continue
        weights[lexeme] = math.log(total_rows / count)
    return weights


def reset_lexeme_cache() -> None:
    """Forget cached word statistics (after re-ingestion, or between tests)."""
    global _lexeme_stats
    _lexeme_stats = None
    _lexeme_cache.clear()


async def _names_for_concepts(
    standalone: str, concepts: list[str], embedder
) -> dict[str, list[str]]:
    """Give each variable named in the question, but in none of its concepts,
    to the concept it is most similar to.

    Decomposition can drop a typed name: "Which recode, FDSCAT4_A or
    FDSCAT3_A, ..." became "adult 4-category food security status". The name
    still has to be searched, without paying for an extra concept (each
    concept costs a judge call).
    """
    in_concepts = {name for c in concepts for name in lexical.variable_names_in(c)}
    missing = [n for n in lexical.variable_names_in(standalone) if n not in in_concepts]
    if not missing:
        return {}
    if len(concepts) == 1:
        return {concepts[0]: missing}
    best: dict[str, tuple[float, str]] = {}
    for concept in concepts:
        vector = await embed_question(concept, embedder)
        for hit in await db.run_db(
            vector_store.get_variables_by_name, missing, query_vector=vector
        ):
            current = best.get(hit.variable_name)
            if current is None or hit.similarity > current[0]:
                best[hit.variable_name] = (hit.similarity, concept)
    assigned: dict[str, list[str]] = {}
    for name, (_, concept) in best.items():
        assigned.setdefault(concept, []).append(name)
    return assigned


#: Candidates the judge reads per concept. Each one costs prompt tokens, and
#: the free tier allows 8,000 tokens a minute: five years of ten candidates
#: each was a 8,674-token judge prompt.
JUDGE_LIMIT = 10


def for_judge(hits: list[Hit], limit: int = JUDGE_LIMIT) -> list[Hit]:
    """Each variable once, best first, at most `limit`. A search across
    several years returns one row per year a variable was asked; the judge
    needs the variable, and its `years_available` already says which years."""
    return dedupe_by_variable(hits)[:limit]


def first_per_variable(hits: list[Hit]) -> list[Hit]:
    """Keep each variable's first hit, preserving order (the list's own
    ranking, e.g. text rank, rather than similarity)."""
    seen: set[str] = set()
    kept: list[Hit] = []
    for hit in hits:
        if hit.variable_name not in seen:
            seen.add(hit.variable_name)
            kept.append(hit)
    return kept


async def attach_years(*hit_lists: list[Hit]) -> None:
    """Record on every hit the survey years its variable was asked in, so the
    judge, the answer and the citation card can say "asked only in 2020 and
    2021". One query for all names."""
    every_hit = [hit for hits in hit_lists for hit in hits]
    names = sorted({hit.variable_name for hit in every_hit})
    if not names:
        return
    years = await db.run_db(vector_store.years_for_variables, names)
    for hit in every_hit:
        hit.years_available = list(years.get(hit.variable_name, []))


async def with_derivation_inputs(
    question: str, hits: list[Hit], survey_year: int
) -> list[Hit]:
    """Add the inputs of a known derived measure (BMI -> height, weight).

    Appended at the end with the lowest score already present, so they are
    visible to the judge and the SQL generator without outranking what
    retrieval actually found (a fetched variable would otherwise carry a
    meaningless similarity of 1.0).
    """
    present_names = {hit.variable_name for hit in hits}
    floor = min((hit.similarity for hit in hits), default=0.0)
    scores = [hit.score for hit in hits if hit.score is not None]
    extra: list[Hit] = []
    for name in derivations.required_inputs(question):
        if name in present_names:
            continue
        found = await db.run_db(vector_store.get_variable, survey_year, name)
        if found is not None:
            found.similarity = floor
            found.score = min(scores) if scores else None
            extra.append(found)
    return hits + extra


async def embed_question(question: str, embedder) -> list[float]:
    """Embed a question without blocking the event loop.

    sentence-transformers inference is synchronous CPU work taking tens of
    milliseconds. Running it inline would stall every other in-flight request
    on the single container, which is the specific risk flagged for 30-40
    concurrent researchers (Requirement 19), so it goes to a worker thread.
    """
    return await asyncio.to_thread(embedder.encode_query, question)


async def search(
    question: str,
    *,
    conn: psycopg.Connection,
    embedder,
    survey_year: int | None = None,
    limit: int = 8,
) -> list[Hit]:
    """Retrieve the nearest codebook variables for a question."""
    vector = await embed_question(question, embedder)
    return await asyncio.to_thread(
        vector_store.search_variables,
        conn,
        vector,
        survey_year=survey_year,
        limit=limit,
    )


async def search_with_sections(
    question: str,
    *,
    conn: psycopg.Connection,
    embedder,
    survey_year: int | None = None,
    limit: int = 8,
    section_limit: int = 3,
) -> tuple[list[Hit], list[SectionHit]]:
    """Retrieve variables plus the sections they cluster in.

    Section hits give an answer the vocabulary to say *where* in the survey a
    concept lives, which is often what a researcher actually wants.
    """
    vector = await embed_question(question, embedder)

    hits = await asyncio.to_thread(
        vector_store.search_variables,
        conn,
        vector,
        survey_year=survey_year,
        limit=limit,
    )
    sections = await asyncio.to_thread(
        vector_store.search_sections,
        conn,
        vector,
        survey_year=survey_year,
        limit=section_limit,
    )
    return hits, sections


def dedupe_by_variable(hits: list[Hit]) -> list[Hit]:
    """Keep the highest-scoring hit per variable name.

    Relevant once more than one survey year is ingested: the same variable
    appears in each year and would otherwise fill the candidate list with
    near-duplicates of itself.
    """
    best: dict[str, Hit] = {}
    for hit in hits:
        existing = best.get(hit.variable_name)
        if existing is None or hit.rank_key > existing.rank_key:
            best[hit.variable_name] = hit
    return sorted(best.values(), key=lambda h: h.rank_key, reverse=True)


def dedupe_by_variable_and_year(hits: list[Hit]) -> list[Hit]:
    """Keep the highest-scoring hit per (variable name, survey year) pair.

    For a question comparing two specific years, collapsing across years the
    way `dedupe_by_variable` does would be the wrong kind of deduplication:
    a variable asked only in one of the requested years (K6SPD_A is asked in
    2021 and nowhere else in 2019-2023) needs its year preserved so the judge
    and the answer can say which year it is and is not available in, rather
    than losing that fact to a dedupe step that only ever expected one
    relevant year at a time.
    """
    best: dict[tuple[str, int], Hit] = {}
    for hit in hits:
        key = (hit.variable_name, hit.survey_year)
        existing = best.get(key)
        if existing is None or hit.rank_key > existing.rank_key:
            best[key] = hit
    return sorted(best.values(), key=lambda h: h.rank_key, reverse=True)
