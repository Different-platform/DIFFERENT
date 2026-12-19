"""Reciprocal rank fusion (RRF): one ranking from several.

Each input list votes 1 / (k + rank) for every item in it; items are ordered
by the sum of their votes. An item ranked well by any list moves up, and an
item found by several lists beats one found by a single list at the same rank.
Only ranks are used, so the lists' own scores (cosine similarity, text rank)
never need to be put on a common scale. k = 60 is the value from the original
paper (Cormack, Clarke and Buettcher, 2009) and needs no tuning.

Used twice in retrieval: to merge exact-name, vector and keyword results for
one concept, and to merge the lists of several concepts so each concept keeps
a fair share of the candidate slots.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import replace

from services.api.domain import Hit

RRF_K = 60


def by_variable(hit: Hit) -> Hashable:
    return hit.variable_name


def by_variable_and_year(hit: Hit) -> Hashable:
    return (hit.variable_name, hit.survey_year)


def rrf(
    rankings: Sequence[Sequence[Hit]],
    *,
    key: Callable[[Hit], Hashable] = by_variable,
    k: int = RRF_K,
) -> list[Hit]:
    """Fuse ranked lists of hits into one, best first.

    Within a list only an item's first appearance counts. Each item is
    represented by its highest-similarity hit, returned as a copy with
    `score` set to its fused score, so the input hits are never modified.
    Ties are broken by the best rank the item reached in any list, then by
    the key, which makes the result independent of the order of `rankings`.
    """
    scores: dict[Hashable, float] = {}
    best_rank: dict[Hashable, int] = {}
    representative: dict[Hashable, Hit] = {}
    for ranking in rankings:
        seen: set[Hashable] = set()
        for rank, hit in enumerate(ranking, start=1):
            item = key(hit)
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
            current = representative.get(item)
            if current is None or _prefer(hit, current):
                representative[item] = hit
    order = sorted(scores, key=lambda item: (-scores[item], best_rank[item], str(item)))
    return [replace(representative[item], score=scores[item]) for item in order]


def _prefer(candidate: Hit, current: Hit) -> bool:
    """Deterministic choice of which copy of the same item to keep."""
    # Same similarity (the same variable across years usually has nearly the
    # same text): keep the most recent year, the codebook researchers use most.
    return (candidate.similarity, candidate.survey_year) > (
        current.similarity,
        current.survey_year,
    )
