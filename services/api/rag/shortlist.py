"""The candidate shortlist (Phase 6): 3-5 variables a researcher can compare.

When the app is unsure (RELATED), or when several variables fit (MEASURED
with more than one judge pick), the researcher sees a short list of the
variables the judge considered, each with its question text and the years it
was asked, and decides. Picking one confidently is how a wrong variable
reaches a paper; saying "not measured" too quickly is the other mistake, and
the shortlist makes both visible.

Rules:
- Only variables the judge was shown. The list explains the judge's choice;
  it is never a second, unjudged search.
- The judge's picks first, marked `chosen`, then the other candidates in
  retrieval order.
- ABSENT shows nothing (Requirement 3.2): offering variables for a concept
  the survey does not measure is the mistake the judge exists to prevent.
- A list of one is just the citation, so it is not sent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from services.api.domain import Hit, Verdict
from services.api.store.vector_store import is_non_substantive

MAX_CANDIDATES = 5
MIN_CANDIDATES = 2


@dataclass
class CandidateGroup:
    #: What the candidates are for: the question, or one part of it.
    concept: str
    verdict: Verdict
    candidates: list[Hit] = field(default_factory=list)
    chosen: set[str] = field(default_factory=set)

    def to_dict(self) -> dict:
        return {
            "concept": self.concept,
            "verdict": self.verdict,
            "candidates": [
                {
                    "variable_name": hit.variable_name,
                    "description": hit.description,
                    "question_text": hit.question_text or None,
                    "section": hit.section_name or hit.section_code or "Uncategorized",
                    "page": hit.page,
                    "survey_year": hit.survey_year,
                    "years": list(hit.years_available) or None,
                    "chosen": hit.variable_name in self.chosen,
                }
                for hit in self.candidates
            ],
        }


def build_group(
    concept: str,
    verdict: Verdict,
    best_hits: list[Hit],
    judged_hits: list[Hit],
    *,
    max_size: int = MAX_CANDIDATES,
) -> CandidateGroup | None:
    """The shortlist for one concept, or None when none should be shown."""
    if verdict == "ABSENT":
        return None
    judged_names = {hit.variable_name for hit in judged_hits}
    picks = _distinct([hit for hit in best_hits if hit.variable_name in judged_names])
    if verdict == "MEASURED" and len(picks) < 2:
        return None
    candidates = _distinct(picks + judged_hits)[:max_size]
    if len(candidates) < MIN_CANDIDATES:
        return None
    return CandidateGroup(
        concept=concept,
        verdict=verdict,
        candidates=candidates,
        chosen={hit.variable_name for hit in picks},
    )


def _distinct(hits: list[Hit]) -> list[Hit]:
    """First hit per variable name, order kept, administrative flags and
    design variables dropped."""
    seen: set[str] = set()
    kept: list[Hit] = []
    for hit in hits:
        if hit.variable_name in seen or is_non_substantive(hit.variable_name):
            continue
        seen.add(hit.variable_name)
        kept.append(hit)
    return kept
