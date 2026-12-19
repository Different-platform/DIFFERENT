"""Core domain types shared by the pipeline and the API surface.

Field names here deliberately match the frontend contract in
`ui-template/src/lib/differ/types.ts` (snake_case, `section` rather than
`section_name` on a citation). Keeping them identical is what lets the real
SSE reader drop into the UI without touching a component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

Verdict = Literal["MEASURED", "RELATED", "ABSENT"]
RouteIntent = Literal["codebook", "data", "both"]


@dataclass(frozen=True)
class ValueLabel:
    code: Decimal
    label: str
    is_sentinel: bool
    frequency: int | None = None
    percent: Decimal | None = None


@dataclass(frozen=True)
class Citation:
    """What the UI renders on a citation card (Requirement 2.1).

    All four of variable_name, section, page, and survey_year are required —
    a citation missing any of them cannot be checked against the codebook,
    which defeats the point.
    """

    variable_name: str
    section: str
    page: int
    survey_year: int
    description: str | None = None
    question_text: str | None = None
    #: Every survey year this variable was asked in, when known. `survey_year`
    #: is the one year the cited page comes from.
    years: tuple[int, ...] | None = None

    def to_dict(self) -> dict:
        return {
            "variable_name": self.variable_name,
            "section": self.section,
            "page": self.page,
            "survey_year": self.survey_year,
            "description": self.description,
            "question_text": self.question_text,
            "years": list(self.years) if self.years else None,
        }


@dataclass
class Hit:
    """One retrieved codebook variable with its similarity score."""

    variable_name: str
    survey_year: int
    page: int
    similarity: float

    section_code: str | None = None
    section_name: str | None = None
    module: str | None = None
    description: str | None = None
    question_text: str | None = None
    keywords: str | None = None
    universe: str | None = None
    universe_description: str | None = None
    data_type: str | None = None
    is_recode: bool = False
    #: A measured quantity (age, height, weight), not answer codes. Its
    #: labels are only a top code and missing-data codes, so any value in
    #: range is valid, and an average of it is meaningful.
    is_continuous: bool = False
    value_labels: list[ValueLabel] = field(default_factory=list)
    #: Every loaded survey year this variable was asked in. Filled after
    #: retrieval; empty when not looked up.
    years_available: list[int] = field(default_factory=list)
    #: Fused ranking score (rag/fusion.py), set by hybrid retrieval. Orders
    #: candidates; `similarity` stays the cosine similarity shown to the judge.
    score: float | None = None

    @property
    def rank_key(self) -> float:
        """What candidates are ordered by: the fused score when present."""
        return self.score if self.score is not None else self.similarity

    @property
    def substantive_labels(self) -> list[ValueLabel]:
        return [vl for vl in self.value_labels if not vl.is_sentinel]

    @property
    def sentinel_labels(self) -> list[ValueLabel]:
        return [vl for vl in self.value_labels if vl.is_sentinel]

    def to_citation(self) -> Citation:
        return Citation(
            variable_name=self.variable_name,
            section=self.section_name or self.section_code or "Uncategorized",
            page=self.page,
            survey_year=self.survey_year,
            description=self.description,
            question_text=self.question_text or None,
            years=tuple(self.years_available) or None,
        )


@dataclass(frozen=True)
class SectionHit:
    code: str
    name: str
    survey_year: int
    similarity: float
    n_variables: int | None = None


#: Years the platform covers (Requirement 10.1). Used to validate requests.
SURVEY_YEARS_MIN = 2017
SURVEY_YEARS_MAX = 2023
SURVEY_YEARS: tuple[int, ...] = tuple(range(SURVEY_YEARS_MIN, SURVEY_YEARS_MAX + 1))
