"""Intent routing (Requirement 15.1).

Decides whether a question wants a codebook explanation, a computed number,
or both. This is a fixed branch in the pipeline, not an agent choosing its
own next action — the question shapes are enumerable, so a classification
call plus an if/else covers them, and the path stays comparable across runs
for the eval baseline.
"""

from __future__ import annotations

import json
import logging

from dataclasses import dataclass, field

from services.api.config import settings
from services.api.domain import RouteIntent
from services.api.llm.gateway import LLMGateway, LLMGatewayError, Message

logger = logging.getLogger(__name__)

VALID_INTENTS: frozenset[str] = frozenset({"codebook", "data", "both"})

#: Shared with decompose.py and the eval cache, so every place that asks for
#: survey wording asks the same way. The examples are deliberately topics
#: that are NOT in eval/retrieval_questions.json: an example that answers a
#: test question would make the test score say nothing about real questions.
SURVEY_TERMS_INSTRUCTIONS = """\
Also give "survey_terms": 2 or 3 short phrases saying how a household health \
survey codebook would word the topic asked about, using the words a survey \
question or variable label would use rather than the researcher's words. \
Examples: "heart attack" -> "ever told you had a myocardial infarction"; \
"being a caregiver" -> "provide care or assistance to a family member"; \
"trouble walking" -> "difficulty walking or climbing steps". Name only the \
topic, never a statistic, year, \
or population ("percent of adults in 2022" is not a term). These phrases \
are used only to search the codebook; give your best guess even if unsure \
NHIS asks about it, and an empty list if the question names no topic.\
"""

#: At most this many phrases are used, whatever the model returns.
MAX_SURVEY_TERMS = 3


@dataclass(frozen=True)
class Route:
    intent: RouteIntent
    #: Codebook-style wording of the topic, for search only. Never shown,
    #: never cited: a wrong phrase can at worst add a wrong candidate, which
    #: the judge and the shortlist then expose.
    survey_terms: tuple[str, ...] = field(default_factory=tuple)


SYSTEM_PROMPT_WITH_TERMS = """\
Classify what a health researcher's question about the U.S. National Health \
Interview Survey (NHIS) is asking for.

codebook - asks what the survey measures, how a question was worded, what a \
variable means, which codes it uses, or who was asked it. Answerable from the \
codebook alone.

data - asks for a computed figure from respondent data: a mean, percentage, \
rate, count, distribution, or crosstab.

both - asks what is measured AND for a figure computed from it.

{SURVEY_TERMS}

Respond with JSON only:
{"intent": "codebook" | "data" | "both", "survey_terms": ["...", "..."]}\
""".replace("{SURVEY_TERMS}", SURVEY_TERMS_INSTRUCTIONS)


#: The prompt on GitHub main, unchanged: used while survey terms are off.
SYSTEM_PROMPT = """\
Classify what a health researcher's question about the U.S. National Health \
Interview Survey (NHIS) is asking for.

codebook - asks what the survey measures, how a question was worded, what a \
variable means, which codes it uses, or who was asked it. Answerable from the \
codebook alone.

data - asks for a computed figure from respondent data: a mean, percentage, \
rate, count, distribution, or crosstab.

both - asks what is measured AND for a figure computed from it.

Respond with JSON only:
{"intent": "codebook" | "data" | "both"}\
"""

def _payload(raw: str) -> dict | None:
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _parse_intent(raw: str) -> RouteIntent | None:
    payload = _payload(raw)
    if payload is None:
        lowered = raw.lower()
        for candidate in ("both", "codebook", "data"):
            if candidate in lowered:
                return candidate  # type: ignore[return-value]
        return None
    intent = str(payload.get("intent", "")).strip().lower()
    return intent if intent in VALID_INTENTS else None  # type: ignore[return-value]


def parse_survey_terms(value) -> tuple[str, ...]:
    """Clean a model-returned list of phrases: strings only, trimmed, no
    duplicates (case-insensitive), at most MAX_SURVEY_TERMS, each short."""
    if not isinstance(value, list):
        return ()
    terms: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        term = " ".join(item.split())[:80]
        if term and term.lower() not in {t.lower() for t in terms}:
            terms.append(term)
    return tuple(terms[:MAX_SURVEY_TERMS])


def parse_route(raw: str) -> Route | None:
    intent = _parse_intent(raw)
    if intent is None:
        return None
    payload = _payload(raw) or {}
    return Route(intent=intent, survey_terms=parse_survey_terms(payload.get("survey_terms")))


async def route(question: str, *, gateway: LLMGateway) -> Route:
    """Classify a question's intent, and word its topic the way the codebook
    would, in one call. Intent defaults to `codebook`.

    `codebook` is the safe default: it answers from cited codebook content.
    Defaulting to `data` would push a question toward generated SQL and a
    number, which is the path where being wrong is most costly.

    The survey wording rides on this call because it runs for every
    question anyway: on Groq's free tier (100 requests a day) a separate call
    would cost researchers questions.
    """
    response = await gateway.complete(
        system=SYSTEM_PROMPT_WITH_TERMS if settings.survey_terms_enabled else SYSTEM_PROMPT,
        messages=[Message(role="user", content=f"Question: {question}")],
        temperature=0.0,
        response_format="json",
        stage="router",
    )
    parsed = parse_route(response.text)
    if parsed is None:
        logger.warning("router returned an unparseable intent: %r", response.text[:200])
        return Route(intent="codebook")
    return parsed


async def classify(question: str, *, gateway: LLMGateway) -> RouteIntent:
    """The intent alone (see `route`)."""
    return (await route(question, gateway=gateway)).intent
