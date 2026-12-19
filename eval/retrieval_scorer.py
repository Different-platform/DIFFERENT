"""Search-only scorer: does retrieval find the right variables?

Runs the production retrieval stage (`retrieval.retrieve`) on every question in
`eval/retrieval_questions.json` and reports, for each question, the rank of the
best acceptable variable for every concept the question needs. No judge, no
SQL and no answer writing, so a full run makes **no Groq calls** and takes
seconds. That is what makes it usable many times a day without spending the
researchers' free-tier quota.

Two things the real pipeline does with an LLM are replaced:

- **Routing.** Each question carries its `intent` in the test file.
- **Decomposition.** Compound questions are split by `decompose.decompose`,
  an LLM call. Its output is cached in `eval/cache/decompose.json`. Fill or
  refresh the cache with `--refresh-cache` (one small Groq call per compound
  question). A compound question missing from the cache is searched as one
  concept and flagged in the report.

Each question is scored under two year-selector conditions, because the
selector changes what retrieval can see:

- `selector-2023`: the UI default.
- `all-years`: the "All years" option (no year sent).

Usage, from the repo root:
    .venv/bin/python -m eval.retrieval_scorer
    .venv/bin/python -m eval.retrieval_scorer --save eval/retrieval_baseline.json
    .venv/bin/python -m eval.retrieval_scorer --compare eval/retrieval_baseline.json
    .venv/bin/python -m eval.retrieval_scorer --refresh-cache
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from services.api.domain import Hit
from services.api.rag import decompose, retrieval, scope

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "retrieval_questions.json"
CACHE_PATH = EVAL_DIR / "cache" / "decompose.json"

#: Year-selector conditions: name -> the year the UI would send.
CONDITIONS: dict[str, int | None] = {"selector-2023": 2023, "all-years": None}

CUTOFFS = (1, 5, 10)


@dataclass
class QuestionScore:
    id: str
    condition: str
    expect_verdict: str
    #: Best rank (1-based) of any acceptable variable, per expected group.
    #: None means the group was not retrieved at all.
    group_ranks: list[int | None]
    nice_ranks: dict[str, int | None] = field(default_factory=dict)
    concepts: list[str] = field(default_factory=list)
    search_years: list[int | None] = field(default_factory=list)
    top: list[str] = field(default_factory=list)
    decompose_cached: bool = True

    @property
    def scored(self) -> bool:
        """ABSENT questions have nothing to find, so they do not count."""
        return bool(self.group_ranks)

    def passed_at(self, k: int) -> bool:
        return self.scored and all(r is not None and r <= k for r in self.group_ranks)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["passed_at"] = {str(k): self.passed_at(k) for k in CUTOFFS}
        return data


def rankings_of(result: retrieval.RetrievalResult) -> list[list[str]]:
    """Every ranked list a later stage sees, as variable names.

    The merged list goes to SQL generation; each concept's own list goes to
    the per-concept judge. A concept list searched across several years is
    the concatenation of per-year searches, so it is re-sorted by similarity
    (best hit per variable) before ranks are read off it.
    """
    lists = [[hit.variable_name for hit in _best_per_variable(result.hits)]]
    if len(result.hits_by_concept) > 1:
        for hits in result.hits_by_concept.values():
            lists.append([hit.variable_name for hit in _best_per_variable(hits)])
    return lists


def _best_per_variable(hits: list[Hit]) -> list[Hit]:
    return retrieval.dedupe_by_variable(hits)


def best_rank(acceptable: list[str], rankings: list[list[str]]) -> int | None:
    """The best 1-based position of any acceptable name across the lists."""
    wanted = set(acceptable)
    best: int | None = None
    for names in rankings:
        for index, name in enumerate(names, start=1):
            if name in wanted:
                if best is None or index < best:
                    best = index
                break
    return best


def score_question(
    spec: dict,
    condition: str,
    result: retrieval.RetrievalResult,
    *,
    decompose_cached: bool = True,
) -> QuestionScore:
    rankings = rankings_of(result)
    return QuestionScore(
        id=spec["id"],
        condition=condition,
        expect_verdict=spec["expect_verdict"],
        group_ranks=[best_rank(group, rankings) for group in spec.get("expect_groups", [])],
        nice_ranks={name: best_rank([name], rankings) for name in spec.get("nice_to_have", [])},
        concepts=list(result.concepts),
        search_years=list(result.search_years),
        top=rankings[0][:5],
        decompose_cached=decompose_cached,
    )


def summarize(scores: list[QuestionScore]) -> dict[str, Any]:
    """Pass rates per condition, over questions that have something to find."""
    summary: dict[str, Any] = {}
    for condition in dict.fromkeys(s.condition for s in scores):
        scored = [s for s in scores if s.condition == condition and s.scored]
        total = len(scored)
        row: dict[str, Any] = {"scored": total}
        for k in CUTOFFS:
            passed = sum(1 for s in scored if s.passed_at(k))
            row[f"top{k}"] = passed
            row[f"top{k}_rate"] = round(passed / total, 4) if total else 0.0
        row["not_found"] = sum(
            1 for s in scored if any(r is None for r in s.group_ranks)
        )
        summary[condition] = row
    return summary


# --------------------------------------------------------------------------
# Decomposition cache
# --------------------------------------------------------------------------


def load_cache(path: Path = CACHE_PATH) -> dict[str, list[str]]:
    if path.exists():
        return json.loads(path.read_text())
    return {}


TERMS_CACHE_PATH = EVAL_DIR / "cache" / "survey_terms.json"

#: Batched version of the production wording request: the same instructions
#: (router.SURVEY_TERMS_INSTRUCTIONS), applied to many questions in one call.
_BATCH_PROMPT = """\
Health researchers asked these questions about the U.S. National Health \
Interview Survey (NHIS). Each item is a question and, under it, the concepts \
to word. For every concept give survey_terms as described:

{instructions}

Respond with JSON only: {{"items": [{{"id": "<item id>", "terms": {{"<concept>": \
["...", "..."]}}}}]}}\
"""


def load_terms_cache(path: Path = TERMS_CACHE_PATH) -> dict[str, dict[str, list[str]]]:
    """question -> {concept: [survey terms]}."""
    if path.exists():
        return json.loads(path.read_text())
    return {}


def concepts_for(spec: dict, decompose_cache: dict[str, list[str]]) -> list[str]:
    text = spec["question"]
    decomposed = decompose_cache.get(text) if decompose.looks_compound(text) else None
    return retrieval.build_concepts(text, decomposed)


async def refresh_terms_batched(
    questions: list[dict], *, batch_size: int = 25, path: Path = TERMS_CACHE_PATH
) -> int:
    """Fill the survey-terms cache with one Groq request per `batch_size`
    questions, instead of one per question. Returns requests made.

    Not identical to production, which words each question in its own
    router or decompose call; close enough to measure whether searching
    survey wording helps, at 2 requests instead of about 50.
    """
    from services.api.llm.gateway import Message, build_gateway
    from services.api.rag import router

    gateway = build_gateway()
    decompose_cache = load_cache()
    cache = load_terms_cache(path)
    requests = 0
    for start in range(0, len(questions), batch_size):
        batch = questions[start : start + batch_size]
        items = [
            {"id": spec["id"], "question": spec["question"],
             "concepts": concepts_for(spec, decompose_cache)}
            for spec in batch
        ]
        response = await gateway.complete(
            system=_BATCH_PROMPT.format(instructions=router.SURVEY_TERMS_INSTRUCTIONS),
            messages=[Message(role="user", content=json.dumps(items, indent=1))],
            temperature=0.0,
            response_format="json",
            stage="eval-survey-terms",
        )
        requests += 1
        payload = json.loads(response.text[response.text.find("{"): response.text.rfind("}") + 1])
        by_id = {item["id"]: item for item in items}
        for row in payload.get("items", []):
            item = by_id.get(row.get("id"))
            if item is None or not isinstance(row.get("terms"), dict):
                continue
            cache[item["question"]] = {
                concept: list(router.parse_survey_terms(row["terms"].get(concept)))
                for concept in item["concepts"]
                if router.parse_survey_terms(row["terms"].get(concept))
            }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return requests


async def refresh_cache(questions: list[dict], path: Path = CACHE_PATH) -> int:
    """Decompose every compound question with the real gateway and cache it."""
    from services.api.llm.gateway import build_gateway

    gateway = build_gateway()
    cache = load_cache(path)
    calls = 0
    for spec in questions:
        text = spec["question"]
        if decompose.looks_compound(text):
            cache[text] = await decompose.decompose(text, gateway=gateway)
            calls += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return calls


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    return json.loads(path.read_text())["questions"]


async def run(
    questions: list[dict],
    conditions: dict[str, int | None],
    embedder,
    *,
    use_terms: bool = True,
) -> list[QuestionScore]:
    cache = load_cache()
    terms_cache = load_terms_cache() if use_terms else {}
    scores: list[QuestionScore] = []
    for condition, selected in conditions.items():
        for spec in questions:
            text = spec["question"]
            intent = spec["intent"]
            survey_year, _ = scope.resolve_year(text, selected, intent)
            decomposed = None
            cached = True
            if decompose.looks_compound(text):
                decomposed = cache.get(text)
                cached = decomposed is not None
            concepts = retrieval.build_concepts(text, decomposed)
            terms = {c: tuple(t) for c, t in terms_cache.get(text, {}).items()}
            result = await retrieval.retrieve(
                text,
                concepts,
                intent=intent,
                survey_year=survey_year,
                embedder=embedder,
                survey_terms=terms,
            )
            scores.append(
                score_question(spec, condition, result, decompose_cached=cached)
            )
    return scores


def _fmt_rank(rank: int | None) -> str:
    return "-" if rank is None else str(rank)


def print_report(scores: list[QuestionScore], summary: dict[str, Any]) -> None:
    conditions = list(summary)
    print(f"\n{'question':34}" + "".join(f"{c:>24}" for c in conditions))
    by_id: dict[str, dict[str, QuestionScore]] = {}
    for s in scores:
        by_id.setdefault(s.id, {})[s.condition] = s
    for qid, per_condition in by_id.items():
        cells = []
        for condition in conditions:
            s = per_condition[condition]
            if not s.scored:
                nice = ",".join(_fmt_rank(r) for r in s.nice_ranks.values())
                cells.append(f"(ABSENT{' nice ' + nice if nice else ''})")
            else:
                mark = "ok" if s.passed_at(5) else "MISS"
                cells.append(f"{mark} [{' '.join(_fmt_rank(r) for r in s.group_ranks)}]")
        flag = "" if all(s.decompose_cached for s in per_condition.values()) else " *"
        print(f"{qid[:32] + flag:34}" + "".join(f"{c:>24}" for c in cells))
    print("\nRanks are per expected concept; '-' means not retrieved at all.")
    print("* compound question searched as one concept (no cached decomposition).\n")
    for condition, row in summary.items():
        print(
            f"{condition:14} top1 {row['top1']}/{row['scored']}  "
            f"top5 {row['top5']}/{row['scored']} ({row['top5_rate'] * 100:.0f}%)  "
            f"top10 {row['top10']}/{row['scored']}  "
            f"not retrieved {row['not_found']}"
        )


def print_comparison(summary: dict[str, Any], baseline: dict[str, Any]) -> None:
    print("\nCompared with baseline:")
    for condition, row in summary.items():
        before = baseline.get("summary", {}).get(condition)
        if not before:
            continue
        deltas = "  ".join(
            f"top{k} {before[f'top{k}']}->{row[f'top{k}']}" for k in CUTOFFS
        )
        print(f"  {condition:14} {deltas}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--save", type=Path, help="write scores and summary as JSON")
    parser.add_argument("--compare", type=Path, help="print changes against a saved run")
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="re-run decomposition for compound questions (uses Groq) and exit",
    )
    parser.add_argument(
        "--refresh-terms",
        action="store_true",
        help="fill the survey-terms cache with batched Groq requests (about 2) and exit",
    )
    parser.add_argument(
        "--no-terms",
        action="store_true",
        help="search without survey terms, to measure what they add",
    )
    parser.add_argument(
        "--condition", choices=list(CONDITIONS), help="score one condition only"
    )
    args = parser.parse_args()

    questions = load_questions()

    if args.refresh_cache:
        calls = asyncio.run(refresh_cache(questions))
        print(f"Cached decompositions for {calls} compound questions in {CACHE_PATH}")
        return 0
    if args.refresh_terms:
        requests = asyncio.run(refresh_terms_batched(questions))
        print(f"Cached survey terms in {TERMS_CACHE_PATH} with {requests} requests")
        return 0

    from jobs.ingest.embedder import Embedder
    from services.api.store import db

    conditions = (
        {args.condition: CONDITIONS[args.condition]} if args.condition else CONDITIONS
    )
    db.open_pool()
    try:
        embedder = Embedder()
        scores = asyncio.run(
            run(questions, conditions, embedder, use_terms=not args.no_terms)
        )
    finally:
        db.close_pool()

    summary = summarize(scores)
    print_report(scores, summary)

    if args.compare:
        print_comparison(summary, json.loads(args.compare.read_text()))
    if args.save:
        args.save.write_text(
            json.dumps(
                {"summary": summary, "scores": [s.to_dict() for s in scores]},
                indent=2,
            )
            + "\n"
        )
        print(f"\nSaved to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
