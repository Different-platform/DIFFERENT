"""Eval harness — the measurement discipline the fixed pipeline exists for.

Design (design.md — Eval harness): a fixed set of researcher-style questions
with known expected verdicts, run against the **real** pipeline (the real
Groq-backed gateway, not the fake), scoring each question's verdict and — for
data questions — its `sql_verified` outcome against a recorded baseline. A run
fails if the pass rate regresses below the baseline.

Why this and not more property tests: property tests cover pure logic cheaply
on every commit. They cannot tell you whether the *judge* got the right answer
on a real question, because that is an LLM reasoning call with no deterministic
ground truth. The eval harness is the only thing that measures judgement
quality, and the fixed pipeline (Req 15) exists precisely so these numbers stay
comparable across runs.

Each run writes one `query_log` row per question via the orchestrator's normal
path, so a prompt change's effect shows up in the same table production traffic
uses. (Tagging those rows with `strategy` in `verification_notes` — so eval
traffic is distinguishable from production in the table — needs a small
orchestrator change to thread an eval marker through; tracked as a follow-up.
For now eval rows are identified by their questions and run timing.)

Usage, from the repo root:
    .venv/bin/python -m eval.harness run                 # run, score, print
    .venv/bin/python -m eval.harness run --save-baseline # record a new baseline
    .venv/bin/python -m eval.harness run --check         # fail (exit 1) on regression

    # The retrieval set (eval/retrieval_questions.json), strict RELATED/ABSENT:
    .venv/bin/python -m eval.harness run --retrieval-set --year 2023
    .venv/bin/python -m eval.harness run --retrieval-set --only a01-loneliness,a03-sleep-duration

By default conversations, messages and query_log rows are kept in memory
(`MemoryStore`), because the UI sidebar lists every stored conversation and an
eval run would otherwise show its test questions to researchers. Pass
`--log-to-db` to write them to the database as before.

A full run of the retrieval set costs roughly 250,000 Groq tokens, more than
the free tier's daily allowance. Run it in parts with `--only`, in the evening.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from services.api.domain import Citation
from services.api.llm.gateway import Message, build_gateway
from services.api.orchestrator import Orchestrator
from services.api.store import db, relational_store

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.json"
BASELINE_PATH = EVAL_DIR / "baseline.json"
RETRIEVAL_QUESTIONS_PATH = EVAL_DIR / "retrieval_questions.json"
RETRIEVAL_VERDICT_BASELINE_PATH = EVAL_DIR / "retrieval_verdict_baseline.json"

#: Recorded with each eval query_log row so a prompt/model change is traceable
#: in the same table production uses. Bump when the strategy meaningfully
#: changes (e.g. a new model or a reworked judge prompt).
STRATEGY = "eval-v1"

#: Seconds to wait between questions, to stay under the Groq free-tier
#: tokens-per-minute limit (8000 TPM on `openai/gpt-oss-120b`). Each question
#: spends ~1-3k tokens across its several calls; ~8s spacing keeps a full run
#: comfortably under the cap. Raise if the tier is lower, lower it (or remove
#: it) on a paid tier.
EVAL_REQUEST_SPACING_SECONDS = 8.0


class MemoryStore:
    """In-memory stand-in for the conversation and telemetry tables.

    The sidebar lists every row in `conversations`, so an eval run against the
    live database would put each test question in front of researchers.
    With this store, the run still reads the real codebook and survey tables
    and calls the real model; only conversations, messages and query_log
    rows stay in memory.
    """

    def __init__(self) -> None:
        self.conversations: dict[str, dict] = {}
        self.messages: list[dict] = []
        self.query_log: list[dict] = []

    def ensure_conversation(self, conversation_id, *, default_year=None, title=None):
        key = str(conversation_id) if conversation_id else str(uuid4())
        self.conversations.setdefault(key, {"title": title, "default_year": default_year})
        return UUID(key)

    def _of(self, conversation_id) -> list[dict]:
        key = str(conversation_id)
        return [m for m in self.messages if m["conversation_id"] == key]

    def load_history(self, conversation_id, *, limit: int = 12) -> list[Message]:
        turns = [m for m in self._of(conversation_id) if m["content"]]
        return [Message(role=m["role"], content=m["content"]) for m in turns[-limit:]]

    def insert_message(
        self,
        conversation_id,
        *,
        role,
        content,
        citations: list[Citation] | None = None,
        verdict=None,
        generated_sql=None,
        sql_verified=None,
    ) -> int:
        message_id = len(self.messages) + 1
        self.messages.append(
            {
                "id": message_id,
                "conversation_id": str(conversation_id),
                "role": role,
                "content": content,
                "citations": [c.to_dict() for c in citations] if citations else None,
                "verdict": verdict,
                "generated_sql": generated_sql,
                "sql_verified": sql_verified,
            }
        )
        return message_id

    def load_last_assistant(self, conversation_id) -> dict | None:
        turns = [m for m in self._of(conversation_id) if m["role"] == "assistant"]
        if not turns:
            return None
        last = turns[-1]
        keys = ("id", "content", "citations", "verdict", "generated_sql", "sql_verified")
        return {k: last[k] for k in keys}

    def update_message(self, message_id, *, content, citations=None, verdict=None) -> None:
        message = self.messages[message_id - 1]
        message["content"] = content
        if citations:
            message["citations"] = [c.to_dict() for c in citations]
        if verdict:
            message["verdict"] = verdict

    def write_query_log(self, **row) -> int:
        self.query_log.append(row)
        return len(self.query_log)

    def handlers(self) -> dict:
        """Map each relational_store function to its in-memory version."""
        return {
            relational_store.ensure_conversation: self.ensure_conversation,
            relational_store.load_history: self.load_history,
            relational_store.insert_message: self.insert_message,
            relational_store.load_last_assistant: self.load_last_assistant,
            relational_store.update_message: self.update_message,
            relational_store.write_query_log: self.write_query_log,
        }


@contextmanager
def isolated_writes(store: MemoryStore) -> Iterator[MemoryStore]:
    """Route conversation and telemetry calls to `store`; everything else
    (codebook search, survey queries) still goes to the database."""
    real_run_db = db.run_db
    handlers = store.handlers()

    async def run_db(operation, *args, **kwargs):
        handler = handlers.get(operation)
        if handler is not None:
            return handler(*args, **kwargs)
        return await real_run_db(operation, *args, **kwargs)

    db.run_db = run_db
    try:
        yield store
    finally:
        db.run_db = real_run_db


@dataclass
class QuestionResult:
    id: str
    question: str
    expect_verdict: str
    actual_verdict: str | None
    expect_variable: str | None
    citations: list[str]
    expect_verified: bool | None
    actual_verified: bool | None
    had_result: bool
    error: str | None
    passed: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "expect_verdict": self.expect_verdict,
            "actual_verdict": self.actual_verdict,
            "expect_verified": self.expect_verified,
            "actual_verified": self.actual_verified,
            "had_result": self.had_result,
            "passed": self.passed,
            "reasons": self.reasons,
        }


@dataclass
class QuestionSet:
    survey_year: int | None
    questions: list[dict]
    #: Score RELATED and ABSENT as different verdicts. The original set treats
    #: them as interchangeable; the retrieval set does not, because a false
    #: ABSENT is one of the two mistakes researchers care about most.
    strict_related_absent: bool = False


def load_questions(
    path: Path = QUESTIONS_PATH, only: set[str] | None = None
) -> QuestionSet:
    data = json.loads(path.read_text())
    questions = data["questions"]
    if only:
        questions = [q for q in questions if q["id"] in only]
    return QuestionSet(
        survey_year=data.get("survey_year"),
        questions=questions,
        strict_related_absent=bool(data.get("strict_related_absent", False)),
    )


async def _run_one(
    orchestrator: Orchestrator,
    spec: dict,
    survey_year: int | None,
    conversation_id: str | None = None,
    *,
    strict: bool = False,
) -> QuestionResult:
    """Drive the real pipeline for one question and collect its events."""
    verdict: str | None = None
    citations: list[str] = []
    candidates: list[str] = []
    verified: bool | None = None
    had_result = False
    error: str | None = None
    answer_parts: list[str] = []

    async for event in orchestrator.handle_question(
        spec["question"],
        conversation_id=conversation_id,
        survey_year=survey_year,
    ):
        kind = event.get("type")
        if kind == "verdict":
            verdict = event["verdict"]
        elif kind == "citations":
            citations = [c["variable_name"] for c in event["citations"]]
        elif kind == "candidates":
            candidates = [
                c["variable_name"] for g in event["groups"] for c in g["candidates"]
            ]
        elif kind == "sql":
            verified = event["sql"]["verified"]
        elif kind == "result":
            had_result = True
        elif kind == "token":
            answer_parts.append(event["text"])
        elif kind == "error":
            error = event["message"]

    return _score(
        spec,
        verdict,
        citations,
        verified,
        had_result,
        error,
        "".join(answer_parts),
        strict=strict,
        candidates=candidates,
    )


def _score(
    spec: dict,
    verdict: str | None,
    citations: list[str],
    verified: bool | None,
    had_result: bool,
    error: str | None,
    answer: str = "",
    *,
    strict: bool = False,
    candidates: list[str] | None = None,
) -> QuestionResult:
    """Decide pass/fail for one question and record why.

    Scoring rules, deliberately strict on the safety-critical axis and lenient
    where the design itself treats outcomes as judgement calls:

    - Verdict must match expectation, EXCEPT a RELATED expectation also accepts
      ABSENT (and vice versa): the MEASURED-vs-not boundary is what matters for
      safety; the RELATED/ABSENT distinction is a softer judgement the design
      does not treat as a hard failure.
    - For a data question, `expect_verified` must match `sql_verified`, and a
      verified question must actually have produced a result (a number).
    - `expect_variable`, when given, must appear among the citations for a
      MEASURED/RELATED question. Membership, not sole-answer.
    - `expect_groups` (retrieval set): for a MEASURED/RELATED question, a
      variable from the first group, the question's main concept, must be
      cited.
    - Any pipeline error is an automatic fail.

    With `strict`, RELATED and ABSENT are different verdicts.
    """
    reasons: list[str] = []
    expect_verdict = spec["expect_verdict"]

    if error is not None:
        return QuestionResult(
            id=spec["id"], question=spec["question"], expect_verdict=expect_verdict,
            actual_verdict=verdict, expect_variable=spec.get("expect_variable"),
            citations=citations, expect_verified=spec.get("expect_verified"),
            actual_verified=verified, had_result=had_result, error=error,
            passed=False, reasons=[f"pipeline error: {error}"],
        )

    # Verdict (with the RELATED<->ABSENT softness, unless strict).
    soft_pair = {"RELATED", "ABSENT"}
    verdict_ok = verdict == expect_verdict or (
        not strict and expect_verdict in soft_pair and verdict in soft_pair
    )
    if not verdict_ok:
        reasons.append(f"verdict {verdict!r} != expected {expect_verdict!r}")

    groups = spec.get("expect_groups") or []
    if groups and expect_verdict in ("MEASURED", "RELATED"):
        main_concept = groups[0]
        # For RELATED the researcher chooses from the shortlist, so the
        # right variable counts when it is offered there.
        offered = set(citations)
        if verdict == "RELATED":
            offered |= set(candidates or [])
        if not set(main_concept) & offered:
            reasons.append(
                f"none of {main_concept} in citations {citations}"
                + (f" or shortlist {candidates}" if verdict == "RELATED" else "")
            )

    # Expected variable(s) among citations (only meaningful when something is
    # cited). `expect_variable` requires that exact variable; `expect_variable_any`
    # accepts any one of a set, for concepts with several valid variables.
    if expect_verdict == "MEASURED" and spec.get("expect_intent") != "data":
        expect_any = spec.get("expect_variable_any")
        expect_one = spec.get("expect_variable")
        if expect_any is not None:
            if not (set(expect_any) & set(citations)):
                reasons.append(
                    f"none of {expect_any} in citations {citations}"
                )
        elif expect_one and expect_one not in citations:
            reasons.append(
                f"expected variable {expect_one!r} not in citations {citations}"
            )

    # Data-question verification outcome.
    expect_verified = spec.get("expect_verified")
    if expect_verified is not None:
        if verified != expect_verified:
            reasons.append(
                f"sql_verified {verified!r} != expected {expect_verified!r}"
            )
        # An "explain that" turn re-shows the verified SQL but produces no new
        # figure, so a spec can set expect_result=false.
        if expect_verified and spec.get("expect_result", True) and not had_result:
            reasons.append("expected a verified result but no number was produced")

    # A turn about the previous answer (explain, research guidance) must not
    # re-run the query: "how can I use this?" once repeated the same number.
    if spec.get("expect_result") is False and had_result:
        reasons.append("produced a new result but should only talk about the last one")

    # Wording checks, for behaviour a verdict cannot show: an explanation must
    # describe the calculation, and must not contradict the answer it explains.
    lowered = answer.lower()
    for needle in spec.get("expect_text", []):
        if needle.lower() not in lowered:
            reasons.append(f"answer does not mention {needle!r}")
    for needle in spec.get("reject_text", []):
        if needle.lower() in lowered:
            reasons.append(f"answer contains {needle!r}")

    return QuestionResult(
        id=spec["id"], question=spec["question"], expect_verdict=expect_verdict,
        actual_verdict=verdict,
        expect_variable=spec.get("expect_variable") or (
            "/".join(spec["expect_variable_any"])
            if spec.get("expect_variable_any") else None
        ),
        citations=citations, expect_verified=expect_verified,
        actual_verified=verified, had_result=had_result, error=None,
        passed=not reasons, reasons=reasons,
    )


async def run_eval(
    question_set: QuestionSet | None = None,
    *,
    survey_year: int | None | str = "file",
    orchestrator: Orchestrator | None = None,
    spacing_seconds: float = EVAL_REQUEST_SPACING_SECONDS,
) -> list[QuestionResult]:
    """Run every question against the real pipeline, sequentially.

    Sequential by design: the point is a stable, comparable measurement, and
    parallel LLM calls add nondeterministic ordering and rate-limit noise for
    no benefit on a question set this size.

    `survey_year` is the year-selector value sent with every question;
    "file" means the question file's own `survey_year`.
    """
    question_set = question_set or load_questions()
    if survey_year == "file":
        survey_year = question_set.survey_year
    questions = question_set.questions

    if orchestrator is None:
        from jobs.ingest.embedder import Embedder

        db.open_pool()
        embedder = Embedder()
        embedder.model  # materialize once up front
        orchestrator = Orchestrator(gateway=build_gateway(), embedder=embedder)

    results: list[QuestionResult] = []
    conversations: dict[str, str] = {}
    for index, spec in enumerate(questions):
        if index > 0:
            # Pace requests to stay under Groq's free-tier tokens-per-minute
            # cap. Each question makes several LLM calls; without a gap a
            # sequential run trips the 429 TPM limit and fails questions for a
            # reason that has nothing to do with pipeline quality. A retry on
            # 429 would be more elegant but belongs in the gateway, not here.
            await asyncio.sleep(spacing_seconds)
        # Questions sharing a "conversation" key are asked as one thread, so
        # follow-ups are scored on whether the pipeline remembers the earlier
        # turns. Standalone questions get no id and start fresh each time.
        group = spec.get("conversation")
        conversation_id = conversations.setdefault(group, str(uuid4())) if group else None
        results.append(
            await _run_one(
                orchestrator,
                spec,
                survey_year,
                conversation_id,
                strict=question_set.strict_related_absent,
            )
        )
    return results


def summarize(results: list[QuestionResult]) -> dict[str, Any]:
    passed = sum(1 for r in results if r.passed)
    return {
        "total": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "strategy": STRATEGY,
        "results": [r.to_dict() for r in results],
    }


def print_report(summary: dict[str, Any]) -> None:
    print(f"\nEval run — strategy {summary['strategy']}")
    print(f"  {summary['passed']}/{summary['total']} passed "
          f"({summary['pass_rate'] * 100:.0f}%)\n")
    for r in summary["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        line = f"  [{mark}] {r['id']:3} verdict={r['actual_verdict']}"
        if r["expect_verified"] is not None:
            line += f" verified={r['actual_verified']}"
        print(line)
        for reason in r["reasons"]:
            print(f"         - {reason}")


def _parse_year(value: str) -> int | None | str:
    if value == "file":
        return "file"
    if value.lower() in ("all", "none"):
        return None
    return int(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="run the eval set")
    run_p.add_argument("--save-baseline", action="store_true",
                       help="record this run's pass rate as the new baseline")
    run_p.add_argument("--check", action="store_true",
                       help="exit 1 if pass rate regresses below the baseline")
    run_p.add_argument("--retrieval-set", action="store_true",
                       help="use eval/retrieval_questions.json and its own baseline")
    run_p.add_argument("--only", default="",
                       help="comma-separated question ids to run")
    run_p.add_argument("--year", type=_parse_year, default="file",
                       help="year selector to send: a year, 'all', or 'file' (default)")
    run_p.add_argument("--log-to-db", action="store_true",
                       help="write conversations and query_log rows to the database "
                            "(they then appear in the live sidebar)")
    args = parser.parse_args()

    questions_path, baseline_path = (
        (RETRIEVAL_QUESTIONS_PATH, RETRIEVAL_VERDICT_BASELINE_PATH)
        if args.retrieval_set
        else (QUESTIONS_PATH, BASELINE_PATH)
    )
    only = {part.strip() for part in args.only.split(",") if part.strip()}
    question_set = load_questions(questions_path, only or None)

    async def _run() -> list[QuestionResult]:
        if args.log_to_db:
            return await run_eval(question_set, survey_year=args.year)
        with isolated_writes(MemoryStore()):
            return await run_eval(question_set, survey_year=args.year)

    try:
        results = asyncio.run(_run())
    finally:
        db.close_pool()

    summary = summarize(results)
    print_report(summary)

    if args.save_baseline:
        if only:
            print("\nNot saved: a baseline must cover the whole question set "
                  "(drop --only).", file=sys.stderr)
            return 1
        baseline_path.write_text(
            json.dumps(
                {"pass_rate": summary["pass_rate"], "strategy": STRATEGY,
                 "year_selector": args.year,
                 "per_question": {r["id"]: r["passed"] for r in summary["results"]}},
                indent=2,
            ) + "\n"
        )
        print(f"\nBaseline saved to {baseline_path.name}: pass_rate={summary['pass_rate']}")
        return 0

    if args.check:
        if not baseline_path.exists():
            print("\nNo baseline recorded; run with --save-baseline first.",
                  file=sys.stderr)
            return 1
        baseline = json.loads(baseline_path.read_text())
        if summary["pass_rate"] < baseline["pass_rate"]:
            print(f"\nREGRESSION: pass_rate {summary['pass_rate']} < "
                  f"baseline {baseline['pass_rate']}", file=sys.stderr)
            return 1
        print(f"\nOK: pass_rate {summary['pass_rate']} >= "
              f"baseline {baseline['pass_rate']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
