# DIFFER: Hybrid Retrieval Plan

**Deadline:** Friday, December 11, 2026
**Branch:** `feature/hybrid-retrieval` from GitHub `main`, in a separate git worktree
**Reviewer:** Prajwal, one pull request per phase

## Problem statement

Researchers ask NHIS questions in plain English, and the app often brings back the wrong
variables. In an audit of the live query log, 18 of 31 real "not measured" (ABSENT) answers
were wrong. The causes are in search, not in the language model:

1. The year selector narrows general questions to one year, which hides variables asked only
   in other years (`K6SPD_A` 2021, `SUPPORT_A` 2020–2021, `SLPHOURS_A` 2020 and 2022). This
   caused 10 of the 18 errors.
2. The embedding model (`all-mpnet-base-v2`) ranks badly for short searches. "Veteran status"
   ranks the right variable 225th.
3. The survey uses different words than researchers do. "Loneliness" never appears in the
   codebook; the closest variable asks about "social and emotional support".
4. An exact variable name (`K6SPD_A`) typed by a researcher still got ABSENT.
5. Two bugs: the RELATED answer text and its card can name different variables, and
   administrative flags (`LSROTATE_FLG`, `HHRESPSA_FLG`) are treated as survey questions.
6. Statistics questions spanning several years are answered year by year in prose, not as one
   table, and "over time" / "trend" are not recognised.

## Requirements

| Topic | Decision |
|---|---|
| Users | 7–8 health researchers, plain English, 15–20 questions a day |
| Worst mistakes | A false ABSENT and a confidently wrong variable are equally bad |
| When unsure | Show 3–5 candidate variables, each with question text and years asked |
| Shortlist on MEASURED | Yes, when more than one variable fits |
| ABSENT answers | Still cite no variables (Requirement 3.2) |
| AI budget | Groq free tier only (~200,000 tokens a day) |
| Speed | Up to 30–45 seconds per answer |
| Scope | Everything ships, including the reranker and multi-year statistics |
| Embedding switch | Second vector column, switched with `EMBEDDING_MODEL` on Railway; instant rollback |
| UI | `ui-template/` (the deployed Vercel app) |
| Safety | Ask before any change to the live Supabase database |

## Background

- **Stored vectors are intact.** Re-embedding stored `embed_text` reproduces the stored
  vectors exactly (cosine 1.0). The indexed text is rich: description, section, question,
  keywords, answer options.
- **Model comparison (8 known questions, right variable in top 8):** current mpnet 3/8,
  bge-small 5/8, bge-base 6/8, e5-base 7/8. All are 768-dimensional.
- **Database already has:** a full-text `tsv` column with a GIN index (description, question
  text, keywords; not the variable name) and a `variable_availability` table of years per variable.
- **GitHub `main` already has:** `decompose.py` (splits compound questions, strips "Does NHIS
  measure..."), `scope.infer_years` (ranges and lists of years), per-year search when a question
  names two or more years, and `_verified_statistics_per_year` (one verified query per year,
  answered in sequence).
- **Free-tier budget:** live use ≈ 15–20 × 6,500 tokens ≈ 130,000 tokens a day. A full
  pipeline test of ~45 questions ≈ 250,000 tokens, so it can only run occasionally.

## Proposed solution

```mermaid
flowchart TD
    Q[Question] --> D[Decompose + survey phrasings<br/>1 Groq call]
    D --> N[Exact name match]
    D --> V[Vector search<br/>embedding_v2]
    D --> K[Keyword search<br/>tsv]
    N --> F[RRF merge]
    V --> F
    K --> F
    F --> R[Reranker top 30<br/>optional]
    R --> J[Judge]
    J -->|ABSENT| A1[Not measured, no variables]
    J -->|RELATED / MEASURED| S[Shortlist card 3-5 variables]
    S -->|codebook| A2[Answer from the same variables]
    S -->|data| Y[Per-year SQL: generate, verify, run read-only]
    Y --> T[Stacked table with year column]
```

Years: every year for general questions; the listed years for "2019 to 2023" or "over time".

## Phases and tasks

Each task is test-first, ends in something you can see working, and is wired into the
pipeline before the next task starts.

---

### Phase 1: Measure first — PR 1

**Task 1: Branch and baseline**
- Objective: a clean working copy of GitHub `main` with known test results.
- Guidance: `git worktree add ../DIFFERENT-hybrid -b feature/hybrid-retrieval origin/main`;
  reuse the existing `.venv`; copy `.env` (not committed). Run the test suite and record the
  pass count. Read `main`'s per-year statistics code to size Phase 8.
- Tests: the existing suite passes on `main`.
- Demo: the test suite runs from the worktree.

**Task 2: Retrieval test set and search-only scorer**
- Objective: a repeatable number for "does search find the right variable", with no Groq cost.
- Guidance: `eval/retrieval_questions.json` with ~45 entries: the 31 audited real questions
  plus ~15 weak-spot topics. Each entry has `acceptable_variables` and `expected_verdict`.
  `eval/retrieval_scorer.py` runs the search path only and reports top-1, top-5 and top-10 hit rates.
- Tests: scorer unit tests (a known hit is counted; a miss is reported).
- Demo: `python -m eval.retrieval_scorer` prints today's baseline. Prajwal reviews the expected answers.

**Task 3: Full-pipeline verdict scorer**
- Objective: measure the final verdict, not just search.
- Guidance: a verdict scorer that runs the real pipeline on the new question file, paced under
  free-tier limits, at most once a day in the evening.
- Tests: unit test with `FakeLLMGateway`.
- Demo: the baseline verdict accuracy on `main` is recorded.

---

### Phase 2: Correctness fixes — PR 2

**Task 4: RELATED text uses the judge's variable.** Compose from `closest`, not `hits[:1]`.
Test: top hit differs from the judge's choice; the answer names only the judge's choice.

**Task 5: Exclude administrative flags.** Exclude any variable ending in `_FLG` from search.
Test: `vector_store` exclusion test. Demo: `LSROTATE_FLG` gone from "loneliness" results.

**Task 6: Search every year for general questions.** `scope.resolve_year` ignores the selector
for `codebook` intent unless the question names a year. Citations carry the years a variable
was asked. Demo: with the selector on 2023, "Does NHIS ask about sleep duration?" finds
`SLPHOURS_A` (2020, 2022).

---

### Phase 3: Hybrid search — PR 3

**Task 7: Exact variable-name match.** Detect NHIS-style names (`K6SPD_A`), look them up
across years, rank them first.

**Task 8: Keyword search.** `websearch_to_tsquery` on `tsv`, ranked by `ts_rank_cd`, same year
filter and exclusions as vector search. No migration.

**Task 9: RRF merge.** `rag/fusion.py`; score = Σ 1/(60 + rank); property tests.

**Task 10: Wire hybrid search into the pipeline.** `retrieval.hybrid_search(concepts, years)`
replaces direct `search_variables` calls. Demo: scorer top-5 rate versus Phase 2.

---

### Phase 4: Better embedding model — PR 4

**Task 11: Model prefixes and offline comparison.** Query/passage prefixes per model; scorer
runs against an in-memory index with any model; pick e5-base-v2 or bge-base-en-v1.5.

**Task 12: Second vector column and backfill.** `004_embedding_v2.sql` adds `embedding_v2
vector(768)` and HNSW indexes; backfill script fills only the new column. Local first;
**ask before running on live Supabase.**

**Task 13: Switch columns by setting.** `EMBEDDING_MODEL` decides the column; startup refuses
to run if the active column is incomplete; `Dockerfile` bakes in both models.

---

### Phase 5: Translate into survey words — PR 5

**Task 14: Survey phrasings in the decompose step.** One Groq call returns 2–3 survey-style
phrasings per concept; used only for search, never shown; cached for test runs.

**Task 15: Search with the phrasings.** Each phrasing feeds hybrid search. Demo: "Does NHIS
measure loneliness?" returns RELATED with `SUPPORT_A` (2020, 2021).

---

### Phase 6: Shortlist of candidates — PR 6

**Task 16: `candidates` event in the API.** 3–5 candidates with question text, section, page,
years and rank. RELATED always; MEASURED when more than one variable fits; never ABSENT. The
answer is composed from the same list.

**Task 17: Shortlist card in `ui-template/`.** `CandidateList` component, stream handling,
mock data. `npm run build` and `npm run lint` pass.

---

### Phase 7: Reranker — PR 7

**Task 18: Optional cross-encoder reranker.** `RERANKER_MODEL` setting (empty = off); try
`cross-encoder/ms-marco-MiniLM-L-6-v2`, then `BAAI/bge-reranker-base`; check memory against
Railway's 2 GB. Kept on only if top-5 improves.

---

### Phase 8: Multi-year statistics — PR 8

`main` already runs one verified query per year. Remaining:

**Task 19: Trend words and selector override.** "over time", "trend", "each year", "since 2019"
become a list of loaded years; years in the question beat the selector; unloaded years are reported.

**Task 20: Verifier checks the table year.** A query may only read the table for the year it
was checked against, and may only use columns that exist in that year's codebook. Also stop
falling back to other years' hits when a year has none. When a named variable exists only in
other years, run it against a year it exists in, or say which years it covers.

**Task 21: Stacked table.** Combine the per-year results into one table with a year column;
code writes the summary; years where the variable was not asked are named.

---

### Phase 9: Release — PR 9

**Task 22: Final measurement and docs.** Full test set and existing eval baseline; update
`DEPLOY.md`, the README and `.env.example`.

**Task 23: Live rollout and rollback drill.** With your go-ahead at each live step: migration
→ backfill → deploy → set `EMBEDDING_MODEL` → re-ask the 31 audited questions on Vercel →
flip back once → flip forward.

## Success criteria

| Check | Target |
|---|---|
| Right variable in top 5 | ≥ 90% of the test set |
| 18 wrongly-ABSENT audited questions | none ABSENT |
| Firearm ownership, video games | still ABSENT |
| Existing eval baseline | no regressions |
| Unit and property tests | all pass |
| Answer time | under 45 seconds |

## Risks

| Risk | Mitigation |
|---|---|
| Six days for everything | Phases 7–8 last; each phase is its own PR |
| Test runs using the researchers' quota | Search-only scorer for daily work; full runs in the evening |
| Larger reranker too big for Railway | Small model first |
| 45 questions is a small test set | Prajwal reviews it; new real failures are added |
| Live database changes | Only additive columns; ask before each live step; rollback by setting |

## Progress

| Phase | Status | Notes |
|---|---|---|

o| 1. Measure first | Done | Baselines below |
| 2. Correctness fixes | Done | Results below |
| 3. Hybrid search | Done | Results below |
| 4. Better embedding model | Code done and verified locally; live steps wait for approval | Results below |
| 5. Survey wording | Built, off by default (`SURVEY_TERMS_ENABLED`) | Top 5 with e5: 36 without, 33 with; the model mostly repeated the researcher's words |
| 6. Shortlist of candidates | Done | Results below |
| 7. Reranker | Built, off by default (`RERANKER_MODEL` empty) | Every variant lowered the score; results below |
| 8. Multi-year statistics | Done | Results below |
| 9. Release | Local steps done; live steps wait for access and approval | Results below |

### Phase 9 results (local part)

**Final search-only score** (release configuration: e5, hybrid search, no survey
wording, no reranker; `eval/retrieval_final.json`):

| | `main` | Release | |
|---|---|---|---|
| Right variables in the top 5 | 28 / 45 (62%) | **38 / 45 (84%)** | target was 90% |
| Right variable first | 22 | 23 | |
| A needed concept never found | 15 | 6 | |

Phase 8 added two to the Phase 7 figure: "distress over time" and "past 5
years" now search every year and find `K6SPD_A` (ranks 2 and 1).

Still below the top 5: alcohol and opioids (not found), weighted mean BMI's height
variable (rank 11; the BMI answer is unaffected because height and weight are added
by the derivation rule), "hearing among older adults" (age not found), and three
multi-part questions missing one part each.

**Docker image** (`differ-api:hybrid`, 5.1 GB): builds; starts offline with either
model against the scratch database; health shows the right column for each.
Memory at rest: 738 MB with e5, 601 MB with mpnet (Railway: 2 GB).

**Docs:** README (pipeline, testing), `.env.example` (`SURVEY_TERMS_ENABLED`,
`RERANKER_MODEL`), `DEPLOY.md` section 6 (migration, backfill, switch, verify,
rollback, the IPv6 / session-pooler note).

**Not run:** the full-pipeline eval (`eval.harness run --check` and the 50-question
retrieval set) needs roughly 300 Groq requests; the free tier allows 100 a day,
shared with researchers.

**Waiting:** Supabase connection and approval (steps 1–2), git email and push,
Railway and Vercel deploys (steps 3–6).

### Fixes from local testing ("Tell me the stress level over the years?")

| Problem seen | Cause | Fix |
|---|---|---|
| "Code 18 is not a defined value for AGEP_A" blocked every year | The verifier treated a measured value's top code and missing-data codes (85, 97–99) as its only allowed values, so `AGEP_A >= 18` failed. Phase 8 made it visible by loading each year's edition of every variable used | Candidates carry `is_continuous` (from the indexed text); measured values are not code-checked, but their missing-data codes must still be excluded. The SQL prompt now says every row is an adult |
| The rejected query was `SUM(K6SPD_A * WTFA_A) / SUM(WTFA_A)` | Average of 1 = distress / 2 = none, about 1.96; it would have passed once the age problem was fixed | New check `mean_of_codes` rejects averages of answer-code columns |
| `AGEP_A` cited for "years"; "age 18 years and older" and "survey year" searched as concepts | Decomposition returns population and time phrases as concepts | `scope.is_scope_only` drops them before search |
| "No exact match" heading under a MEASURED badge | One part's verdict shown without saying which part | The heading names the part whenever its verdict differs from the answer's |
| "The language model did not respond" | A five-year search gave the judge every variable once per year: an 8,674-token prompt, over the free tier's 8,000 tokens a minute | The judge reads each variable once (`retrieval.for_judge`, at most 10) |
| Cards cited ANXFREQ_A, GAD71_A, K6SPD_A; the figure used PHQ43_A (2023 only) | The SQL generator chose its own variable | The judge's chosen variables are named in the SQL prompt (not for derived measures such as BMI) |

Result after the fixes: one SQL generation, five verified queries, one table of
`ANXFREQ_A` ("how often feel worried, nervous, or anxious") for 2019–2023, three
Groq requests. Tests: 551 pass. Search scores unchanged (38/45 in the top 5).

Open question: NHIS has no "stress" item. The judge chose MEASURED with the
worry/anxiety frequency item; RELATED, with the shortlist, may be the more honest
verdict for "stress".

### Phase 8 results

**Tests:** 522 pass (29 new). UI builds and lints clean.

**Which years** (`scope.requested_years`): named years and ranges as before, plus
"over time", "trend", "each/every/by year", "across years", "annually" (all loaded
years), "since 2021" (2021 to the latest), and "past/last 3 years" (the 3 latest).
Unloaded years are still named in the answer.

**How a multi-year answer runs**
1. SQL is generated once, for the latest requested year in which the judge's
   variable was asked, then run unchanged against each other year's table. One
   generation for five years, and every year uses identical logic.
2. Each year's query is verified against that year's codebook, including that
   year's edition of every variable it uses. A year whose codes differ gets one
   query of its own. A year where the variable was not asked gets no query and is
   named ("No figure for 2019, 2020, 2022, 2023: not asked that year. K6SPD_A was
   asked only in 2021.").
3. One stacked result table with a "Survey year" column; one SQL card per year in
   the UI (collapsed); one sentence per year, written by code.

**New verifier checks** (all queries, single-year too):

| Check | Catches |
|---|---|
| `no_survey_table` | A query that reads no survey table. `SELECT 28.03 AS weighted_mean` used to pass verification and would have been shown as a verified figure |
| `wrong_table` | Another year's table, or any other table. The read-only role can SELECT every table, including `conversations`, `messages` and `query_log`, so a generated query could have read other researchers' questions |
| `column_not_in_year` | A variable used in a year it was not asked (`K6SPD_A` against `survey_2023`). Not repaired, because swapping in another variable would change what is measured |
| `constant_column` | A typed-in number as a result column. The model wrote `SELECT 2023 AS year ... FROM survey_2020`, which labelled 2020's figure as 2023 |

**Live checks** (scratch database with the real 2019–2023 microdata, e5, Groq):

| Question | Result |
|---|---|
| Average BMI of adults from 2019 to 2023 | 5 verified queries from 1 generation: 27.82, 27.96, 27.90, 27.96, 28.03 (2022 and 2023 match the figures in the README) |
| Serious psychological distress over time | 2021: 3.7%. 2019, 2020, 2022, 2023 named as not asked. Before this phase: ABSENT |
| No health insurance, 2020 vs 2023 | First query had `SELECT 2023 AS year`; rejected, repaired; 4.1% and 4.0% |

**Remaining gaps:**
- Only the generated query is stored with the message, so a reloaded multi-year
  answer shows one SQL card, and "explain that" explains that one query.
- The insurance answer used `HINOTYR_A` (no coverage at some point in the past
  12 months, asked only of people insured at interview), not `NOTCOV_A`
  (uninsured now). The answer states who was asked, but a researcher wanting the
  uninsured rate needs `NOTCOV_A`. This is variable choice, not multi-year logic.

### Phase 7 results

**Tests:** 493 pass (4 new).

A cross-encoder rereads each concept's top 30 fused candidates (`rag/rerank.py`,
`RERANKER_MODEL`). Named variables stay first. Scored with e5, selector 2023, 45
questions, no survey wording:

| | Top 1 | Top 5 | Top 10 | Not found | Time per question |
|---|---|---|---|---|---|
| **No reranker** | **22** | **36** | **36** | **8** | 0.04 s |
| ms-marco-MiniLM-L-6-v2 | 18 | 30 | 32 | 12 | 0.17 s |
| bge-reranker-base | 17 | 28 | 35 | 10 | 0.73 s |
| MiniLM, blended with fused order by RRF | 21 | 34 | 36 | 8 | — |
| bge, blended | 19 | 33 | 36 | 9 | — |

Both rerankers are general web-search models. They pushed the support variables
out of the loneliness questions (rank 4 and 1 → not found) and moved generic
matches up; for example, disability fell from 1 to 6 with bge. Some
questions improved (skipped care for cost 4 → 1, chronic pain 3 → 1 with
MiniLM), but not enough to outweigh the losses. Following the plan ("kept on only if
top-5 improves"), the reranker stays off. Because it is off, it is not baked into
the Docker image and adds no memory on Railway.

### Phase 6 results

**Tests:** 489 pass (10 new). UI builds and lints clean.

**API:** a `candidates` event after `citations`, one group per concept:
`{concept, verdict, candidates: [{variable_name, description, question_text, section,
page, survey_year, years, chosen}]}`.

| Verdict | Shortlist |
|---|---|
| RELATED | Always, 2–5 variables: the judge's pick first (`chosen`), then the others it was shown |
| MEASURED | Only when the judge picked more than one variable; all picks marked |
| ABSENT | Never (Requirement 3.2) |

Only variables the judge was shown appear, never an extra search; flags and
design variables are dropped. A decomposed question gets one group per part
that qualifies. The citation itself is unchanged (RELATED still cites exactly
one variable, Requirement 3.3). The eval harness counts a RELATED answer as
right when the expected variable is in the shortlist.

**UI:** `CandidateList` under the citation card: variable, section, page, years
asked, description and question text, with the judge's pick labelled. Demo
thread "Loneliness measures" shows it in mock mode.

**Live check (e5, scratch database):** "Does NHIS measure loneliness?" → RELATED,
card `CMPSUPPORT_A` (2020–2021), shortlist `CMPSUPPORT_A`, `SOCERRNDS_A`, `SAD_A`,
`WORTHLESS_A`, `PHQ81_A`. "Does NHIS measure gambling?" → ABSENT, no shortlist.

**Gaps found:**
- The shortlist is not stored, so it disappears when a conversation is reloaded
  from the sidebar (citations, verdict and SQL do reload). Storing it needs a
  `messages` column.
- "Which recode, FDSCAT4_A or FDSCAT3_A, do researchers use most?" came back
  ABSENT although both named variables were retrieved: the judge read "what
  researchers use" as the concept. A variable the researcher names that exists
  should never produce ABSENT; proposed as a small rule, not yet made.

### Phase 4 results

**Model choice: `intfloat/e5-base-v2`.** All three models scored with the full
hybrid pipeline (search-only scorer, selector 2023, 45 questions), each on a
scratch copy of the codebook tables:

| | all-mpnet-base-v2 (today) | bge-base-en-v1.5 | **e5-base-v2** |
|---|---|---|---|
| Top 1 | **25** | 19 | 22 |
| Top 5 | 31 | 33 | **36** |
| Top 10 | 33 | 35 | **36** |
| A concept not retrieved | 12 | 10 | **8** |

e5 finds more and ranks the right variable lower on average. Gains: loneliness
(not found → 4: `SUPPORT_A`), loneliness or isolation (→ 1), veteran status
(not found → 3: `AFVET_A`), "obesity... smoking by education and sex" (8 → 3),
uninsured by Hispanic origin and age (not found → 5), food insecurity among
veterans (veteran part not found → 3). Losses: top-1 drops for several single-topic
questions (flu shot, COVID-19 vaccine, chronic pain, memory: 1 → 3 or 4), and
weighted mean BMI's height variable falls from 6 to 11. A shortlist of 3–5
candidates (Phase 6) and the judge choosing among them make top 5 the measure
that matters most; the top-1 losses are what the reranker (Phase 7) targets.

**How switching works**

| Piece | What it does |
|---|---|
| `EMBEDDING_COLUMNS` (config) | `embedding` = all-mpnet-base-v2, `embedding_v2` = e5-base-v2. `EMBEDDING_MODEL` alone picks the column |
| `db/migrations/004_embedding_v2.sql` | Adds `embedding_v2` (nullable) and HNSW indexes to `codebook_variables` and `sections`, and an `embedding_columns` table recording which model filled each column. Additive only |
| `jobs/ingest/backfill_embeddings.py` | Re-embeds the stored text into one column in one transaction; refuses the column the API is using |
| Startup check | The API refuses to start if the active column is missing, has empty rows, or was filled by another model. An unreachable database still starts in degraded mode, as before |
| Query/passage prefixes | e5 needs "query: " and "passage: "; added in `Embedder` |
| Ingestion | Fills every vector column, each with its own model, and refuses to add one model's vectors to another's column |
| `Dockerfile` | Bakes in both models, so switching back needs a restart, not a rebuild |
| `/api/health` | Reports `embedding_column` |

**Verified on the scratch database** (`pgvector/pgvector:pg16` on port 5433, a copy of
the codebook tables):
- Migration 004 applies, and re-running it is a no-op.
- Backfill: 3,057 variables and 328 sections in 155 s.
- Re-ingesting 2023 from the PDF fills both columns; every vector matches the
  existing ones exactly (cosine 1.0, 647 of 647).
- The API starts with e5 on the scratch database and reports `embedding_v2`. Against
  Supabase, which has no `embedding_v2` yet, it refuses to start with a clear message.
- Tests: 468 pass against Supabase (mpnet) and against the scratch database (e5).

**Not done yet (needs approval):** migration 004 and the backfill on live Supabase.
Neither changes what the live site searches; the switch itself is Phase 9.

**Found:** re-ingesting 2021 on `main` parses 0 variables (the abort guard stopped it,
nothing was written). The fix is on the unmerged branch `fix/ingest-parser-2019-2023`.
Re-ingesting 2019–2022 from `main` is not possible until that branch is merged.

**Groq limit:** the free tier for `openai/gpt-oss-120b` also caps **requests at 100 a
day**, not only tokens. One question makes about 4–6 calls, so the real ceiling is
about 16–25 questions a day for everyone combined, and test runs share it.

### Phase 3 results

**Tests:** 455 pass (29 new, including property tests for RRF).

**How a concept is searched now** (`retrieval.search_concept`):
1. Variable names typed in the text (`K6SPD_A`, `k6spd_a`, `REGION`) are looked up
   directly, in whatever year they exist, and ranked first. A name that
   decomposition dropped goes to the concept it is most similar to.
2. Vector search and keyword search each return 20 candidates; reciprocal rank
   fusion (k = 60) merges them.
3. The lists of all concepts (and years) are merged with RRF too, so each concept
   keeps a fair share of the slots.

**Keyword search weighting.** Postgres's `ts_rank` has no inverse-document-frequency
weighting, so plain full-text matching let "health" (in 935 of 3,057 rows) count as
much as "rural" (5 rows). Keyword search now weights each word by IDF and skips
words in more than 3% of rows, leaving them to vector search. Cutoff chosen on the
test set:

| Cutoff | Top 1 | Top 5 | Top 10 |
|---|---|---|---|
| 15% | 24 | 30 | 31 |
| 8% | 24 | 30 | 31 |
| 5% | 25 | 31 | 32 |
| **3% (chosen)** | **25** | **31** | **33** |

**Search-only scorer, selector 2023** (top k of 45):

| | `main` | Phase 2 | Phase 3 |
|---|---|---|---|
| Top 1 | 22 | 24 | 25 |
| Top 5 | 28 | 29 | 31 |
| Top 10 | 30 | 31 | 33 |
| A concept not retrieved | 15 | 14 | 12 |

Gains: `K6SPD_A` typed by name (not found → 1), sleep duration (→ 1), Hispanic
origin, usual place of care, smoking (6 → 4), and the education and sex parts of
"smoking by education and sex" (not found → 1 and 2). Small losses: skipped care
for cost (1 → 4), uninsured stays 2.

**Full pipeline:** `K6SPD_A` by name went from ABSENT to MEASURED.

**Still missing, for later phases:** loneliness, veteran status (the codebook says
"active duty military", never "veteran"), alcohol, opioids, distress over time.
These are vocabulary gaps for Phase 4 (better embedding model) and Phase 5
(survey wording).

**Latency:** retrieval median 1.4 s, worst 8 s (long decomposed questions; the first
question after startup also loads word statistics, about 1 s).

**Found for Phase 8:** a named variable from another year (`K6SPD_A`, 2021 only,
asked with the selector on 2023) produces SQL against `survey_2023`, where the
column does not exist. The verifier passes it and execution fails, so no number is
shown. Task 20 must reject a column that is not in the year being queried.

### Phase 2 results

**Tests:** 426 pass (11 new).

| Change | Before | After (live data) |
|---|---|---|
| RELATED text written from the judge's variable | Card `SOCSCLPAR_A`, text about `LSROTATE_FLG` | Card and text both `SOCSCLPAR_A` |
| `*_FLG` administrative flags excluded | `LSROTATE_FLG` ranked 1st for "loneliness"; `HHRESPSA_FLG` 2nd for pets, gambling, firearms | Never returned. `*FLG_A` data-processing flags (income top-code, insurance reassignment) stay searchable |
| General questions ignore the year selector | "Does NHIS ask about sleep duration?" with selector 2023: ABSENT | MEASURED, `SLPHOURS_A`, card shows "asked 2020, 2022" |
| Citations carry years asked | Single year only | `years` on every citation; judge and answer prompts see "Asked in survey years: ..."; card shows "asked 2019–2023" |
| All-years search returns distinct variables | 8 slots could be 2 variables × 5 years | Fetches 5× and keeps the best row per variable |

**Search-only scorer** (top 5 / 45): selector 2023 **28 → 29**, all years 29 → 29.
Top 1: 22 → 24 with selector 2023. Gains: sleep duration (not found → rank 1) and
Hispanic origin (rank 2 → 1).

The remaining misses (loneliness, distress, `K6SPD_A` by name, veteran status,
alcohol, opioids, second and third concepts) are search-quality problems for
Phases 3–5. Distress over time and `K6SPD_A` are statistics questions, so the
selector-free rule does not apply to them; exact-name match (Task 7) and
better search address them.

### Phase 1 baselines (GitHub `main` at `1532cd1`, December 5, 2026)

**Unit and property tests:** 396 pass on `main`; 415 after Phase 1 (19 new).

**Search-only scorer** (`python -m eval.retrieval_scorer`, saved in
`eval/retrieval_baseline.json`). 45 questions have something to find; a question
passes when every concept it needs is in the top k.

| Year selector | Top 1 | Top 5 | Top 10 | A concept not retrieved at all |
|---|---|---|---|---|
| 2023 (UI default) | 22 | 28 (62%) | 30 | 15 |
| All years | 24 | 29 (64%) | 31 | 14 |

Misses: loneliness (×2), serious psychological distress (×3), `K6SPD_A` typed by
name, veteran status, alcohol, opioids, BMI height (rank 6), smoking (rank 6), and
the second or third concept of most multi-part questions (education, sex, region,
age, poverty, veteran status). Sleep duration is found only with "All years".

**Full pipeline, audited questions** (`python -m eval.harness run --retrieval-set
--year 2023 --only <a01..a16>`): **8 of 16 pass.**

| Result | Questions |
|---|---|
| Wrong ABSENT | sleep duration, distress over time (×2), `K6SPD_A` by name |
| Right verdict, wrong variable | loneliness (×2) cite `SOCSCLPAR_A`; the long distress question cites race and `PHQ2SCREEN_A` but not `K6SPD_A` |
| Needs a decision | telehealth and race returns MEASURED; the test expects RELATED |
| Pass | insurance and poverty, BMI (×2), food insecurity (×2), firearm (×2), video games |

Decomposition finding: for the long distress question, `decompose` dropped
"marital rates", so that concept is never searched.

The other 34 questions run through the full pipeline in evening batches to stay
within the free tier.
