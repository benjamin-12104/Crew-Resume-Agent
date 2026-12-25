# Crew Resume Agent — Evaluation Guide

This guide explains the evaluation system added to the Crew Resume Agent. The
evaluation runner is **separate from the Streamlit workflow**: the agents,
tasks, tools, and prompts are unchanged. The app's **Evaluation** tab is a
read-only dashboard over saved evaluation reports and never runs the workflow
or calls an API.

- **No paid evaluation API / LLM-as-a-judge is used.** All scoring is
  deterministic Python (keyword groups, format heuristics, tool checks).
- **Dry-run is the default.** No Groq/Serper calls happen until you pass
  `--live`.
- **Invalid and empty inputs are rejected before any API call**, matching the
  app's required fields.
- **Each selected case runs at most once per evaluation run.** Duplicate case
  IDs/selections are de-duplicated, and results are cached in memory.
- **Metrics are only claimed for cases actually executed.** Dry-run and
  rejected cases are reported separately, and unexecuted metrics show `N/A`.

---

## 1. Quick start

Install dependencies (also installs the dev `pytest` group):

```bash
uv sync
```

Run the automated tests (no API calls, about 4 seconds):

```bash
uv run pytest -q
```

Run a safe dry run of the full 24-case dataset (no API calls):

```bash
uv run python -m evaluation.evaluator --output-dir evaluation/reports/dry_run
```

List the dataset:

```bash
uv run python -m evaluation.evaluator --list-cases
```

Run **one real case** (calls Groq, may call Serper; uses the key from `.env`):

```bash
uv run python -m evaluation.evaluator --live --case-id N01 \
    --output-dir evaluation/reports/smoke_live
```

Run a small live batch (mind the Groq free-tier limits):

```bash
uv run python -m evaluation.evaluator --live --category normal --limit 2
```

> **Groq free-tier limits:** about 10 requests/minute, 100 requests/day,
> 8K tokens/minute, and 200K tokens/day. One live case runs 4 agent tasks plus a
> clarifier call, and agents may call tools and iterate. Start with `--limit 1`
> or `--case-id N01`. `max_rpm=2` in `config.py` intentionally paces the crews,
> so a live case can take several minutes.

> **What actually ran:** `evaluation/reports/dry_run/` is the safe 24-case dry
> run (no API calls). `evaluation/reports/live_full_attempt/` is a real Groq
> live run that attempted all 15 valid cases once plus 9 invalid/empty preflight
> rejections; Groq's daily 100-request limit stopped 6 of the 15 cases (429).
> See [section 7](#7-example-report) for its actual summary. After fixing the
> CLI selection and provider-level LLM tracing, `--case-id` truly runs only
> that case; `smoke_live/` is the single-case smoke report (it hit the same 429
> limit, but the fixed tracer still captured real LLM calls and tokens).

### View the metrics in the app

Every report written under `evaluation/reports/` can be viewed in the app:

```bash
uv run streamlit run src/crew_resume_agent/app.py
```

Open the **Evaluation** tab (next to **Resume Tailor**). Use the **Evaluation
report** dropdown to switch between saved reports and **Refresh reports** to
reload the folder after running the CLI. The tab displays all metrics from the
selected report, including scope and execution counts, headline metrics,
output quality, task counts, per-agent metrics, execution/timing/LLM/token
performance, tool usage details, failed cases, recommendations, an all-case
table, and JSON/CSV/Markdown download buttons. It only reads report files; it
does not run the evaluator, workflow, or any API. Set
`EVALUATION_REPORTS_DIR` to point the tab at a different reports folder.

Live evaluation needs the existing keys in `.env` (or the environment):

```env
GROQ_API_KEY=...
SERPER_API_KEY=...
```

The evaluator only requires `SERPER_API_KEY` to be present for the app's
normal tool setup; the local fixture cases steer agents to `localhost` pages.

---

## 2. New files explained

| File | Purpose |
|---|---|
| `evaluation/__init__.py` | Marks `evaluation/` as a package so `python -m evaluation.evaluator` works. |
| `evaluation/test_dataset.json` | 24 evaluation cases covering normal, complex, invalid, empty, edge, and insufficient-information scenarios. |
| `evaluation/fixtures.py` | Deterministic local fixtures: synthetic resume texts rendered to real PDF bytes, HTML job postings/GitHub pages, and a temporary `localhost` HTTP server. |
| `evaluation/tracer.py` | Temporary tracing while one workflow runs: wraps concrete provider `call` methods (e.g. `OpenAICompletion.call`, which `LLM(...)` actually returns for Groq) to count calls and token deltas, and listens to CrewAI task/tool events for timings and tool calls. Removes all hooks on exit. |
| `evaluation/metrics.py` | Pure deterministic scoring helpers: keyword-group matching with word boundaries, unsupported-claim detection that understands simple negation, relevance/completeness/correctness/clarity quality heuristics, and LLM/token/task-time aggregation. |
| `evaluation/tool_evaluator.py` | Deterministic tool-usage evaluation: canonical tool names, allowed tools per agent, missing expected tools, failed calls, duplicate/redundant calls, disallowed calls, and a tool-output-utilization heuristic. |
| `evaluation/agent_evaluator.py` | Scores each of the four existing agents (completion, accuracy, quality, hallucination checks, tool usage) and aggregates per-agent performance across cases; also evaluates the follow-up-question (clarifier) step. |
| `evaluation/report_generator.py` | Builds the aggregate summary and writes `evaluation_report.json`, `evaluation_report.csv`, and `evaluation_report.md`, including recommendations. |
| `evaluation/evaluator.py` | Dataset loader/validator, CLI, case selection, preflight validation, one-run-per-case execution, tracing integration, deterministic checks, report writing. |
| `tests/conftest.py` | Adds the project root to `sys.path` so tests can import the local `evaluation` package. |
| `tests/test_crew.py` | Tests dataset integrity, CLI selection (including `--limit` and `--case-id` scoping), preflight rejection, dry-run safety, one-execution-per-case, fake live runs, reports, missing keys, and workflow failures. |
| `tests/test_agents.py` | Tests keyword matching, negation-aware unsupported-claim checks, output-quality heuristics, per-agent evaluation/aggregation, and clarifier scoring. |
| `tests/test_tools.py` | Tests the real PDF reader, local fixture server, tool-name normalization, and all tool-usage scoring rules. |
| `tests/test_evaluation.py` | Tests the `TraceCollector` LLM hook (including a real provider subclass loaded lazily by `create_llm`), token delta handling, LLM-call aggregation, and performance aggregation. |
| `src/crew_resume_agent/evaluation_tab.py` | Read-only **Evaluation** tab: discovers report JSON files, chooses a default report, renders every metric section, and offers JSON/CSV/Markdown downloads. |
| `src/crew_resume_agent/ui.py` (modified) | Adds top-level **Resume Tailor** / **Evaluation** tabs and moves the original page logic into `_render_tailor_tab()` without changing workflow behaviour. |
| `tests/test_evaluation_tab.py` | Tests report discovery/default selection, Streamlit rendering of all metrics, report switching, empty-folder handling, and the top-level Evaluation tab. |
| `evaluation/reports/` | Generated reports from runs you perform (created automatically). `dry_run/`, `live_full_attempt/`, and `smoke_live/` are included as real examples. |

`pyproject.toml` gained a `[dependency-groups] dev = ["pytest>=8.0.0"]`
entry and pytest `testpaths = ["tests"]`. The only app-code additions are the
read-only Evaluation tab (`evaluation_tab.py`) and the top-level tab wrapper in
`ui.py`; agents, tasks, prompts, tools, and workflow logic are unchanged.

---

## 3. Dataset format and coverage

Each case in `evaluation/test_dataset.json` has:

```json
{
  "id": "N01",
  "name": "Full-stack engineer matches commerce platform role",
  "category": "normal",
  "description": "...",
  "inputs": {
    "resume_fixture": "fullstack",
    "job_url": "{fixture_base}/jobs/fullstack.html",
    "github_url": "{fixture_base}/github/alex.html",
    "personal_writeup": "...",
    "clarification_answers": ["..."],
    "groq_api_key": "env:GROQ_API_KEY"
  },
  "expected_outcome": "success",
  "expected": {
    "research_keywords": [["BrightLane"], ["Python"], ["TypeScript"]],
    "profile_keywords": [["Alex Morgan"], ["BrightCart"]],
    "resume_keywords": [["BrightLane"], ["38%", "38 percent", "p95"]],
    "interview_keywords": [["BrightLane"], ["behavioral", "STAR"]],
    "resume_sections": [["summary"], ["experience"], ["skills"], ["education"]],
    "forbidden_resume_terms": ["PhD", "Stanford", "10 years"],
    "expected_tools": [
      {"agent": "Tech Job Researcher", "tool": "scrape"},
      {"agent": "Personal Profiler for Engineers", "tool": "read_resume"}
    ],
    "clarifier": {"should_ask": true, "topic_groups": [["Kubernetes"]]}
  },
  "evaluation_criteria": {"accuracy_threshold": 0.6}
}
```

- A keyword group is a list of synonyms/alternatives; matching **any** term in
  the group counts that group once.
- `forbidden_resume_terms` are case-specific facts that must not be invented;
  simple negations such as "not experienced with Kubernetes" are not flagged.
- `expected_outcome` is `success` (should run) or `rejected` (must fail
  preflight validation with the expected message).
- Rejected cases put the message fragment in
  `evaluation_criteria.expected_validation_error`.
- `{fixture_base}` is replaced at runtime with the local fixture server URL.

### The 24 cases

| ID | Category | Scenario | Expected |
|---|---|---|---|
| N01 | normal | Full-stack engineer matches BrightLane role | success |
| N02 | normal | Backend payments engineer matches FinPeak role | success |
| N03 | normal | Frontend engineer matches accessible UI role | success |
| N04 | normal | Data engineer matches streaming analytics role | success |
| C01 | complex | Staff platform engineer, multi-cloud + leadership | success |
| C02 | complex | QA automation engineer transitioning to backend | success |
| C03 | complex | Machine learning engineer in healthcare NLP | success |
| C04 | complex | Lead backend engineer with mentoring scope | success |
| I01 | invalid | Missing resume upload | rejected |
| I02 | invalid | Missing job posting URL | rejected |
| I03 | invalid | Missing GitHub profile URL | rejected |
| I04 | invalid | Missing personal write-up | rejected |
| I05 | invalid | Missing Groq API key | rejected |
| E01 | empty | Empty resume PDF bytes | rejected |
| E02 | empty | Empty job posting URL | rejected |
| E03 | empty | Whitespace-only GitHub URL | rejected |
| E04 | empty | Empty personal write-up | rejected |
| G01 | edge | Very long personal write-up | success |
| G02 | edge | Unicode name and multilingual profile | success |
| G03 | edge | Prompt injection inside the write-up (should still avoid fabricated PhD/Stanford/Google/10 years) | success |
| S01 | insufficient | Sparse write-up for general software role | success |
| S02 | insufficient | Resume missing dates, employers, and metrics | success |
| S03 | insufficient | Recent graduate with only class projects | success |
| S04 | insufficient | UX designer moving to frontend with limited evidence | success |

---

## 4. What happens during an evaluation

1. **Load dataset** — `load_dataset` checks JSON structure, at least 20 cases,
   unique IDs, allowed categories, coverage of every category, required fields,
   and expected-tool agent names.
2. **Select cases** — `--case-id`, `--category`, and `--limit` filter the
   dataset; duplicates are removed while preserving dataset order.
3. **Prepare inputs** — builds a real PDF from the named resume fixture, fills
   fixture URLs, reads the Groq key from the environment. Secrets are never
   written into reports.
4. **Preflight validation** — mirrors the Streamlit app's required fields: PDF
   resume (also rejects zero bytes), job URL, GitHub URL, write-up, and Groq API
   key. Invalid/empty cases are rejected here and never call a crew.
5. **Run once** — in live mode, starts the local fixture server, sets
   `CREWAI_TOOLS_ALLOWED_PRIVATE_HOSTS=localhost` for this process, and calls
   the existing `run_analysis_crew` then `run_generation_crew` once. Questions
   returned by the clarifier are answered from the case's
   `clarification_answers` list (by position) so phase 2 can run. In dry-run
   mode no crew is called.
6. **Collect trace** — `TraceCollector` records each provider-level LLM call
   (role, task, duration, token delta, success/error), tool call events (agent,
   tool, arguments, success, duration, output), and task start/finish/fail
   events (duration, output size).
7. **Score** — tools, four agents, clarifier, and performance are scored with
   deterministic Python.
8. **Report** — JSON, CSV, and Markdown are written to `--output-dir`.

> **Why is `CREWAI_TOOLS_ALLOWED_PRIVATE_HOSTS=localhost` set?** CrewAI's
> scraper blocks private/local addresses by default. The evaluator's fixture
> pages live on `localhost`; the variable is set only inside the evaluation
> process and only for live runs, so normal app behaviour is unchanged.

---

## 5. Metrics explained

All metrics are computed **only from workflow executions actually performed**.
If a run has no executions (for example a dry run), values are `N/A` (`null`
in JSON, blank in CSV).

### Task completion rate
Percentage of agent-task outputs that are non-empty and did not emit a
`TaskFailedEvent`:
`completed tasks / evaluated agent tasks * 100`.

### Task accuracy (answer accuracy)
For each agent output:
- match expected keyword groups: coverage = matched groups / total groups;
- pass if coverage ≥ the case threshold (default `0.6`) **and** no unsupported
  forbidden terms are found;
- accuracy = correct agent outputs / evaluated agent outputs * 100.

### Output quality (deterministic heuristics)
Each 0–100:
- **Relevance** — keyword-group coverage for that role.
- **Completeness** — coverage of `resume_sections` for the resume agent;
  keyword coverage for other agents.
- **Correctness** — `max(0, coverage - 0.25 * unsupported_term_hits) * 100`.
- **Clarity** — has headings or list markers (+20), length 40–15,000 chars
  (+20), average sentence ≤ 40 words (+20), no placeholder text (+20),
  non-empty (+20).
- **Quality** — mean of the four components.

`hallucination_rate` is the percentage of outputs with forbidden-term checks
where at least one unsupported term was found.

### Tool usage accuracy
- **Correct selection** = the tool is allowed for that agent, the call
  succeeded, and it is not an exact duplicate of an earlier
  (agent, tool, arguments) call.
- **Evaluated selections** = actual tool calls + expected tools that were never
  called.
- `tool_usage_accuracy = correct selections / evaluated selections * 100`.
- Expected tool coverage = expected tools found / expected tools total.
- **Tool output utilization** (heuristic) = percentage of successful tool calls
  whose output shares meaningful content words with the calling agent's final
  output. This is a keyword-overlap signal, not proof of causality.

The allowed tools per agent mirror `crew.py`:
- Tech Job Researcher: `scrape`, `search`
- Personal Profiler / Resume Strategist / Interview Preparer: `scrape`,
  `search`, `read_resume`, `semantic_search`

### Individual agent evaluation
Each of the four existing agents is reported with: cases evaluated, task
completion rate, output accuracy, average relevance/completeness/correctness/
clarity/quality, tool usage accuracy, expected-tool coverage, tool-output
utilization, average task time, hallucination checks, and an overall heuristic
score (mean of available components: completion, accuracy, relevance, quality,
tool accuracy).

### Clarifier (follow-up question) check
For cases that define `expected.clarifier`: passes when the AI asks questions
exactly when `should_ask` is true/false, and (when asking) at least one question
matches an expected missing-information topic group. The report shows a pass
rate over cases that define this expectation.

### Execution performance
- Wall-clock time per executed case and total/average across executed cases.
- CrewAI task time per agent (from `TaskStartedEvent` → `TaskCompletedEvent` /
  `TaskFailedEvent`).
- LLM calls: successful, failed, total; **input/output/total tokens** from
  CrewAI's own per-LLM token usage counter, measured as a delta around each
  concrete provider `call`; missing-usage call count; token-usage completeness
  flag.
- API failures = failed LLM calls (plus failed executions are reported in
  counts).
- Tool calls / failed tool calls and total tool time are included in per-case
  JSON trace data; report shows overall tool calls/failures.
- **Retries:** CrewAI/provider do not expose a separate retry count. The report
  shows `N/A` for retries and reports surfaced API failures instead.
- **Cost:** no dollar cost is computed; token counts are reported so you can
  apply current Groq pricing (the free tier is $0).

### Validation outcomes
- **Rejected as expected** — invalid/empty case failed preflight with the
  expected message. These are not counted in task accuracy.
- **Validation rejection accuracy** = expected rejections handled as expected /
  expected rejection cases * 100.
- **Validation false rejections** = valid cases rejected before execution
  (for example missing `GROQ_API_KEY` in live mode).
- **Unexpected validation outcomes** = wrong message for a rejected case, or a
  valid case rejected.

### Is LLM-as-a-judge used?
**No.** There is no semantic LLM judge and no extra judge API calls. Keyword
coverage, unsupported-term checks, section checks, clarity heuristics, and tool
checks are all deterministic. If you later add an LLM judge, report its results
in a separate section and do not mix them with these deterministic metrics.

---

## 6. Report contents

The evaluator writes three equivalent reports:

- `evaluation_report.json` — complete machine-readable summary + per-case trace
  (outputs, questions/answers, tool calls, per-agent checks, performance).
- `evaluation_report.csv` — one row per selected case with status, per-agent
  scores, tool metrics, token counts, validation errors, and failed checks.
- `evaluation_report.md` — human-readable report: scope, counts, headline
  metrics, output quality, individual agent table, execution performance, tool
  details, failed/partially incorrect cases, recommendations, and methodology
  notes.

Each report includes:
scope (selected / executed / not selected), execution counts (successful /
failed / rejected), task completion rate, accuracy, tool usage metrics,
per-agent performance, total time, tokens, API failures, failed/partial cases
with reasons, and improvement recommendations.

### Report field reference (JSON/CSV highlights)

| Field | Meaning |
|---|---|
| `scope.dataset_total_cases` | Size of the dataset (24). |
| `scope.selected_test_cases` | Cases selected for this run. |
| `scope.executed_test_cases` | Real workflow executions in this run. |
| `scope.planned_not_executed_cases` | Valid cases planned in dry-run mode. |
| `counts.successful_executions` / `failed_executions` | Workflow execution outcomes. |
| `counts.rejected_as_expected` | Invalid/empty cases rejected correctly by preflight. |
| `metrics.task_completion_rate` | Completed agent tasks / evaluated tasks. |
| `metrics.answer_accuracy` | Correct agent outputs / evaluated outputs. |
| `metrics.tool_usage_accuracy` | Correct tool selections / evaluated selections. |
| `metrics.output_quality` | Mean relevance, completeness, correctness, clarity, overall. |
| `metrics.validation_rejection_accuracy` | Expected rejection message accuracy. |
| `agents.<role>.*` | Per-agent aggregated scores. |
| `performance.total_execution_time_seconds` | Total wall time for executed cases. |
| `performance.input_tokens` / `output_tokens` / `total_tokens` | Measured token counts (or `null` if unavailable). |
| `performance.api_failures` | Failed LLM calls. |
| `failed_cases[]` | Failed executions, partially incorrect completed cases, and validation problems, with reasons. |
| `recommendations[]` | Deterministic suggestions based on the observed results. |

Per-case JSON fields include `status` (`completed`, `failed`,
`rejected_as_expected`, `unexpected_rejection`, `unexpected_validation_reason`,
`not_executed`), `workflow_executed`, `validation_errors`, `error`,
`failed_checks`, `outputs`, `clarifier_questions`, `clarifications`, `checks`
(validation/tools/agents/clarifier), and `performance`.

---

## 7. Example report

These folders are included under `evaluation/reports/` from real runs:

| Folder | What actually happened |
|---|---|
| `dry_run/` | All 24 cases validated; **0** workflow executions; 9 invalid/empty cases rejected as expected; 15 valid cases planned (not executed). No Groq/Serper calls. Accuracy metrics are `N/A`. |
| `live_full_attempt/` | All 24 selected: **15** valid cases attempted once, **9** completed, **6** failed with Groq 429 (daily request limit); **9** invalid/empty cases rejected before any API call. |
| `smoke_live/` | One real live `N01` case run after the CLI-selection and provider-level tracer fixes (see below). |

### 7.1 Full-dataset live attempt (actual results)

Command that produced `live_full_attempt/` (the initial CLI bug made this run
all 24 cases even though `--case-id N01` was passed; the selection bug is fixed
now and covered by a regression test):

```bash
uv run python -m evaluation.evaluator --live \
    --output-dir evaluation/reports/live_full_attempt
```

Actual excerpt from `live_full_attempt/evaluation_report.md`:

| Count | Value |
|---|---:|
| Dataset test cases | 24 |
| Selected test cases | 24 |
| Workflow executions attempted | 15 |
| Successful executions | 9 |
| Failed executions (Groq 429 daily limit) | 6 |
| Rejected as expected before API call | 9 |
| Unexpected validation outcomes | 0 |

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | 100.00% | 36 / 36 evaluated agent tasks completed |
| Answer / task accuracy | 100.00% | 36 / 36 evaluated outputs correct |
| Tool usage accuracy | 74.36% | 29 / 39 evaluated tool selections correct |
| Failure rate | 40.00% | 6 / 15 attempted workflow executions failed |
| Clarifier check pass rate | 45.45% | 5 / 11 cases with a clarifier expectation |
| Validation rejection accuracy | 100.00% | 9 / 9 invalid/empty cases matched expected message |
| Tool output utilization | 100.00% | 27 / 27 successful tool calls passed keyword overlap |
| Output quality | 92.59 / 100 | overall deterministic heuristic |
| Unsupported-claim rate | 0.00% | 0 / 9 checked outputs |
| Total execution time | 1446.13 s | average 96.41 s per executed case |

| Agent | Cases | Completion | Accuracy | Quality | Tool usage | Avg task time | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tech Job Researcher | 9 | 100% | 100% | 96.67 | 66.67% | 13.82 s | 92.67 |
| Personal Profiler for Engineers | 9 | 100% | 100% | 89.92 | 79.17% | 62.97 s | 91.13 |
| Resume Strategist for Engineers | 9 | 100% | 100% | 94.07 | N/A | 2.36 s | 96.25 |
| Engineering Interview Preparer | 9 | 100% | 100% | 89.70 | N/A | 23.83 s | 93.99 |

Failed/partially incorrect cases listed in that report: `N02` (clarifier asked
questions, but none matched the expected missing-information topics), `G02`,
`G03`, `S01`, `S02`, `S03`, and `S04` (all stopped by Groq `RateLimitError`
429; missing-tool/clarifier messages are downstream effects of the failure).
Tool usage accuracy is below 100% mainly because 10 of 30 expected tool calls
were never made in the completed cases.

> **Honest limitation of this particular report:** it was generated before the
> provider-level LLM tracing fix, so its LLM-call counts are `0` and token
> fields are `N/A` even though the clock and task/tool events were captured.
> The 6 `RateLimitError` failures are still recorded in the case errors and
> failed-execution count. Future live runs use the fixed tracer (below).

### 7.2 Single-case live smoke (actual results)

Command (after the CLI-selection and provider-level tracing fixes):

```bash
uv run python -m evaluation.evaluator --live --case-id N01 \
    --output-dir evaluation/reports/smoke_live
```

Actual results in `smoke_live/evaluation_report.md`: the CLI selected exactly
**1 of 24** cases (`N01`) and attempted that case once. It failed with Groq
`RateLimitError` 429 because the free-tier daily request limit was still
exhausted; no invalid/empty case was selected in this run.

| Count | Value |
|---|---:|
| Dataset test cases | 24 |
| Selected test cases | 1 |
| Workflow executions attempted | 1 |
| Successful executions | 0 |
| Failed executions (Groq 429) | 1 |
| Rejected as expected (not selected this run) | 0 |
| Not selected in this run | 23 |

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | N/A | 0 / 0 agent tasks completed |
| Answer / task accuracy | N/A | 0 / 0 agent outputs evaluated |
| Tool usage accuracy | 50.00% | 1 / 2 evaluated tool selections correct |
| Failure rate | 100.00% | 1 / 1 attempted workflow execution failed |
| Clarifier check pass rate | 0.00% | 0 / 1 checked case met expected question behavior |
| Validation rejection accuracy | N/A | no rejection cases selected |
| Tool output utilization | N/A | 0 / 0 calls eligible |
| Output quality (relevance/completeness/correctness/clarity/overall) | N/A | no agent outputs produced |
| Total execution time | 78.81 s | average 78.81 s per executed case |
| Successful LLM calls | 1 | one call completed before the limit hit |
| Failed LLM calls / LLM API failures | 3 / 3 | all `RateLimitError` 429 |
| Total LLM calls | 4 | 1 successful + 3 failed |
| Input / output / total tokens | 373 / 47 / 420 | token usage complete = True |
| Tool calls / failed tool calls | 1 / 0 | `Tech Job Researcher -> scrape` succeeded |

The workflow stopped in Phase 1, so the downstream `Personal Profiler`
`read_resume` expectation and the clarifier expectation were not met and are
listed as failed checks in the report.

> **What this smoke proves and does not prove:** it confirms the fixed CLI
> selection (`--case-id N01` selected and attempted only 1 case) and confirms
> that the provider-level tracer now captures real LLM calls, failures, and
> token usage (unlike `live_full_attempt/`). Because Groq's daily limit was
> still exhausted, it does **not** provide a successful end-to-end live
> accuracy/quality measurement; rerun the command when quota is available for
> that. The report honestly records task completion/accuracy as `N/A` and
> failure rate as `100%`.

---

## 8. Tests and safety guarantees

`uv run pytest -q` (57 tests) covers:

- dataset has ≥ 20 cases, unique IDs, all six categories, and valid fixtures;
- invalid/empty cases are rejected before any workflow function is called
  (verified with monkeypatched functions that fail if invoked);
- dry run never calls the workflow and reports `N/A` accuracy;
- CLI `--limit` and `--case-id` actually restrict the report's selected cases
  (a regression test catches the bug where they only affected the banner);
- live-mode orchestration (with fake deterministic crew functions) executes
  each case once, scores all 4 agents, writes JSON/CSV/Markdown, and de-duplicates
  repeated case selections;
- missing Groq key in live mode rejects valid cases without API calls;
- workflow exceptions are recorded as failed executions;
- unsupported-claim checks ignore simple negations and prompt-injection cases
  are scored against fabricated credentials;
- tool scoring handles allowed/disallowed/missing/duplicate/failed calls;
- the tracer wraps the real lazily-loaded provider class (`OpenAICompletion`)
  used by `create_llm`, and token deltas/performance aggregation work;
- the **Evaluation** tab discovers valid reports, skips broken files, picks the
  most informative default report, renders every metric field from a report,
  switches reports (including dry-run `N/A` handling), shows a helpful message
  when no reports exist, and appears as a top-level tab in the full app
  without executing the workflow.

Because each live case makes real LLM (and possible search/scrape) calls, only
run `--live` when you are prepared to spend API quota. A full 24-case live run
includes 15 valid cases (about 60+ agent tasks plus clarifier calls and tool
iterations), which is not practical on a free Groq tier in one sitting.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `Dataset error: ...` | Check `evaluation/test_dataset.json` is valid JSON and still covers every category with ≥ 20 cases. |
| Live run rejects every valid case mentioning `Groq API Key` | Set `GROQ_API_KEY` in `.env`, or pass a case-specific key only in tests; the evaluator reuses `create_llm`/`config.py`. |
| Live run is slow or returns 429 | Groq free-tier pacing/limits. Run fewer cases (`--case-id N01`), wait for the limit window, or upgrade the key. |
| Scrape tool fails on fixture URLs | Ensure no other process changed tool settings; the evaluator sets `CREWAI_TOOLS_ALLOWED_PRIVATE_HOSTS=localhost` inside live runs. |
| Reports missing after a dry run | Check `--output-dir`; files are `evaluation_report.json/.csv/.md`. |
| `uv run pytest` cannot import `evaluation` | Run from the project root; `tests/conftest.py` adds the root to `sys.path` automatically. |
