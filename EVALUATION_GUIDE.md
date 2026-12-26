# Crew Resume Agent — Evaluation Guide

This guide explains the evaluation system added to the Crew Resume Agent. The
evaluation runner is **separate from the Streamlit workflow**: the agents,
tasks, tools, and prompts are unchanged. The app's **Evaluation** tab is a
read-only dashboard over saved evaluation reports and never runs the workflow
or calls an API.

- **No paid evaluation API / LLM-as-a-judge is used.** All scoring is
  deterministic Python (keyword groups, validation, tool checks).
- **Basic metrics only.** Reports and the Evaluation tab show scope/execution
  counts, task completion, answer accuracy, tool usage accuracy, failure rate,
  validation rejection accuracy, execution time, and LLM call/token/failure
  counts. Per-agent breakdowns, output quality heuristics, and generated output
  text are not saved or displayed.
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
> 8K tokens/minute, and 200K tokens/day. One live case runs 4 agent tasks plus up
> to 1 clarifier call, and agents may call tools and iterate. Start with
> `--limit 1` or `--case-id N01`. Every LLM attempt is paced globally by the app
> at `CREW_MAX_RPM=2` (about 30.5 seconds between requests), so a live case can
> take several minutes.

> **What actually ran:** `evaluation/reports/dry_run/` is the safe 24-case dry
> run (no API calls). `evaluation/reports/live_full_attempt/` is a real Groq
> live run that attempted all 15 valid cases once plus 9 invalid/empty preflight
> rejections; Groq's daily 100-request limit stopped 6 of the 15 cases (429).
> `smoke_live/` is a single-case `N01` live run from before the rate-limit fix;
> it hit the same daily 429 and recorded 4 captured LLM calls (1 success + 3
> failed retries), exposing hidden retries. See
> [section 7](#7-example-report) for the actual summaries.

**Why Groq 429s kept appearing even with `max_rpm=1` or `2`:** the observed
errors were not per-minute limit errors. Groq reported `requests per day (RPD):
Limit 100, Used 100, Requested 1` — the free-tier **daily** quota was exhausted.
`max_rpm` only spaces requests within a minute (and CrewAI's `max_rpm` did not
cover the direct clarifier call or reset between crews). In addition, CrewAI's
built-in 429 retry wrapper and hidden LiteLLM/OpenAI SDK retries turned one
failed logical call into up to 4 captured LLM calls, burning extra requests.
The fix in `crew.py` and `rate_limit.py`:

- one process-wide `RequestPacer` spaces every LLM attempt (~30.5 s at 2 RPM);
- `RateLimitedGroqLLM` bypasses CrewAI's retry wrapper and passes
  `num_retries=0` / `max_retries=0` (with `is_litellm=True`), and agents use
  `max_retry_limit=0`;
- daily RPD/TPD quota errors raise an actionable `GroqRateLimitError`
  immediately without retrying; a short transient 429 is retried at most once
  after the server's suggested wait (only if ≤ 65 s).

Lowering `max_rpm` cannot restore an exhausted daily quota. Wait for the quota
to reset, use a key with remaining quota, or run fewer live cases.

### View the metrics in the app

Every report written under `evaluation/reports/` can be viewed in the app:

```bash
uv run streamlit run src/crew_resume_agent/app.py
```

Open the **Evaluation** tab (next to **Resume Tailor**). Use the **Evaluation
report** dropdown to switch between saved reports and **Refresh reports** to
reload the folder after running the CLI. The tab displays the basic metrics from
the selected report: scope/execution/rejection counts, task completion, answer
accuracy, tool usage accuracy, failure rate, validation rejection accuracy,
execution time, LLM call/token/failure counts, failed cases, recommendations, an
all-case table, and JSON/CSV/Markdown download buttons. It only reads report
files; it does not run the evaluator, workflow, or any API. Set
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
| `evaluation/tracer.py` | Temporary tracing while one workflow runs: wraps concrete provider `call` methods (including `RateLimitedGroqLLM.call`) to count calls and token deltas, and listens to CrewAI task/tool events for timings and tool calls. Removes all hooks on exit. |
| `evaluation/metrics.py` | Pure deterministic scoring helpers: keyword-group matching with word boundaries, unsupported-claim detection with simple negation handling, and LLM/token/task-time aggregation. The detailed per-agent and quality checks feed the basic aggregates only and are not written to reports. |
| `evaluation/tool_evaluator.py` | Deterministic tool-usage checks used for tool usage accuracy and failure reasons: allowed tools per agent, missing expected tools, failed calls, duplicate/redundant calls, disallowed calls. |
| `evaluation/agent_evaluator.py` | Internal per-agent checks (completion, answer/keyword accuracy, tool usage) used to compute the basic task completion and answer accuracy metrics. |
| `evaluation/report_generator.py` | Builds the basic summary and writes `evaluation_report.json`, `evaluation_report.csv`, and `evaluation_report.md`, including recommendations. JSON cases contain basic per-case rows only. |
| `evaluation/evaluator.py` | Dataset loader/validator, CLI, case selection, preflight validation, one-run-per-case execution, tracing integration, deterministic checks, report writing. |
| `tests/conftest.py` | Adds the project root to `sys.path` so tests can import the local `evaluation` package. |
| `tests/test_crew.py` | Tests dataset integrity, CLI selection (including `--limit` and `--case-id` scoping), preflight rejection, dry-run safety, one-execution-per-case, fake live runs, basic reports, missing keys, and workflow failures. |
| `tests/test_agents.py` | Tests keyword matching, negation-aware unsupported-claim checks, internal per-agent scoring, and clarifier checks used for basic metrics. |
| `tests/test_tools.py` | Tests the real PDF reader, local fixture server, tool-name normalization, and all tool-usage scoring rules. |
| `tests/test_evaluation.py` | Tests the `TraceCollector` LLM hook on `RateLimitedGroqLLM.call`, token delta handling, LLM-call aggregation, and performance aggregation. |
| `tests/test_rate_limit.py` | Tests global request pacing, shared pacers, `Retry-After`/duration parsing, no retry for daily RPD errors, one bounded retry for short transient 429s, no sleep for long waits, and the request count/retry params of `create_llm`/`RateLimitedGroqLLM.call`. |
| `src/crew_resume_agent/evaluation_tab.py` | Read-only **Evaluation** tab: discovers report JSON files, chooses a default report, renders the basic metric sections, and offers JSON/CSV/Markdown downloads. |
| `src/crew_resume_agent/rate_limit.py` | Shared request pacer and Groq 429 handler used by every LLM call in the app. |
| `src/crew_resume_agent/ui.py` (modified) | Adds top-level **Resume Tailor** / **Evaluation** tabs and moves the original page logic into `_render_tailor_tab()` without changing workflow behaviour. |
| `tests/test_evaluation_tab.py` | Tests report discovery/default selection, Streamlit rendering of basic metrics only, report switching, empty-folder handling, and the top-level Evaluation tab. |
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

### Scope and execution counts
- **Dataset cases** — total cases in `evaluation/test_dataset.json` (24).
- **Selected cases** — cases chosen by `--case-id`, `--category`, or `--limit`.
- **Workflow executions attempted** — selected valid cases actually run.
- **Successful / failed executions** — whether the workflow returned without
  raising an exception.
- **Validation rejections handled as expected** — invalid/empty cases rejected
  by preflight validation before any API call.
- **Valid cases planned but not executed** — valid cases in a dry run.
- **Validation false rejections** — valid cases rejected before execution
  (for example missing `GROQ_API_KEY` in live mode).
- **Unexpected validation outcomes** — a rejected case got the wrong message,
  or a valid case was rejected.

### Task completion rate
Percentage of agent tasks that produced a non-empty output and did not emit a
`TaskFailedEvent`:
`completed tasks / evaluated agent tasks * 100`.

### Answer / task accuracy
For each agent output:
- match expected keyword groups: coverage = matched groups / total groups;
- pass if coverage ≥ the case threshold (default `0.6`) **and** no unsupported
  forbidden terms are found;
- `answer_accuracy = correct agent outputs / evaluated agent outputs * 100`.

### Tool usage accuracy
- **Correct selection** = the tool is allowed for that agent, the call
  succeeded, and it is not an exact duplicate of an earlier
  (agent, tool, arguments) call.
- **Evaluated selections** = actual tool calls + expected tools that were never
  called.
- `tool_usage_accuracy = correct selections / evaluated selections * 100`.

The allowed tools per agent mirror `crew.py`:
- Tech Job Researcher: `scrape`, `search`
- Personal Profiler / Resume Strategist / Interview Preparer: `scrape`,
  `search`, `read_resume`, `semantic_search`

### Failure rate
`failed executions / attempted workflow executions * 100`. It is `N/A` when no
workflow was executed.

### Validation rejection accuracy
`expected rejections handled as expected / expected rejection cases * 100`.
Invalid/empty cases are rejected before any API call and are never mixed into
task accuracy.

### Execution performance
- **Total / average execution time** — wall-clock time across executed cases.
- **LLM calls** — successful, failed, and total calls captured around each
  concrete LLM attempt (including retries). `LLM API failures` equals failed
  LLM calls.
- **Tokens** — input, output, and total tokens measured as deltas around each
  LLM call from CrewAI's own token-usage counter. They are `N/A` when no live
  call reported usage.

### Internal checks that are not reported
Per-agent completion/accuracy checks, clarifier behavior checks, and tool-call
details are still used internally to compute the basic metrics and the
`failed_checks` / failed-case reasons. They are intentionally **not** written as
separate report sections or UI metrics (no per-agent breakdown, quality score,
hallucination rate, or tool-output-utilization rate).

### Is LLM-as-a-judge used?
**No.** There is no semantic LLM judge and no extra judge API calls. Keyword
coverage, unsupported-term checks, validation results, and tool-call checks are
all deterministic Python.

---

## 6. Report contents

The evaluator writes three equivalent basic reports:

- `evaluation_report.json` — `summary` plus one basic row per selected case.
- `evaluation_report.csv` — one basic row per selected case.
- `evaluation_report.md` — human-readable report: scope, execution counts,
  basic metrics, performance, failed/partially incorrect cases,
  recommendations, and methodology notes.

Each report includes scope and execution counts, the basic metrics, execution
time, LLM call/token/failure counts, failed cases with reasons, and
recommendations. Raw outputs, per-agent breakdowns, and detailed check objects
are not saved.

### Report field reference (JSON/CSV highlights)

| Field | Meaning |
|---|---|
| `scope.dataset_total_cases` | Size of the dataset (24). |
| `scope.selected_test_cases` | Cases selected for this run. |
| `scope.executed_test_cases` | Real workflow executions in this run. |
| `scope.planned_not_executed_cases` | Valid cases planned in dry-run mode. |
| `counts.workflow_executed` / `successful_executions` / `failed_executions` | Workflow execution outcomes. |
| `counts.rejected_as_expected` / `expected_rejections_total` | Validation rejections and expected total. |
| `metrics.task_completion_rate` | Completed agent tasks / evaluated tasks. |
| `metrics.answer_accuracy` | Correct agent outputs / evaluated outputs. |
| `metrics.tool_usage_accuracy` | Correct tool selections / evaluated selections. |
| `metrics.failure_rate` | Failed executions / attempted executions. |
| `metrics.validation_rejection_accuracy` | Expected rejection message accuracy. |
| `task_counts.*` | Numerator/denominator details behind completion/accuracy. |
| `tool_counts.*` | Total/failed tool calls, correct/evaluated selections. |
| `performance.total_execution_time_seconds` / `average_execution_time_seconds` | Wall time for executed cases. |
| `performance.successful_llm_calls` / `failed_llm_calls` / `total_llm_calls` | Traced LLM call outcomes. |
| `performance.input_tokens` / `output_tokens` / `total_tokens` | Measured token counts (or `null` if unavailable). |
| `performance.api_failures` | Failed LLM calls. |
| `failed_cases[]` | Failed executions, partially incorrect completed cases, and validation problems, with reasons. |
| `recommendations[]` | Deterministic suggestions based on the observed results. |

Per-case JSON/CSV fields are basic only: `case_id`, `name`, `category`,
`expected_outcome`, `status` (`completed`, `failed`, `rejected_as_expected`,
`unexpected_rejection`, `unexpected_validation_reason`, `not_executed`),
`workflow_executed`, `dry_run`, `execution_time_seconds`,
`task_completion_pct`, `task_accuracy_correct`, `task_accuracy_evaluated`,
`tool_usage_accuracy`, `tool_calls`, `failed_tool_calls`,
`llm_calls_successful`, `llm_calls_failed`, `input_tokens`, `output_tokens`,
`total_tokens`, `validation_errors`, `error`, and `failed_checks`.

---

## 7. Example report

These folders are included under `evaluation/reports/` from real runs:

| Folder | What actually happened |
|---|---|
| `dry_run/` | All 24 cases validated; **0** workflow executions; 9 invalid/empty cases rejected as expected; 15 valid cases planned (not executed). No Groq/Serper calls. Accuracy metrics are `N/A`. |
| `live_full_attempt/` | All 24 selected: **15** valid cases attempted once, **9** completed, **6** failed with Groq 429 (daily request limit); **9** invalid/empty cases rejected before any API call. |
| `smoke_live/` | One real live `N01` case run after the CLI-selection and provider-level tracer fixes; it hit Groq's daily 429 and its 4 traced LLM calls (1 success + 3 retries) exposed the hidden retry problem that `rate_limit.py` now fixes. |

### 7.1 Full-dataset live attempt (actual results)

Command that produced `live_full_attempt/` (the initial CLI bug made this run
all 24 cases even though `--case-id N01` was passed; the selection bug is fixed
now and covered by a regression test):

```bash
uv run python -m evaluation.evaluator --live \
    --output-dir evaluation/reports/live_full_attempt
```

Actual excerpt from `live_full_attempt/evaluation_report.md` (basic metrics):

| Count | Value |
|---|---:|
| Dataset test cases | 24 |
| Selected test cases | 24 |
| Workflow executions attempted | 15 |
| Successful executions | 9 |
| Failed executions (Groq 429 daily limit) | 6 |
| Validation rejections handled as expected | 9 |
| Expected rejection cases | 9 |
| Unexpected validation outcomes | 0 |
| Validation false rejections of valid cases | 0 |

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | 100.00% | 36 / 36 agent tasks completed |
| Answer / task accuracy | 100.00% | 36 / 36 evaluated outputs correct |
| Tool usage accuracy | 74.36% | 29 / 39 tool selections correct |
| Failure rate | 40.00% | 6 / 15 attempted workflow executions failed |
| Validation rejection accuracy | 100.00% | 9 / 9 invalid/empty cases rejected as expected |

| Performance metric | Value |
|---|---:|
| Total execution time | 1446.12 s |
| Average execution time per executed case | 96.41 s |
| Successful LLM calls | 0 |
| Failed LLM calls | 0 |
| Total LLM calls | 0 |
| Input / output / total tokens | N/A |
| LLM API failures | 0 |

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
| Validation rejections handled as expected (not selected this run) | 0 |
| Not selected in this run | 23 |

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | N/A | 0 / 0 agent tasks completed |
| Answer / task accuracy | N/A | 0 / 0 evaluated outputs correct |
| Tool usage accuracy | 50.00% | 1 / 2 tool selections correct |
| Failure rate | 100.00% | 1 / 1 attempted workflow execution failed |
| Validation rejection accuracy | N/A | 0 / 0 invalid/empty cases rejected as expected |

| Performance metric | Value |
|---|---:|
| Total execution time | 78.81 s |
| Average execution time per executed case | 78.81 s |
| Successful LLM calls | 1 |
| Failed LLM calls | 3 |
| Total LLM calls | 4 |
| Input / output / total tokens | 373 / 47 / 420 |
| LLM API failures | 3 |

The workflow stopped in Phase 1, so the downstream `Personal Profiler`
`read_resume` expectation and the clarifier expectation were not met and are
listed as failed checks in the report.

> **What this smoke proves and does not prove:** it confirms the fixed CLI
> selection (`--case-id N01` selected and attempted only 1 case) and confirms
> that the provider-level tracer captures real LLM calls, failures, and token
> usage (unlike `live_full_attempt/`). It was run **before** the rate-limit fix:
> the 4 captured LLM calls for one logical failed case (1 success + 3 identical
> 429 failures) revealed CrewAI/LiteLLM/SDK hidden retries. With the fix, a
> daily RPD 429 is not retried and the shared pacer spaces every attempt. The
> report itself still records task completion/accuracy as `N/A` and failure
> rate as `100%`. Because Groq's daily limit was exhausted, no successful
> end-to-end live accuracy measurement was obtained after the fix; rerun when
> quota is available for that.

---

## 8. Tests and safety guarantees

`uv run pytest -q` (67 tests) covers:

- dataset has ≥ 20 cases, unique IDs, all six categories, and valid fixtures;
- invalid/empty cases are rejected before any workflow function is called
  (verified with monkeypatched functions that fail if invoked);
- dry run never calls the workflow and reports `N/A` accuracy;
- CLI `--limit` and `--case-id` actually restrict the report's selected cases
  (a regression test catches the bug where they only affected the banner);
- live-mode orchestration (with fake deterministic crew functions) executes
  each case once, computes basic metrics, writes basic JSON/CSV/Markdown
  reports, and de-duplicates repeated case selections;
- missing Groq key in live mode rejects valid cases without API calls;
- workflow exceptions are recorded as failed executions;
- unsupported-claim checks ignore simple negations and prompt-injection cases
  are scored against fabricated credentials;
- tool scoring handles allowed/disallowed/missing/duplicate/failed calls;
- the tracer wraps `RateLimitedGroqLLM.call` from `create_llm`, and token
  deltas/performance aggregation work;
- global pacing shares one pacer per RPM setting, parses `Retry-After` and
  Groq duration hints, never retries daily RPD/TPD errors, retries a short
  transient 429 once, does not sleep on long waits, and `create_llm` forwards
  `num_retries=0`/`max_retries=0` so an RPD 429 sends exactly one request;
- the **Evaluation** tab discovers valid reports, skips broken files, picks the
  most informative default report, renders basic metrics only, switches
  reports (including dry-run `N/A` handling), shows a helpful message when no
  reports exist, and appears as a top-level tab in the full app without
  executing the workflow.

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
| Live run is slow | Every LLM attempt is paced globally at 2 RPM (~30.5 s between request starts), so a live case can take several minutes. |
| Live run returns 429 with `requests per day (RPD)` / `tokens per day (TPD)` | The free-tier daily quota (100 requests/day) is exhausted. Lowering `max_rpm` cannot restore it. Wait for reset, use another key, or run fewer live cases; the app now fails fast without hidden retries. |
| Live run returns a short transient 429 | The app retries once after the server's suggested wait (if ≤ 65 s). If it persists, wait for the rate-limit window, reduce concurrent runs, or upgrade the key. |
| Scrape tool fails on fixture URLs | Ensure no other process changed tool settings; the evaluator sets `CREWAI_TOOLS_ALLOWED_PRIVATE_HOSTS=localhost` inside live runs. |
| Reports missing after a dry run | Check `--output-dir`; files are `evaluation_report.json/.csv/.md`. |
| `uv run pytest` cannot import `evaluation` | Run from the project root; `tests/conftest.py` adds the root to `sys.path` automatically. |
