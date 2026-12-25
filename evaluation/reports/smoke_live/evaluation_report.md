# Crew Resume Agent — Evaluation Report

Generated (UTC): `2026-12-25T11:19:05.314117+00:00`

## Scope

- Dataset cases: **24**
- Selected test cases in this run: **1** (workflow executions: **1**, dry-run planned only: **0**)
- Not selected in this run: **23**
- Metrics below cover only workflow executions actually performed in this run. Invalid/empty cases rejected before any API call are counted under validation outcomes, not under task accuracy. Dry-run cases without workflow executions are reported as N/A.

## Execution Counts

| Count | Value |
|---|---:|
| Total dataset test cases | 24 |
| Test cases selected in this run | 1 |
| Workflow executions attempted | 1 |
| Successful executions | 0 |
| Failed executions | 1 |
| Valid cases planned but not executed (dry run) | 0 |
| Validation rejections handled as expected | 0 |
| Expected rejection cases | 0 |
| Unexpected validation outcomes | 0 |
| Validation false rejections of valid cases | 0 |

## Headline Metrics

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | N/A | 0 / 0 agent tasks completed |
| Answer / task accuracy | N/A | 0 / 0 agent outputs correct |
| Tool usage accuracy | 50.00% | 1 / 2 evaluated tool selections correct |
| Failure rate | 100.00% | 1 / 1 attempted workflow executions failed |
| Clarifier check pass rate | 0.00% | expected question behavior met |
| Validation rejection accuracy | N/A | invalid/empty cases rejected with expected message |
| Tool output utilization | N/A | 0 / 0 calls passed keyword-overlap heuristic |

## Output Quality (Deterministic Heuristics)

| Component | Score |
|---|---:|
| Relevance | N/A / 100 |
| Completeness | N/A / 100 |
| Correctness | N/A / 100 |
| Clarity | N/A / 100 |
| Overall quality | N/A / 100 |
| Unsupported-claim rate | N/A (0 / 0 checked outputs) |

## Individual Agent Performance

| Agent | Cases | Task completion | Output accuracy | Relevance | Completeness | Correctness | Clarity | Quality | Tool usage | Avg task time | Overall heuristic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tech Job Researcher | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A / 100 |
| Personal Profiler for Engineers | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A / 100 |
| Resume Strategist for Engineers | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A / 100 |
| Engineering Interview Preparer | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A / 100 |

## Execution Performance

| Metric | Value |
|---|---:|
| Total workflow execution time (executed cases) | 78.81 s |
| Average execution time per executed case | 78.81 s |
| Successful LLM calls | 1 |
| Failed LLM calls | 3 |
| Total LLM calls | 4 |
| Input tokens | 373 |
| Output tokens | 47 |
| Total tokens | 420 |
| Cases with token usage | 1 |
| Successful LLM calls missing token usage | 0 |
| Token usage complete | True |
| LLM API failures | 3 |
| Retries | N/A (not separately exposed) |
| Tool calls / failed tool calls | 1 / 0 |

### Task execution time by agent

| Agent | Total task time | Average task time |
|---|---:|---:|
| Tech Job Researcher | 70.71 s | 70.71 s |

## Tool Usage Details

| Metric | Value |
|---|---:|
| Total tool calls | 1 |
| Failed tool calls | 0 |
| Incorrect tool selections | 0 |
| Unnecessary/duplicate tool calls | 0 |
| Expected tools found | 1 / 2 |
| Expected tool coverage | 50.00% |
| Tool usage accuracy | 50.00% |
| Tool output utilization | N/A |

## Failed or Partially Incorrect Cases

- **N01 — Full-stack engineer matches commerce platform role** (normal, `failed`)
  - RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m6zahh3kew1aeax0m4yb9kjk` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', 'code': 'rate_limit_exceeded'}}
  - Missing expected tool: Personal Profiler for Engineers -> read_resume
  - Clarifier check failed: expected the AI to ask follow-up questions, but none were asked

## Recommendations for Improvement

- Only 1 of 24 dataset cases were evaluated in this run. Run the remaining cases (for example with `--case-id` or `--limit`) before treating the metrics as full-dataset results.
- Some executions/API calls failed. Check GROQ_API_KEY and SERPER_API_KEY, inspect the failed case errors, and respect Groq free-tier limits (10 req/min, 100 req/day, 8K tokens/min, 200K tokens/day).
- The follow-up question step did not meet its expected behavior in some cases. Review CLARIFICATION_PROMPT and the missing-information cases.
- Tool selection was not fully correct: verify agents are calling expected tools, check failed tool calls, and remove redundant calls.

## Methodology Notes

- No LLM-as-a-judge was used, so there are no extra judge API calls or costs. Accuracy, relevance, completeness, correctness, clarity, and unsupported-claim checks are deterministic Python heuristics over keyword groups and explicit forbidden terms.
- **Accuracy** is the percentage of expected agent task outputs whose keyword-group coverage meets the case threshold and that contain no unsupported-term matches.
- **Clarity** is a structure/readability heuristic (non-empty, headings/lists, length, sentence length, no placeholder text), not a semantic grammar judgment.
- **Tool output utilization** checks whether an agent's final output shares meaningful content words with the tool output. It is a heuristic, not proof of causality.
- **Invalid/empty inputs** are rejected by preflight validation before any CrewAI/LLM call, saving API quota. They are reported separately from task accuracy.
- **Token usage** is measured from CrewAI's LLM token counter around each `LLM.call` inside the evaluation process. Retries are not exposed separately by CrewAI/provider.
