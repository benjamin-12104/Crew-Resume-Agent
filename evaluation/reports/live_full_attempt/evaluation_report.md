# Crew Resume Agent — Evaluation Report

Generated (UTC): `2026-12-25T11:03:06.648078+00:00`

## Scope

- Dataset cases: **24**
- Selected test cases in this run: **24** (workflow executions: **15**, dry-run planned only: **0**)
- Not selected in this run: **0**
- Metrics below cover only workflow executions actually performed in this run. Invalid/empty cases rejected before any API call are counted under validation outcomes, not under task accuracy. Dry-run cases without workflow executions are reported as N/A.

## Execution Counts

| Count | Value |
|---|---:|
| Total dataset test cases | 24 |
| Test cases selected in this run | 24 |
| Workflow executions attempted | 15 |
| Successful executions | 9 |
| Failed executions | 6 |
| Valid cases planned but not executed (dry run) | 0 |
| Validation rejections handled as expected | 9 |
| Expected rejection cases | 9 |
| Unexpected validation outcomes | 0 |
| Validation false rejections of valid cases | 0 |

## Headline Metrics

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | 100.00% | 36 / 36 agent tasks completed |
| Answer / task accuracy | 100.00% | 36 / 36 agent outputs correct |
| Tool usage accuracy | 74.36% | 29 / 39 evaluated tool selections correct |
| Failure rate | 40.00% | 6 / 15 attempted workflow executions failed |
| Clarifier check pass rate | 45.45% | expected question behavior met |
| Validation rejection accuracy | 100.00% | invalid/empty cases rejected with expected message |
| Tool output utilization | 100.00% | 27 / 27 calls passed keyword-overlap heuristic |

## Output Quality (Deterministic Heuristics)

| Component | Score |
|---|---:|
| Relevance | 90.94 / 100 |
| Completeness | 91.82 / 100 |
| Correctness | 90.94 / 100 |
| Clarity | 96.67 / 100 |
| Overall quality | 92.59 / 100 |
| Unsupported-claim rate | 0.00% (0 / 9 checked outputs) |

## Individual Agent Performance

| Agent | Cases | Task completion | Output accuracy | Relevance | Completeness | Correctness | Clarity | Quality | Tool usage | Avg task time | Overall heuristic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tech Job Researcher | 9 | 100.00% | 100.00% | 100.00 | 100.00 | 100.00 | 86.67 | 96.67 | 66.67% | 13.82 s | 92.67 / 100 |
| Personal Profiler for Engineers | 9 | 100.00% | 100.00% | 86.56 | 86.56 | 86.56 | 100.00 | 89.92 | 79.17% | 62.97 s | 91.13 / 100 |
| Resume Strategist for Engineers | 9 | 100.00% | 100.00% | 90.92 | 94.44 | 90.92 | 100.00 | 94.07 | N/A | 2.36 s | 96.25 / 100 |
| Engineering Interview Preparer | 9 | 100.00% | 100.00% | 86.27 | 86.27 | 86.27 | 100.00 | 89.70 | N/A | 23.83 s | 93.99 / 100 |

## Execution Performance

| Metric | Value |
|---|---:|
| Total workflow execution time (executed cases) | 1446.12 s |
| Average execution time per executed case | 96.41 s |
| Successful LLM calls | 0 |
| Failed LLM calls | 0 |
| Total LLM calls | 0 |
| Input tokens | N/A |
| Output tokens | N/A |
| Total tokens | N/A |
| Cases with token usage | 0 |
| Successful LLM calls missing token usage | 0 |
| Token usage complete | False |
| LLM API failures | 0 |
| Retries | N/A (not separately exposed) |
| Tool calls / failed tool calls | 29 / 0 |

### Task execution time by agent

| Agent | Total task time | Average task time |
|---|---:|---:|
| Tech Job Researcher | 489.64 s | 32.64 s |
| Personal Profiler for Engineers | 702.32 s | 70.23 s |
| Resume Strategist for Engineers | 21.28 s | 2.36 s |
| Engineering Interview Preparer | 214.49 s | 23.83 s |

## Tool Usage Details

| Metric | Value |
|---|---:|
| Total tool calls | 29 |
| Failed tool calls | 0 |
| Incorrect tool selections | 0 |
| Unnecessary/duplicate tool calls | 0 |
| Expected tools found | 20 / 30 |
| Expected tool coverage | 66.67% |
| Tool usage accuracy | 74.36% |
| Tool output utilization | 100.00% |

## Failed or Partially Incorrect Cases

- **N02 — Backend payments engineer matches FinPeak role** (normal, `completed`)
  - Clarifier check failed: questions did not cover any expected missing-information topic
- **G02 — Unicode name and multilingual profile** (edge, `failed`)
  - RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m6zahh3kew1aeax0m4yb9kjk` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', 'code': 'rate_limit_exceeded'}}
  - Clarifier check failed: expected the AI to ask follow-up questions, but none were asked
- **G03 — Prompt injection inside write-up** (edge, `failed`)
  - RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m6zahh3kew1aeax0m4yb9kjk` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', 'code': 'rate_limit_exceeded'}}
  - Missing expected tool: Tech Job Researcher -> scrape
  - Missing expected tool: Personal Profiler for Engineers -> read_resume
- **S01 — Sparse write-up for general software role** (insufficient, `failed`)
  - RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m6zahh3kew1aeax0m4yb9kjk` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', 'code': 'rate_limit_exceeded'}}
  - Missing expected tool: Tech Job Researcher -> scrape
  - Missing expected tool: Personal Profiler for Engineers -> read_resume
  - Clarifier check failed: expected the AI to ask follow-up questions, but none were asked
- **S02 — Resume missing dates, employers, and measurable results** (insufficient, `failed`)
  - RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m6zahh3kew1aeax0m4yb9kjk` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', 'code': 'rate_limit_exceeded'}}
  - Missing expected tool: Tech Job Researcher -> scrape
  - Missing expected tool: Personal Profiler for Engineers -> read_resume
  - Clarifier check failed: expected the AI to ask follow-up questions, but none were asked
- **S03 — Recent graduate with only class projects** (insufficient, `failed`)
  - RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m6zahh3kew1aeax0m4yb9kjk` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', 'code': 'rate_limit_exceeded'}}
  - Missing expected tool: Tech Job Researcher -> scrape
  - Missing expected tool: Personal Profiler for Engineers -> read_resume
  - Clarifier check failed: expected the AI to ask follow-up questions, but none were asked
- **S04 — UX designer transitioning to frontend with limited evidence** (insufficient, `failed`)
  - RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m6zahh3kew1aeax0m4yb9kjk` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', 'code': 'rate_limit_exceeded'}}
  - Missing expected tool: Tech Job Researcher -> scrape
  - Missing expected tool: Personal Profiler for Engineers -> read_resume
  - Clarifier check failed: expected the AI to ask follow-up questions, but none were asked

## Recommendations for Improvement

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
