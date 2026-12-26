# Crew Resume Agent — Evaluation Report

Generated (UTC): `2026-12-25T11:03:06.648078+00:00`

## Scope

- Dataset cases: **24**
- Selected test cases: **24** (workflow executions: **15**, dry-run planned only: **0**)
- Not selected in this run: **0**
- Metrics cover only workflow executions actually performed. Preflight rejections are counted separately and never mixed into task accuracy.

## Execution Counts

| Count | Value |
|---|---:|
| Workflow executions attempted | 15 |
| Successful executions | 9 |
| Failed executions | 6 |
| Validation rejections handled as expected | 9 |
| Expected rejection cases | 9 |
| Unexpected validation outcomes | 0 |
| Valid cases planned but not executed (dry run) | 0 |
| Validation false rejections of valid cases | 0 |

## Basic Metrics

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | 100.00% | 36 / 36 agent tasks completed |
| Answer / task accuracy | 100.00% | 36 / 36 evaluated outputs correct |
| Tool usage accuracy | 74.36% | 29 / 39 tool selections correct |
| Failure rate | 40.00% | 6 / 15 attempted workflow executions failed |
| Validation rejection accuracy | 100.00% | 9 / 9 invalid/empty cases rejected as expected |

## Performance

| Metric | Value |
|---|---:|
| Total execution time | 1446.12 s |
| Average execution time per executed case | 96.41 s |
| Successful LLM calls | 0 |
| Failed LLM calls | 0 |
| Total LLM calls | 0 |
| Input tokens | N/A |
| Output tokens | N/A |
| Total tokens | N/A |
| LLM API failures | 0 |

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

## Recommendations

- Some executions/API calls failed. Check GROQ_API_KEY and SERPER_API_KEY and inspect the failed case errors. Groq's free tier allows 100 requests/day: RPM pacing (1-2 requests/minute) cannot restore an exhausted daily quota, so wait for reset or run fewer live cases.
- Tool usage accuracy is below 100%: inspect missing expected tools, failed calls, or duplicate/incorrect tool selections in the failed cases.

## Methodology Notes

- No LLM-as-a-judge is used. These basic metrics are deterministic Python checks over expected keyword groups, tool-call records, validation results, and traced LLM/token/time data.
- Accuracy is the percentage of evaluated agent outputs meeting the case keyword threshold with no flagged unsupported terms. Tool usage accuracy compares recorded tool calls against expected tools and per-agent allowed tools.
- Invalid/empty inputs are rejected by preflight validation before any API call. Dry-run and unexecuted cases stay N/A and are never counted as executed results.
- Request pacing is enforced globally around every LLM attempt, CrewAI's built-in 429 retry wrapper and hidden SDK retries are bypassed/disabled, and daily RPD/TPD quota errors fail immediately with an actionable message.
