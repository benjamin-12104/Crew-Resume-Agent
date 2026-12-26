# Crew Resume Agent — Evaluation Report

Generated (UTC): `2026-12-25T11:19:05.314117+00:00`

## Scope

- Dataset cases: **24**
- Selected test cases: **1** (workflow executions: **1**, dry-run planned only: **0**)
- Not selected in this run: **23**
- Metrics cover only workflow executions actually performed. Preflight rejections are counted separately and never mixed into task accuracy.

## Execution Counts

| Count | Value |
|---|---:|
| Workflow executions attempted | 1 |
| Successful executions | 0 |
| Failed executions | 1 |
| Validation rejections handled as expected | 0 |
| Expected rejection cases | 0 |
| Unexpected validation outcomes | 0 |
| Valid cases planned but not executed (dry run) | 0 |
| Validation false rejections of valid cases | 0 |

## Basic Metrics

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | N/A | 0 / 0 agent tasks completed |
| Answer / task accuracy | N/A | 0 / 0 evaluated outputs correct |
| Tool usage accuracy | 50.00% | 1 / 2 tool selections correct |
| Failure rate | 100.00% | 1 / 1 attempted workflow executions failed |
| Validation rejection accuracy | N/A | 0 / 0 invalid/empty cases rejected as expected |

## Performance

| Metric | Value |
|---|---:|
| Total execution time | 78.81 s |
| Average execution time per executed case | 78.81 s |
| Successful LLM calls | 1 |
| Failed LLM calls | 3 |
| Total LLM calls | 4 |
| Input tokens | 373 |
| Output tokens | 47 |
| Total tokens | 420 |
| LLM API failures | 3 |

## Failed or Partially Incorrect Cases

- **N01 — Full-stack engineer matches commerce platform role** (normal, `failed`)
  - RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m6zahh3kew1aeax0m4yb9kjk` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'requests', 'code': 'rate_limit_exceeded'}}
  - Missing expected tool: Personal Profiler for Engineers -> read_resume
  - Clarifier check failed: expected the AI to ask follow-up questions, but none were asked

## Recommendations

- Only 1 of 24 dataset cases were selected in this run. Use `--case-id`, `--category`, or `--limit` to cover the cases you need before treating metrics as full-dataset results.
- Some executions/API calls failed. Check GROQ_API_KEY and SERPER_API_KEY and inspect the failed case errors. Groq's free tier allows 100 requests/day: RPM pacing (1-2 requests/minute) cannot restore an exhausted daily quota, so wait for reset or run fewer live cases.
- Tool usage accuracy is below 100%: inspect missing expected tools, failed calls, or duplicate/incorrect tool selections in the failed cases.

## Methodology Notes

- No LLM-as-a-judge is used. These basic metrics are deterministic Python checks over expected keyword groups, tool-call records, validation results, and traced LLM/token/time data.
- Accuracy is the percentage of evaluated agent outputs meeting the case keyword threshold with no flagged unsupported terms. Tool usage accuracy compares recorded tool calls against expected tools and per-agent allowed tools.
- Invalid/empty inputs are rejected by preflight validation before any API call. Dry-run and unexecuted cases stay N/A and are never counted as executed results.
- Request pacing is enforced globally around every LLM attempt, CrewAI's built-in 429 retry wrapper and hidden SDK retries are bypassed/disabled, and daily RPD/TPD quota errors fail immediately with an actionable message.
