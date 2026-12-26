# Crew Resume Agent — Evaluation Report

Generated (UTC): `2026-12-26T03:58:29.201015+00:00`

## Scope

- Dataset cases: **24**
- Selected test cases: **24** (workflow executions: **0**, dry-run planned only: **15**)
- Not selected in this run: **0**
- Mode note: dry run — no valid case executed, so accuracy/performance are N/A.
- Metrics cover only workflow executions actually performed. Preflight rejections are counted separately and never mixed into task accuracy.

## Execution Counts

| Count | Value |
|---|---:|
| Workflow executions attempted | 0 |
| Successful executions | 0 |
| Failed executions | 0 |
| Validation rejections handled as expected | 9 |
| Expected rejection cases | 9 |
| Unexpected validation outcomes | 0 |
| Valid cases planned but not executed (dry run) | 15 |
| Validation false rejections of valid cases | 0 |

## Basic Metrics

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | N/A | 0 / 0 agent tasks completed |
| Answer / task accuracy | N/A | 0 / 0 evaluated outputs correct |
| Tool usage accuracy | N/A | 0 / 0 tool selections correct |
| Failure rate | N/A | 0 / 0 attempted workflow executions failed |
| Validation rejection accuracy | 100.00% | 9 / 9 invalid/empty cases rejected as expected |

## Performance

| Metric | Value |
|---|---:|
| Total execution time | N/A |
| Average execution time per executed case | N/A |
| Successful LLM calls | 0 |
| Failed LLM calls | 0 |
| Total LLM calls | 0 |
| Input tokens | N/A |
| Output tokens | N/A |
| Total tokens | N/A |
| LLM API failures | 0 |

## Failed or Partially Incorrect Cases

No failed or partially incorrect cases in this run.

## Recommendations

- This was a dry run: invalid/empty cases were validated, but no valid case was executed, so accuracy/performance are N/A. Run with `--live` and select at least one valid case to measure them.

## Methodology Notes

- No LLM-as-a-judge is used. These basic metrics are deterministic Python checks over expected keyword groups, tool-call records, validation results, and traced LLM/token/time data.
- Accuracy is the percentage of evaluated agent outputs meeting the case keyword threshold with no flagged unsupported terms. Tool usage accuracy compares recorded tool calls against expected tools and per-agent allowed tools.
- Invalid/empty inputs are rejected by preflight validation before any API call. Dry-run and unexecuted cases stay N/A and are never counted as executed results.
- Request pacing is enforced globally around every LLM attempt, CrewAI's built-in 429 retry wrapper and hidden SDK retries are bypassed/disabled, and daily RPD/TPD quota errors fail immediately with an actionable message.
