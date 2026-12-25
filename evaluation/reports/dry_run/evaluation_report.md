# Crew Resume Agent — Evaluation Report

Generated (UTC): `2026-12-25T11:09:24.329577+00:00`

## Scope

- Dataset cases: **24**
- Selected test cases in this run: **24** (workflow executions: **0**, dry-run planned only: **15**)
- Not selected in this run: **0**
- Metrics below cover only workflow executions actually performed in this run. Invalid/empty cases rejected before any API call are counted under validation outcomes, not under task accuracy. Dry-run cases without workflow executions are reported as N/A.

## Execution Counts

| Count | Value |
|---|---:|
| Total dataset test cases | 24 |
| Test cases selected in this run | 24 |
| Workflow executions attempted | 0 |
| Successful executions | 0 |
| Failed executions | 0 |
| Valid cases planned but not executed (dry run) | 15 |
| Validation rejections handled as expected | 9 |
| Expected rejection cases | 9 |
| Unexpected validation outcomes | 0 |
| Validation false rejections of valid cases | 0 |

## Headline Metrics

| Metric | Value | Detail |
|---|---:|---|
| Task completion rate | N/A | 0 / 0 agent tasks completed |
| Answer / task accuracy | N/A | 0 / 0 agent outputs correct |
| Tool usage accuracy | N/A | 0 / 0 evaluated tool selections correct |
| Failure rate | N/A | 0 / 0 attempted workflow executions failed |
| Clarifier check pass rate | N/A | expected question behavior met |
| Validation rejection accuracy | 100.00% | invalid/empty cases rejected with expected message |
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
| Total workflow execution time (executed cases) | N/A |
| Average execution time per executed case | N/A |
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
| Tool calls / failed tool calls | 0 / 0 |

## Tool Usage Details

| Metric | Value |
|---|---:|
| Total tool calls | 0 |
| Failed tool calls | 0 |
| Incorrect tool selections | 0 |
| Unnecessary/duplicate tool calls | 0 |
| Expected tools found | 0 / 0 |
| Expected tool coverage | N/A |
| Tool usage accuracy | N/A |
| Tool output utilization | N/A |

## Failed or Partially Incorrect Cases

No failed or partially incorrect cases in this run.

## Recommendations for Improvement

- This was a dry run: invalid/empty cases were validated, but no valid case was executed, so task accuracy and performance are N/A. Run with `--live` and select at least one valid case to measure them.

## Methodology Notes

- No LLM-as-a-judge was used, so there are no extra judge API calls or costs. Accuracy, relevance, completeness, correctness, clarity, and unsupported-claim checks are deterministic Python heuristics over keyword groups and explicit forbidden terms.
- **Accuracy** is the percentage of expected agent task outputs whose keyword-group coverage meets the case threshold and that contain no unsupported-term matches.
- **Clarity** is a structure/readability heuristic (non-empty, headings/lists, length, sentence length, no placeholder text), not a semantic grammar judgment.
- **Tool output utilization** checks whether an agent's final output shares meaningful content words with the tool output. It is a heuristic, not proof of causality.
- **Invalid/empty inputs** are rejected by preflight validation before any CrewAI/LLM call, saving API quota. They are reported separately from task accuracy.
- **Token usage** is measured from CrewAI's LLM token counter around each `LLM.call` inside the evaluation process. Retries are not exposed separately by CrewAI/provider.
