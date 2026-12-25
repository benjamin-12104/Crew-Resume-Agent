"""Build and save the evaluation report in JSON, CSV, and Markdown."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from .agent_evaluator import aggregate_agents
from .metrics import AGENT_OUTPUT_KEYS, mean_or_none, safe_pct


ROLE_SHORT_NAMES = {
    "Tech Job Researcher": "research",
    "Personal Profiler for Engineers": "profile",
    "Resume Strategist for Engineers": "tailored",
    "Engineering Interview Preparer": "interview",
}


def _status_counts(case_results: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "workflow_executed": 0,
        "successful_executions": 0,
        "failed_executions": 0,
        "rejected_as_expected": 0,
        "unexpected_outcomes": 0,
        "planned_not_executed": 0,
    }
    for result in case_results:
        status = result.get("status")
        executed = bool(result.get("workflow_executed"))
        if executed:
            counts["workflow_executed"] += 1
            if status == "completed":
                counts["successful_executions"] += 1
            else:
                counts["failed_executions"] += 1
        elif status == "rejected_as_expected":
            counts["rejected_as_expected"] += 1
        elif status == "not_executed":
            counts["planned_not_executed"] += 1
        else:
            counts["unexpected_outcomes"] += 1
    return counts


def _aggregate_quality(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    for result in case_results:
        agents = result.get("checks", {}).get("agents", {})
        for check in agents.values():
            checks.append(check)
    if not checks:
        return {
            "relevance": None,
            "completeness": None,
            "correctness": None,
            "clarity": None,
            "overall_quality": None,
            "hallucination_checked_outputs": 0,
            "hallucinating_outputs": 0,
            "hallucination_rate": None,
            "hallucination_terms": [],
        }
    forbidden_checked = [check for check in checks if check.get("forbidden_checked")]
    hallucinating = [
        check for check in forbidden_checked if check.get("hallucination_count", 0) > 0
    ]
    terms = sorted(
        {
            term
            for check in hallucinating
            for term in check.get("hallucination_terms", [])
        }
    )
    return {
        "relevance": mean_or_none(float(c.get("relevance_score", 0.0)) for c in checks),
        "completeness": mean_or_none(float(c.get("completeness_score", 0.0)) for c in checks),
        "correctness": mean_or_none(float(c.get("correctness_score", 0.0)) for c in checks),
        "clarity": mean_or_none(float(c.get("clarity_score", 0.0)) for c in checks),
        "overall_quality": mean_or_none(float(c.get("quality_score", 0.0)) for c in checks),
        "hallucination_checked_outputs": len(forbidden_checked),
        "hallucinating_outputs": len(hallucinating),
        "hallucination_rate": safe_pct(len(hallucinating), len(forbidden_checked)),
        "hallucination_terms": terms,
    }


def _aggregate_tools(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    correct = evaluated = total_calls = failed = incorrect = unnecessary = 0
    expected_found = expected_total = 0
    util_yes = util_checked = 0
    for result in case_results:
        tools = result.get("checks", {}).get("tools") or {}
        if not tools:
            continue
        correct += int(tools.get("correct_selections", 0))
        evaluated += int(tools.get("evaluated_selections", 0))
        total_calls += int(tools.get("total_calls", 0))
        failed += int(tools.get("failed_calls", 0))
        incorrect += int(tools.get("incorrect_calls", 0))
        unnecessary += int(tools.get("unnecessary_or_duplicate_calls", 0))
        expected_found += int(tools.get("expected_tools_found", 0))
        expected_total += int(tools.get("expected_tools_total", 0))
        for call in tools.get("calls", []):
            utilization = call.get("tool_output_utilization") or {}
            if utilization.get("evaluated"):
                util_checked += 1
                if utilization.get("utilized"):
                    util_yes += 1
    return {
        "total_calls": total_calls,
        "failed_calls": failed,
        "incorrect_calls": incorrect,
        "unnecessary_or_duplicate_calls": unnecessary,
        "expected_tools_found": expected_found,
        "expected_tools_total": expected_total,
        "expected_tool_coverage": safe_pct(expected_found, expected_total)
        if expected_total
        else None,
        "correct_selections": correct,
        "evaluated_selections": evaluated,
        "tool_usage_accuracy": safe_pct(correct, evaluated),
        "utilization_checked_calls": util_checked,
        "utilized_calls": util_yes,
        "tool_output_utilization_rate": safe_pct(util_yes, util_checked),
    }


def _aggregate_performance(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    executed = [r for r in case_results if r.get("workflow_executed")]
    times = [float(r.get("execution_time_seconds", 0.0)) for r in executed]

    task_totals: dict[str, float] = {}
    task_counts: dict[str, int] = {}
    for result in executed:
        task_times = result.get("performance", {}).get("task_times", {}) or {}
        for role, info in task_times.items():
            task_totals[role] = round(
                task_totals.get(role, 0.0) + float(info.get("total_seconds", 0.0)), 4
            )
            task_counts[role] = task_counts.get(role, 0) + int(
                info.get("recorded_tasks", 0)
            )
    task_averages = {
        role: round(total / task_counts[role], 4)
        for role, total in task_totals.items()
        if task_counts.get(role)
    }

    successful_llm_calls = failed_llm_calls = total_llm_calls = 0
    token_missing_calls = 0
    input_tokens = output_tokens = total_tokens = 0
    cases_with_tokens = 0
    token_complete_flags: list[bool] = []
    api_failures = 0
    tool_calls = failed_tool_calls = 0

    for result in executed:
        perf = result.get("performance", {}) or {}
        successful_llm_calls += int(perf.get("successful_llm_calls", 0))
        failed_llm_calls += int(perf.get("failed_llm_calls", 0))
        total_llm_calls += int(perf.get("total_llm_calls", 0))
        token_missing_calls += int(perf.get("token_usage_missing_calls", 0))
        api_failures += int(perf.get("api_failures", 0))
        tool_calls += int(perf.get("tool_calls", 0))
        failed_tool_calls += int(perf.get("failed_tool_calls", 0))
        token_complete_flags.append(bool(perf.get("token_usage_complete")))
        if perf.get("input_tokens") is not None:
            cases_with_tokens += 1
            input_tokens += int(perf.get("input_tokens") or 0)
            output_tokens += int(perf.get("output_tokens") or 0)
            total_tokens += int(perf.get("total_tokens") or 0)

    has_tokens = cases_with_tokens > 0
    return {
        "total_execution_time_seconds": round(sum(times), 4) if times else None,
        "average_execution_time_seconds": round(mean(times), 4) if times else None,
        "task_time_totals_seconds": task_totals,
        "task_time_averages_seconds": task_averages,
        "successful_llm_calls": successful_llm_calls,
        "failed_llm_calls": failed_llm_calls,
        "total_llm_calls": total_llm_calls,
        "input_tokens": input_tokens if has_tokens else None,
        "output_tokens": output_tokens if has_tokens else None,
        "total_tokens": total_tokens if has_tokens else None,
        "cases_with_token_usage": cases_with_tokens,
        "token_usage_missing_calls": token_missing_calls,
        "token_usage_complete": bool(executed)
        and bool(token_complete_flags)
        and all(token_complete_flags),
        "api_failures": api_failures,
        "retries": None,
        "retries_note": "Not exposed as a separate count by CrewAI/provider; surfaced API failures are reported above.",
        "tool_calls": tool_calls,
        "failed_tool_calls": failed_tool_calls,
    }


def _collect_failed_cases(case_results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    failed: list[dict[str, Any]] = []
    for result in case_results:
        status = result.get("status")
        reasons = list(result.get("failed_checks") or [])
        if result.get("error") and result.get("error") not in reasons:
            reasons.insert(0, str(result["error"]))
        if status == "completed" and not reasons:
            continue
        if status in ("rejected_as_expected", "not_executed") and not reasons:
            continue
        if not reasons:
            reasons = [f"status: {status}"]
        failed.append(
            {
                "case_id": result.get("case_id"),
                "name": result.get("name"),
                "category": result.get("category"),
                "status": status,
                "workflow_executed": bool(result.get("workflow_executed")),
                "reasons": reasons,
            }
        )
    return failed


def _build_recommendations(summary: dict[str, Any]) -> list[str]:
    recommendations: list[str] = []
    scope = summary["scope"]
    counts = summary["counts"]
    metrics = summary["metrics"]
    performance = summary["performance"]
    agents = summary["agents"]
    quality = metrics["output_quality"]

    if scope["not_selected_cases"] > 0:
        recommendations.append(
            f"Only {scope['selected_test_cases']} of {scope['dataset_total_cases']} dataset "
            "cases were evaluated in this run. Run the remaining cases (for example with "
            "`--case-id` or `--limit`) before treating the metrics as full-dataset results."
        )
    elif scope["selected_test_cases"] == 0:
        recommendations.append("No test cases were selected for evaluation.")

    if scope["planned_not_executed_cases"] > 0 and counts["workflow_executed"] == 0:
        recommendations.append(
            "This was a dry run: invalid/empty cases were validated, but no valid case was "
            "executed, so task accuracy and performance are N/A. Run with `--live` and select "
            "at least one valid case to measure them."
        )
    elif counts["workflow_executed"] == 0:
        recommendations.append(
            "No valid live workflow runs were executed. Use `--live` and select at least one "
            "valid test case to measure task accuracy and performance."
        )
    if counts["failed_executions"] > 0 or performance["api_failures"] > 0:
        recommendations.append(
            "Some executions/API calls failed. Check GROQ_API_KEY and SERPER_API_KEY, inspect "
            "the failed case errors, and respect Groq free-tier limits (10 req/min, 100 req/day, "
            "8K tokens/min, 200K tokens/day)."
        )
    if counts["unexpected_outcomes"] > 0:
        recommendations.append(
            "Review validation outcomes: an invalid/empty case was not rejected with the "
            "expected message, or a valid case was rejected before execution."
        )
    if metrics["answer_accuracy"] is not None and metrics["answer_accuracy"] < 80:
        recommendations.append(
            "Task answer accuracy is below 80%. Compare missed keyword groups in the failed "
            "cases and tune task prompts or add few-shot examples where expected facts are "
            "consistently missing."
        )
    low_agents = [
        f"{role} ({info['output_accuracy']:.1f}%)"
        for role, info in agents.items()
        if info.get("output_accuracy") is not None and info["output_accuracy"] < 80
    ]
    if low_agents:
        recommendations.append(
            "Agents below 80% output accuracy: " + ", ".join(low_agents) + ". Review their "
            "expected keywords and outputs case by case."
        )
    if quality["hallucination_rate"] is not None and quality["hallucination_rate"] > 0:
        terms = ", ".join(quality["hallucination_terms"]) or "unsupported terms"
        recommendations.append(
            f"Possible unsupported claims were detected ({terms}). Keep strong no-invention "
            "instructions and consider adding a post-generation verification/guardrail step."
        )
    if metrics["clarifier_pass_rate"] is not None and metrics["clarifier_pass_rate"] < 80:
        recommendations.append(
            "The follow-up question step did not meet its expected behavior in some cases. "
            "Review CLARIFICATION_PROMPT and the missing-information cases."
        )
    if metrics["tool_usage_accuracy"] is not None and metrics["tool_usage_accuracy"] < 100:
        recommendations.append(
            "Tool selection was not fully correct: verify agents are calling expected tools, "
            "check failed tool calls, and remove redundant calls."
        )
    if (
        metrics["tool_output_utilization_rate"] is not None
        and metrics["tool_output_utilization_rate"] < 80
    ):
        recommendations.append(
            "Tool output utilization is below 80% by the keyword-overlap heuristic. Check whether "
            "agents are using scraped/PDF tool results in their final outputs."
        )
    if quality["clarity"] is not None and quality["clarity"] < 75:
        recommendations.append(
            "Clarity scores are below 75. Ask agents for structured Markdown with headings and "
            "concise sentences."
        )
    if not recommendations:
        recommendations.append(
            "No major issues were detected in the evaluated cases. Continue expanding coverage "
            "across the full dataset and re-run after prompt or model changes."
        )
    return recommendations


def build_summary(
    case_results: Sequence[dict[str, Any]],
    *,
    dataset_total_cases: int,
    selected_case_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create the aggregate summary used by every report format."""
    results = list(case_results)
    counts = _status_counts(results)
    selected_ids = list(selected_case_ids) if selected_case_ids is not None else [
        str(result.get("case_id")) for result in results
    ]

    completed_tasks = 0
    total_tasks = 0
    correct_outputs = 0
    evaluated_outputs = 0
    for result in results:
        agents = result.get("checks", {}).get("agents", {}) or {}
        for check in agents.values():
            total_tasks += 1
            evaluated_outputs += 1
            if check.get("task_completed"):
                completed_tasks += 1
            if check.get("accuracy_correct"):
                correct_outputs += 1

    quality = _aggregate_quality(results)
    tools = _aggregate_tools(results)
    performance = _aggregate_performance(results)

    clarifier_results = [
        result["checks"]["clarifier"]
        for result in results
        if isinstance(result.get("checks", {}).get("clarifier"), dict)
    ]
    clarifier_pass_rate = (
        safe_pct(sum(1 for item in clarifier_results if item.get("passed")), len(clarifier_results))
        if clarifier_results
        else None
    )

    expected_rejections = [
        result for result in results if result.get("expected_outcome") == "rejected"
    ]
    validation_rejection_accuracy = (
        safe_pct(
            sum(1 for result in expected_rejections if result.get("status") == "rejected_as_expected"),
            len(expected_rejections),
        )
        if expected_rejections
        else None
    )
    validation_false_rejections = sum(
        1
        for result in results
        if result.get("expected_outcome") == "success"
        and result.get("validation_errors")
    )

    executed_test_cases = sum(1 for result in results if result.get("workflow_executed"))
    scope = {
        "dataset_total_cases": dataset_total_cases,
        "selected_test_cases": len(results),
        "executed_test_cases": executed_test_cases,
        "planned_not_executed_cases": counts["planned_not_executed"],
        "not_selected_cases": max(0, dataset_total_cases - len(results)),
        "selected_case_ids": selected_ids,
    }
    counts["validation_rejected_cases"] = counts["rejected_as_expected"]
    counts["expected_rejections_total"] = len(expected_rejections)
    counts["validation_false_rejections"] = validation_false_rejections

    metrics = {
        "task_completion_rate": safe_pct(completed_tasks, total_tasks),
        "answer_accuracy": safe_pct(correct_outputs, evaluated_outputs),
        "tool_usage_accuracy": tools["tool_usage_accuracy"],
        "failure_rate": safe_pct(counts["failed_executions"], counts["workflow_executed"]),
        "clarifier_pass_rate": clarifier_pass_rate,
        "validation_rejection_accuracy": validation_rejection_accuracy,
        "tool_output_utilization_rate": tools["tool_output_utilization_rate"],
        "output_quality": quality,
    }

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": scope,
        "counts": counts,
        "metrics": metrics,
        "task_counts": {
            "completed_tasks": completed_tasks,
            "evaluated_tasks": total_tasks,
            "correct_task_outputs": correct_outputs,
            "evaluated_task_outputs": evaluated_outputs,
        },
        "tool_counts": tools,
        "agents": aggregate_agents(results),
        "performance": performance,
        "failed_cases": _collect_failed_cases(results),
    }
    summary["recommendations"] = _build_recommendations(summary)
    return summary


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def _fmt_pct(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.2f}%"


def _fmt_num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def _fmt_seconds(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.2f} s"


def _fmt_tokens(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{int(value):,}"


def _flatten_case(result: dict[str, Any]) -> dict[str, Any]:
    agents = result.get("checks", {}).get("agents", {}) or {}
    tools = result.get("checks", {}).get("tools", {}) or {}
    clarifier = result.get("checks", {}).get("clarifier") or {}
    performance = result.get("performance", {}) or {}

    def agent_value(role: str, key: str) -> Any:
        return (agents.get(role) or {}).get(key)

    checked_agents = list(agents.values())
    task_completion_pct = (
        safe_pct(
            sum(1 for check in checked_agents if check.get("task_completed")),
            len(checked_agents),
        )
        if checked_agents
        else None
    )
    relevance_avg = mean_or_none(float(c.get("relevance_score", 0.0)) for c in checked_agents)
    completeness_avg = mean_or_none(
        float(c.get("completeness_score", 0.0)) for c in checked_agents
    )
    correctness_avg = mean_or_none(
        float(c.get("correctness_score", 0.0)) for c in checked_agents
    )
    clarity_avg = mean_or_none(float(c.get("clarity_score", 0.0)) for c in checked_agents)
    quality_avg = mean_or_none(float(c.get("quality_score", 0.0)) for c in checked_agents)
    hallucination_terms: list[str] = []
    hallucination_hits = 0
    for check in checked_agents:
        hallucination_hits += int(check.get("hallucination_count", 0))
        for term in check.get("hallucination_terms", []):
            if term not in hallucination_terms:
                hallucination_terms.append(term)

    row: dict[str, Any] = {
        "case_id": result.get("case_id"),
        "name": result.get("name"),
        "category": result.get("category"),
        "expected_outcome": result.get("expected_outcome"),
        "status": result.get("status"),
        "workflow_executed": result.get("workflow_executed"),
        "execution_time_seconds": round(float(result.get("execution_time_seconds", 0.0)), 4),
        "task_completion_pct": "" if task_completion_pct is None else task_completion_pct,
        "task_accuracy_correct": sum(
            1 for check in checked_agents if check.get("accuracy_correct")
        ),
        "task_accuracy_evaluated": len(checked_agents),
    }
    for role, short in ROLE_SHORT_NAMES.items():
        row[f"{short}_completed"] = agent_value(role, "task_completed")
        row[f"{short}_accuracy"] = agent_value(role, "accuracy_correct")
        row[f"{short}_relevance"] = agent_value(role, "relevance_score")
        row[f"{short}_completeness"] = agent_value(role, "completeness_score")
        row[f"{short}_correctness"] = agent_value(role, "correctness_score")
        row[f"{short}_clarity"] = agent_value(role, "clarity_score")
        row[f"{short}_quality"] = agent_value(role, "quality_score")
        row[f"{short}_tool_usage_accuracy"] = agent_value(role, "tool_usage_accuracy")

    row.update(
        {
            "output_relevance_avg": relevance_avg,
            "output_completeness_avg": completeness_avg,
            "output_correctness_avg": correctness_avg,
            "output_clarity_avg": clarity_avg,
            "output_quality_avg": quality_avg,
            "hallucination_hits": hallucination_hits,
            "hallucination_terms": ", ".join(hallucination_terms),
            "clarifier_should_ask": clarifier.get("should_ask"),
            "clarifier_asked": clarifier.get("asked"),
            "clarifier_passed": clarifier.get("passed"),
            "clarifier_topic_coverage": clarifier.get("topic_coverage"),
            "tool_usage_accuracy": tools.get("tool_usage_accuracy"),
            "expected_tool_coverage": tools.get("expected_tool_coverage"),
            "tool_output_utilization_rate": tools.get("tool_output_utilization_rate"),
            "tool_calls": tools.get("total_calls", 0),
            "failed_tool_calls": tools.get("failed_calls", 0),
            "unnecessary_or_duplicate_tool_calls": tools.get(
                "unnecessary_or_duplicate_calls", 0
            ),
            "llm_calls_successful": performance.get("successful_llm_calls", 0),
            "llm_calls_failed": performance.get("failed_llm_calls", 0),
            "input_tokens": "" if performance.get("input_tokens") is None else performance.get("input_tokens"),
            "output_tokens": "" if performance.get("output_tokens") is None else performance.get("output_tokens"),
            "total_tokens": "" if performance.get("total_tokens") is None else performance.get("total_tokens"),
            "validation_errors": " | ".join(result.get("validation_errors") or []),
            "error": result.get("error") or "",
            "failed_checks": " | ".join(result.get("failed_checks") or []),
        }
    )
    return row


CSV_FIELDS = [
    "case_id", "name", "category", "expected_outcome", "status", "workflow_executed",
    "execution_time_seconds", "task_completion_pct", "task_accuracy_correct",
    "task_accuracy_evaluated",
    "research_completed", "research_accuracy", "research_relevance",
    "profile_completed", "profile_accuracy", "profile_relevance",
    "tailored_completed", "tailored_accuracy", "tailored_relevance", "tailored_clarity",
    "interview_completed", "interview_accuracy", "interview_relevance", "interview_clarity",
    "output_relevance_avg", "output_completeness_avg", "output_correctness_avg",
    "output_clarity_avg", "output_quality_avg", "hallucination_hits", "hallucination_terms",
    "clarifier_should_ask", "clarifier_asked", "clarifier_passed", "clarifier_topic_coverage",
    "tool_usage_accuracy", "expected_tool_coverage", "tool_output_utilization_rate",
    "tool_calls", "failed_tool_calls", "unnecessary_or_duplicate_tool_calls",
    "llm_calls_successful", "llm_calls_failed", "input_tokens", "output_tokens",
    "total_tokens", "validation_errors", "error", "failed_checks",
    # Per-agent keys added by the role loop (kept here for a stable column order).
    "research_completeness", "research_correctness", "research_clarity", "research_quality",
    "research_tool_usage_accuracy", "profile_completeness", "profile_correctness",
    "profile_clarity", "profile_quality", "profile_tool_usage_accuracy",
    "tailored_completeness", "tailored_correctness", "tailored_quality",
    "tailored_tool_usage_accuracy", "interview_completeness", "interview_correctness",
    "interview_quality", "interview_tool_usage_accuracy",
]


def _markdown_report(summary: dict[str, Any]) -> str:
    scope = summary["scope"]
    counts = summary["counts"]
    metrics = summary["metrics"]
    quality = metrics["output_quality"]
    performance = summary["performance"]
    tools = summary["tool_counts"]

    lines: list[str] = []
    lines.append("# Crew Resume Agent — Evaluation Report")
    lines.append("")
    lines.append(f"Generated (UTC): `{summary['generated_at_utc']}`")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(
        f"- Dataset cases: **{scope['dataset_total_cases']}**"
    )
    lines.append(
        f"- Selected test cases in this run: **{scope['selected_test_cases']}** "
        f"(workflow executions: **{scope['executed_test_cases']}**, "
        f"dry-run planned only: **{scope['planned_not_executed_cases']}**)"
    )
    lines.append(f"- Not selected in this run: **{scope['not_selected_cases']}**")
    lines.append(
        "- Metrics below cover only workflow executions actually performed in this run. "
        "Invalid/empty cases rejected before any API call are counted under validation outcomes, "
        "not under task accuracy. Dry-run cases without workflow executions are reported as N/A."
    )
    lines.append("")

    lines.append("## Execution Counts")
    lines.append("")
    lines.append("| Count | Value |")
    lines.append("|---|---:|")
    rows = [
        ("Total dataset test cases", scope["dataset_total_cases"]),
        ("Test cases selected in this run", scope["selected_test_cases"]),
        ("Workflow executions attempted", counts["workflow_executed"]),
        ("Successful executions", counts["successful_executions"]),
        ("Failed executions", counts["failed_executions"]),
        ("Valid cases planned but not executed (dry run)", counts["planned_not_executed"]),
        ("Validation rejections handled as expected", counts["rejected_as_expected"]),
        ("Expected rejection cases", counts.get("expected_rejections_total", 0)),
        ("Unexpected validation outcomes", counts["unexpected_outcomes"]),
        ("Validation false rejections of valid cases", counts["validation_false_rejections"]),
    ]
    for label, value in rows:
        lines.append(f"| {label} | {value} |")
    lines.append("")

    lines.append("## Headline Metrics")
    lines.append("")
    lines.append("| Metric | Value | Detail |")
    lines.append("|---|---:|---|")
    task_counts = summary["task_counts"]
    lines.append(
        f"| Task completion rate | {_fmt_pct(metrics['task_completion_rate'])} | "
        f"{task_counts['completed_tasks']} / {task_counts['evaluated_tasks']} agent tasks completed |"
    )
    lines.append(
        f"| Answer / task accuracy | {_fmt_pct(metrics['answer_accuracy'])} | "
        f"{task_counts['correct_task_outputs']} / {task_counts['evaluated_task_outputs']} agent outputs correct |"
    )
    lines.append(
        f"| Tool usage accuracy | {_fmt_pct(metrics['tool_usage_accuracy'])} | "
        f"{tools['correct_selections']} / {tools['evaluated_selections']} evaluated tool selections correct |"
    )
    lines.append(
        f"| Failure rate | {_fmt_pct(metrics['failure_rate'])} | "
        f"{counts['failed_executions']} / {counts['workflow_executed']} attempted workflow executions failed |"
    )
    lines.append(
        f"| Clarifier check pass rate | {_fmt_pct(metrics['clarifier_pass_rate'])} | "
        "expected question behavior met |"
    )
    lines.append(
        f"| Validation rejection accuracy | {_fmt_pct(metrics['validation_rejection_accuracy'])} | "
        "invalid/empty cases rejected with expected message |"
    )
    lines.append(
        f"| Tool output utilization | {_fmt_pct(metrics['tool_output_utilization_rate'])} | "
        f"{tools['utilized_calls']} / {tools['utilization_checked_calls']} calls passed keyword-overlap heuristic |"
    )
    lines.append("")

    lines.append("## Output Quality (Deterministic Heuristics)")
    lines.append("")
    lines.append("| Component | Score |")
    lines.append("|---|---:|")
    lines.append(f"| Relevance | {_fmt_num(quality['relevance'])} / 100 |")
    lines.append(f"| Completeness | {_fmt_num(quality['completeness'])} / 100 |")
    lines.append(f"| Correctness | {_fmt_num(quality['correctness'])} / 100 |")
    lines.append(f"| Clarity | {_fmt_num(quality['clarity'])} / 100 |")
    lines.append(f"| Overall quality | {_fmt_num(quality['overall_quality'])} / 100 |")
    lines.append(
        f"| Unsupported-claim rate | {_fmt_pct(quality['hallucination_rate'])} "
        f"({quality['hallucinating_outputs']} / {quality['hallucination_checked_outputs']} checked outputs) |"
    )
    if quality["hallucination_terms"]:
        lines.append(f"| Flagged terms | {', '.join(quality['hallucination_terms'])} |")
    lines.append("")

    lines.append("## Individual Agent Performance")
    lines.append("")
    lines.append(
        "| Agent | Cases | Task completion | Output accuracy | Relevance | Completeness | "
        "Correctness | Clarity | Quality | Tool usage | Avg task time | Overall heuristic |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for role, info in summary["agents"].items():
        lines.append(
            f"| {role} | {info['cases_evaluated']} | {_fmt_pct(info['task_completion_rate'])} | "
            f"{_fmt_pct(info['output_accuracy'])} | {_fmt_num(info['average_relevance'])} | "
            f"{_fmt_num(info['average_completeness'])} | {_fmt_num(info['average_correctness'])} | "
            f"{_fmt_num(info['average_clarity'])} | {_fmt_num(info['average_quality_score'])} | "
            f"{_fmt_pct(info['tool_usage_accuracy'])} | {_fmt_seconds(info['average_task_duration_seconds'])} | "
            f"{_fmt_num(info['overall_score'])} / 100 |"
        )
    lines.append("")

    lines.append("## Execution Performance")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    perf_rows = [
        ("Total workflow execution time (executed cases)", _fmt_seconds(performance["total_execution_time_seconds"])),
        ("Average execution time per executed case", _fmt_seconds(performance["average_execution_time_seconds"])),
        ("Successful LLM calls", performance["successful_llm_calls"]),
        ("Failed LLM calls", performance["failed_llm_calls"]),
        ("Total LLM calls", performance["total_llm_calls"]),
        ("Input tokens", _fmt_tokens(performance["input_tokens"])),
        ("Output tokens", _fmt_tokens(performance["output_tokens"])),
        ("Total tokens", _fmt_tokens(performance["total_tokens"])),
        ("Cases with token usage", performance["cases_with_token_usage"]),
        ("Successful LLM calls missing token usage", performance["token_usage_missing_calls"]),
        ("Token usage complete", performance["token_usage_complete"]),
        ("LLM API failures", performance["api_failures"]),
        ("Retries", "N/A (not separately exposed)"),
        ("Tool calls / failed tool calls", f"{performance['tool_calls']} / {performance['failed_tool_calls']}"),
    ]
    for label, value in perf_rows:
        lines.append(f"| {label} | {value} |")
    lines.append("")
    if performance["task_time_totals_seconds"]:
        lines.append("### Task execution time by agent")
        lines.append("")
        lines.append("| Agent | Total task time | Average task time |")
        lines.append("|---|---:|---:|")
        for role, total in performance["task_time_totals_seconds"].items():
            avg = performance["task_time_averages_seconds"].get(role)
            lines.append(f"| {role} | {_fmt_seconds(total)} | {_fmt_seconds(avg)} |")
        lines.append("")

    lines.append("## Tool Usage Details")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for label, value in [
        ("Total tool calls", tools["total_calls"]),
        ("Failed tool calls", tools["failed_calls"]),
        ("Incorrect tool selections", tools["incorrect_calls"]),
        ("Unnecessary/duplicate tool calls", tools["unnecessary_or_duplicate_calls"]),
        ("Expected tools found", f"{tools['expected_tools_found']} / {tools['expected_tools_total']}"),
        ("Expected tool coverage", _fmt_pct(tools["expected_tool_coverage"])),
        ("Tool usage accuracy", _fmt_pct(tools["tool_usage_accuracy"])),
        ("Tool output utilization", _fmt_pct(tools["tool_output_utilization_rate"])),
    ]:
        lines.append(f"| {label} | {value} |")
    lines.append("")

    lines.append("## Failed or Partially Incorrect Cases")
    lines.append("")
    if summary["failed_cases"]:
        for item in summary["failed_cases"]:
            title = f"**{item['case_id']} — {item['name']}** ({item['category']}, `{item['status']}`)"
            lines.append(f"- {title}")
            for reason in item["reasons"]:
                lines.append(f"  - {reason}")
    else:
        lines.append("No failed or partially incorrect cases in this run.")
    lines.append("")

    lines.append("## Recommendations for Improvement")
    lines.append("")
    for recommendation in summary["recommendations"]:
        lines.append(f"- {recommendation}")
    lines.append("")

    lines.append("## Methodology Notes")
    lines.append("")
    lines.append(
        "- No LLM-as-a-judge was used, so there are no extra judge API calls or costs. "
        "Accuracy, relevance, completeness, correctness, clarity, and unsupported-claim checks "
        "are deterministic Python heuristics over keyword groups and explicit forbidden terms."
    )
    lines.append(
        "- **Accuracy** is the percentage of expected agent task outputs whose keyword-group "
        "coverage meets the case threshold and that contain no unsupported-term matches."
    )
    lines.append(
        "- **Clarity** is a structure/readability heuristic (non-empty, headings/lists, length, "
        "sentence length, no placeholder text), not a semantic grammar judgment."
    )
    lines.append(
        "- **Tool output utilization** checks whether an agent's final output shares meaningful "
        "content words with the tool output. It is a heuristic, not proof of causality."
    )
    lines.append(
        "- **Invalid/empty inputs** are rejected by preflight validation before any CrewAI/LLM "
        "call, saving API quota. They are reported separately from task accuracy."
    )
    lines.append(
        "- **Token usage** is measured from CrewAI's LLM token counter around each "
        "concrete provider `call` inside the evaluation process. Retries are not "
        "exposed separately by CrewAI/provider."
    )
    lines.append("")
    return "\n".join(lines)


def write_reports(
    summary: dict[str, Any],
    case_results: Sequence[dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, str]:
    """Write JSON, CSV, and Markdown reports; return their paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "evaluation_report.json"
    csv_path = out_dir / "evaluation_report.csv"
    md_path = out_dir / "evaluation_report.md"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {"summary": summary, "cases": list(case_results)},
            handle,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for result in case_results:
            row = _flatten_case(result)
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})

    md_path.write_text(_markdown_report(summary), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}
