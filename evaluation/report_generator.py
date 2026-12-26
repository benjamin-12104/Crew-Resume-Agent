"""Build and save the basic deterministic evaluation report.

The report intentionally keeps only core metrics: execution/rejection counts,
task completion, answer accuracy, tool usage accuracy, failure rate, validation
rejection accuracy, execution time, LLM call counts, and token usage. Internal
per-agent checks are still used to compute those metrics and failed-case
reasons, but detailed quality heuristics and breakdowns are not written to
reports.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from .metrics import safe_pct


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


def _aggregate_tools(case_results: Sequence[dict[str, Any]]) -> dict[str, int | None]:
    total_calls = failed_calls = correct = evaluated = 0
    for result in case_results:
        tools = result.get("checks", {}).get("tools") or {}
        if not tools:
            continue
        total_calls += int(tools.get("total_calls", 0))
        failed_calls += int(tools.get("failed_calls", 0))
        correct += int(tools.get("correct_selections", 0))
        evaluated += int(tools.get("evaluated_selections", 0))
    return {
        "total_calls": total_calls,
        "failed_calls": failed_calls,
        "correct_selections": correct,
        "evaluated_selections": evaluated,
        "tool_usage_accuracy": safe_pct(correct, evaluated),
    }


def _aggregate_performance(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    executed = [r for r in case_results if r.get("workflow_executed")]
    times = [float(r.get("execution_time_seconds", 0.0)) for r in executed]

    successful_llm_calls = failed_llm_calls = total_llm_calls = api_failures = 0
    input_tokens = output_tokens = total_tokens = 0
    cases_with_tokens = 0
    for result in executed:
        perf = result.get("performance", {}) or {}
        successful_llm_calls += int(perf.get("successful_llm_calls", 0))
        failed_llm_calls += int(perf.get("failed_llm_calls", 0))
        total_llm_calls += int(perf.get("total_llm_calls", 0))
        api_failures += int(perf.get("api_failures", 0))
        if perf.get("input_tokens") is not None:
            cases_with_tokens += 1
            input_tokens += int(perf.get("input_tokens") or 0)
            output_tokens += int(perf.get("output_tokens") or 0)
            total_tokens += int(perf.get("total_tokens") or 0)

    has_tokens = cases_with_tokens > 0
    return {
        "total_execution_time_seconds": round(sum(times), 4) if times else None,
        "average_execution_time_seconds": round(mean(times), 4) if times else None,
        "successful_llm_calls": successful_llm_calls,
        "failed_llm_calls": failed_llm_calls,
        "total_llm_calls": total_llm_calls,
        "input_tokens": input_tokens if has_tokens else None,
        "output_tokens": output_tokens if has_tokens else None,
        "total_tokens": total_tokens if has_tokens else None,
        "api_failures": api_failures,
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

    if scope["not_selected_cases"] > 0:
        recommendations.append(
            f"Only {scope['selected_test_cases']} of {scope['dataset_total_cases']} dataset "
            "cases were selected in this run. Use `--case-id`, `--category`, or `--limit` "
            "to cover the cases you need before treating metrics as full-dataset results."
        )
    elif scope["selected_test_cases"] == 0:
        recommendations.append("No test cases were selected for evaluation.")

    if scope["planned_not_executed_cases"] > 0 and counts["workflow_executed"] == 0:
        recommendations.append(
            "This was a dry run: invalid/empty cases were validated, but no valid case was "
            "executed, so accuracy/performance are N/A. Run with `--live` and select at "
            "least one valid case to measure them."
        )
    elif counts["workflow_executed"] == 0:
        recommendations.append(
            "No valid live workflow runs were executed. Use `--live` and select at least "
            "one valid test case to measure accuracy and performance."
        )
    if counts["failed_executions"] > 0 or performance["api_failures"] > 0:
        recommendations.append(
            "Some executions/API calls failed. Check GROQ_API_KEY and SERPER_API_KEY and "
            "inspect the failed case errors. Groq's free tier allows 100 requests/day: "
            "RPM pacing (1-2 requests/minute) cannot restore an exhausted daily quota, so "
            "wait for reset or run fewer live cases."
        )
    if counts["unexpected_outcomes"] > 0:
        recommendations.append(
            "Review validation outcomes: an invalid/empty case was not rejected with the "
            "expected message, or a valid case was rejected before execution."
        )
    if metrics["answer_accuracy"] is not None and metrics["answer_accuracy"] < 80:
        recommendations.append(
            "Task answer accuracy is below 80%. Compare missed keyword groups in the failed "
            "cases and tune task prompts where expected facts are consistently missing."
        )
    if metrics["validation_rejection_accuracy"] is not None and counts["validation_false_rejections"] > 0:
        recommendations.append(
            "A valid case was rejected before execution. Verify its required inputs and "
            "API key configuration."
        )
    if metrics["tool_usage_accuracy"] is not None and metrics["tool_usage_accuracy"] < 100:
        recommendations.append(
            "Tool usage accuracy is below 100%: inspect missing expected tools, failed calls, "
            "or duplicate/incorrect tool selections in the failed cases."
        )
    if not recommendations:
        recommendations.append(
            "No major issues were detected in the evaluated cases. Continue expanding "
            "coverage across the full dataset and re-run after prompt or model changes."
        )
    return recommendations


def build_summary(
    case_results: Sequence[dict[str, Any]],
    *,
    dataset_total_cases: int,
    selected_case_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create the basic aggregate summary used by every report format."""
    results = list(case_results)
    counts = _status_counts(results)
    selected_ids = (
        list(selected_case_ids)
        if selected_case_ids is not None
        else [str(result.get("case_id")) for result in results]
    )

    completed_tasks = total_tasks = correct_outputs = evaluated_outputs = 0
    for result in results:
        agents = result.get("checks", {}).get("agents", {}) or {}
        for check in agents.values():
            total_tasks += 1
            evaluated_outputs += 1
            if check.get("task_completed"):
                completed_tasks += 1
            if check.get("accuracy_correct"):
                correct_outputs += 1

    tools = _aggregate_tools(results)
    performance = _aggregate_performance(results)

    expected_rejections = [
        result for result in results if result.get("expected_outcome") == "rejected"
    ]
    validation_rejection_accuracy = (
        safe_pct(
            sum(
                1
                for result in expected_rejections
                if result.get("status") == "rejected_as_expected"
            ),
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
        "validation_rejection_accuracy": validation_rejection_accuracy,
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
        "tool_counts": {
            "total_calls": tools["total_calls"],
            "failed_calls": tools["failed_calls"],
            "correct_selections": tools["correct_selections"],
            "evaluated_selections": tools["evaluated_selections"],
        },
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


def _fmt_seconds(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.2f} s"


def _fmt_tokens(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{int(value):,}"


def _basic_case_record(result: dict[str, Any]) -> dict[str, Any]:
    """Keep only the basic per-case metrics in saved reports."""
    agents = result.get("checks", {}).get("agents", {}) or {}
    tools = result.get("checks", {}).get("tools", {}) or {}
    performance = result.get("performance", {}) or {}
    checked_agents = list(agents.values())
    task_completion_pct = (
        safe_pct(
            sum(1 for check in checked_agents if check.get("task_completed")),
            len(checked_agents),
        )
        if checked_agents
        else None
    )
    return {
        "case_id": result.get("case_id"),
        "name": result.get("name"),
        "category": result.get("category"),
        "expected_outcome": result.get("expected_outcome"),
        "status": result.get("status"),
        "workflow_executed": bool(result.get("workflow_executed")),
        "dry_run": bool(result.get("dry_run")),
        "execution_time_seconds": round(
            float(result.get("execution_time_seconds", 0.0)), 4
        ),
        "task_completion_pct": task_completion_pct,
        "task_accuracy_correct": sum(
            1 for check in checked_agents if check.get("accuracy_correct")
        ),
        "task_accuracy_evaluated": len(checked_agents),
        "tool_usage_accuracy": tools.get("tool_usage_accuracy"),
        "tool_calls": tools.get("total_calls", 0),
        "failed_tool_calls": tools.get("failed_calls", 0),
        "llm_calls_successful": performance.get("successful_llm_calls", 0),
        "llm_calls_failed": performance.get("failed_llm_calls", 0),
        "input_tokens": performance.get("input_tokens"),
        "output_tokens": performance.get("output_tokens"),
        "total_tokens": performance.get("total_tokens"),
        "validation_errors": list(result.get("validation_errors") or []),
        "error": result.get("error"),
        "failed_checks": list(result.get("failed_checks") or []),
    }


def _flatten_case(result: dict[str, Any]) -> dict[str, Any]:
    """Convert one basic case record into a flat CSV row."""
    row = _basic_case_record(result)
    return {
        **row,
        "task_completion_pct": "" if row["task_completion_pct"] is None else row["task_completion_pct"],
        "tool_usage_accuracy": "" if row["tool_usage_accuracy"] is None else row["tool_usage_accuracy"],
        "input_tokens": "" if row["input_tokens"] is None else row["input_tokens"],
        "output_tokens": "" if row["output_tokens"] is None else row["output_tokens"],
        "total_tokens": "" if row["total_tokens"] is None else row["total_tokens"],
        "validation_errors": " | ".join(str(item) for item in row["validation_errors"]),
        "error": row["error"] or "",
        "failed_checks": " | ".join(str(item) for item in row["failed_checks"]),
    }


CSV_FIELDS = [
    "case_id", "name", "category", "expected_outcome", "status",
    "workflow_executed", "dry_run", "execution_time_seconds",
    "task_completion_pct", "task_accuracy_correct", "task_accuracy_evaluated",
    "tool_usage_accuracy", "tool_calls", "failed_tool_calls",
    "llm_calls_successful", "llm_calls_failed", "input_tokens", "output_tokens",
    "total_tokens", "validation_errors", "error", "failed_checks",
]


def _markdown_report(summary: dict[str, Any]) -> str:
    scope = summary["scope"]
    counts = summary["counts"]
    metrics = summary["metrics"]
    task_counts = summary["task_counts"]
    tools = summary["tool_counts"]
    performance = summary["performance"]

    lines: list[str] = []
    lines.append("# Crew Resume Agent — Evaluation Report")
    lines.append("")
    lines.append(f"Generated (UTC): `{summary['generated_at_utc']}`")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(f"- Dataset cases: **{scope['dataset_total_cases']}**")
    lines.append(
        f"- Selected test cases: **{scope['selected_test_cases']}** "
        f"(workflow executions: **{scope['executed_test_cases']}**, "
        f"dry-run planned only: **{scope['planned_not_executed_cases']}**)"
    )
    lines.append(f"- Not selected in this run: **{scope['not_selected_cases']}**")
    if scope["planned_not_executed_cases"] > 0 and counts["workflow_executed"] == 0:
        lines.append(
            "- Mode note: dry run — no valid case executed, so accuracy/performance are N/A."
        )
    lines.append(
        "- Metrics cover only workflow executions actually performed. Preflight rejections "
        "are counted separately and never mixed into task accuracy."
    )
    lines.append("")

    lines.append("## Execution Counts")
    lines.append("")
    lines.append("| Count | Value |")
    lines.append("|---|---:|")
    for label, value in [
        ("Workflow executions attempted", counts["workflow_executed"]),
        ("Successful executions", counts["successful_executions"]),
        ("Failed executions", counts["failed_executions"]),
        ("Validation rejections handled as expected", counts["rejected_as_expected"]),
        ("Expected rejection cases", counts.get("expected_rejections_total", 0)),
        ("Unexpected validation outcomes", counts["unexpected_outcomes"]),
        ("Valid cases planned but not executed (dry run)", counts["planned_not_executed"]),
        ("Validation false rejections of valid cases", counts.get("validation_false_rejections", 0)),
    ]:
        lines.append(f"| {label} | {value} |")
    lines.append("")

    lines.append("## Basic Metrics")
    lines.append("")
    lines.append("| Metric | Value | Detail |")
    lines.append("|---|---:|---|")
    lines.append(
        f"| Task completion rate | {_fmt_pct(metrics['task_completion_rate'])} | "
        f"{task_counts['completed_tasks']} / {task_counts['evaluated_tasks']} agent tasks completed |"
    )
    lines.append(
        f"| Answer / task accuracy | {_fmt_pct(metrics['answer_accuracy'])} | "
        f"{task_counts['correct_task_outputs']} / {task_counts['evaluated_task_outputs']} evaluated outputs correct |"
    )
    lines.append(
        f"| Tool usage accuracy | {_fmt_pct(metrics['tool_usage_accuracy'])} | "
        f"{tools['correct_selections']} / {tools['evaluated_selections']} tool selections correct |"
    )
    lines.append(
        f"| Failure rate | {_fmt_pct(metrics['failure_rate'])} | "
        f"{counts['failed_executions']} / {counts['workflow_executed']} attempted workflow executions failed |"
    )
    lines.append(
        f"| Validation rejection accuracy | {_fmt_pct(metrics['validation_rejection_accuracy'])} | "
        f"{counts['rejected_as_expected']} / {counts.get('expected_rejections_total', 0)} invalid/empty cases rejected as expected |"
    )
    lines.append("")

    lines.append("## Performance")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for label, value in [
        ("Total execution time", _fmt_seconds(performance["total_execution_time_seconds"])),
        ("Average execution time per executed case", _fmt_seconds(performance["average_execution_time_seconds"])),
        ("Successful LLM calls", performance["successful_llm_calls"]),
        ("Failed LLM calls", performance["failed_llm_calls"]),
        ("Total LLM calls", performance["total_llm_calls"]),
        ("Input tokens", _fmt_tokens(performance["input_tokens"])),
        ("Output tokens", _fmt_tokens(performance["output_tokens"])),
        ("Total tokens", _fmt_tokens(performance["total_tokens"])),
        ("LLM API failures", performance["api_failures"]),
    ]:
        lines.append(f"| {label} | {value} |")
    lines.append("")

    lines.append("## Failed or Partially Incorrect Cases")
    lines.append("")
    if summary["failed_cases"]:
        for item in summary["failed_cases"]:
            lines.append(
                f"- **{item['case_id']} — {item['name']}** "
                f"({item['category']}, `{item['status']}`)"
            )
            for reason in item["reasons"]:
                lines.append(f"  - {reason}")
    else:
        lines.append("No failed or partially incorrect cases in this run.")
    lines.append("")

    lines.append("## Recommendations")
    lines.append("")
    for recommendation in summary["recommendations"]:
        lines.append(f"- {recommendation}")
    lines.append("")

    lines.append("## Methodology Notes")
    lines.append("")
    lines.append(
        "- No LLM-as-a-judge is used. These basic metrics are deterministic Python checks "
        "over expected keyword groups, tool-call records, validation results, and traced "
        "LLM/token/time data."
    )
    lines.append(
        "- Accuracy is the percentage of evaluated agent outputs meeting the case keyword "
        "threshold with no flagged unsupported terms. Tool usage accuracy compares recorded "
        "tool calls against expected tools and per-agent allowed tools."
    )
    lines.append(
        "- Invalid/empty inputs are rejected by preflight validation before any API call. "
        "Dry-run and unexecuted cases stay N/A and are never counted as executed results."
    )
    lines.append(
        "- Request pacing is enforced globally around every LLM attempt, CrewAI's "
        "built-in 429 retry wrapper and hidden SDK retries are bypassed/disabled, and "
        "daily RPD/TPD quota errors fail immediately with an actionable message."
    )
    lines.append("")
    return "\n".join(lines)


def write_reports(
    summary: dict[str, Any],
    case_results: Sequence[dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, str]:
    """Write JSON, CSV, and Markdown basic reports; return their paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "evaluation_report.json"
    csv_path = out_dir / "evaluation_report.csv"
    md_path = out_dir / "evaluation_report.md"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "summary": summary,
                "cases": [_basic_case_record(result) for result in case_results],
            },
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
