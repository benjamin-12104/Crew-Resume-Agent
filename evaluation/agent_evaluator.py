"""Individual agent evaluation and aggregation.

Each of the four existing agents is scored on:
- task completion,
- output accuracy (deterministic keyword-group coverage),
- relevance, completeness, correctness, clarity, and overall output quality,
- tool usage where tools were expected or used.
"""

from __future__ import annotations

from typing import Any, Sequence

from .metrics import (
    AGENT_OUTPUT_KEYS,
    DEFAULT_ACCURACY_THRESHOLD,
    ROLE_EXPECTED_KEYS,
    match_keyword_groups,
    mean_or_none,
    safe_pct,
    score_output,
)


def evaluate_agent_outputs(
    case: dict[str, Any],
    outputs_by_role: dict[str, str],
    tool_eval: dict[str, Any] | None,
    trace_tasks: Sequence[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Evaluate all four agents for one executed valid test case."""
    expected = case.get("expected", {}) or {}
    criteria = case.get("evaluation_criteria", {}) or {}
    threshold = float(criteria.get("accuracy_threshold", DEFAULT_ACCURACY_THRESHOLD))
    tasks = list(trace_tasks or [])
    tool_per_agent = (tool_eval or {}).get("per_agent", {})

    agents: dict[str, dict[str, Any]] = {}
    for role, output_key in AGENT_OUTPUT_KEYS.items():
        text = str(outputs_by_role.get(role, "") or "")
        keyword_groups = expected.get(ROLE_EXPECTED_KEYS[role], []) or []

        required_elements = None
        forbidden_terms: list[str] = []
        if role == "Resume Strategist for Engineers":
            required_elements = expected.get("resume_sections", []) or None
            forbidden_terms = expected.get("forbidden_resume_terms", []) or []
        else:
            extra_key = ROLE_EXPECTED_KEYS[role].replace("_keywords", "_forbidden_terms")
            forbidden_terms = expected.get(extra_key, []) or []

        score = score_output(
            text,
            keyword_groups,
            required_elements=required_elements,
            forbidden_terms=forbidden_terms,
            threshold=threshold,
        )

        role_tasks = [task for task in tasks if task.get("agent_role") == role]
        task_failed = any(not task.get("success") for task in role_tasks)
        task_completed = bool(text.strip()) and not task_failed

        durations = [
            float(task["duration_seconds"])
            for task in role_tasks
            if isinstance(task.get("duration_seconds"), (int, float))
        ]
        task_duration = round(sum(durations), 4) if durations else None

        tool_info = tool_per_agent.get(role, {}) or {}
        tool_usage_accuracy = tool_info.get("tool_usage_accuracy")
        accuracy_score = 100.0 if score["accuracy_correct"] else 0.0
        completion_score = 100.0 if task_completed else 0.0

        overall_components = [
            completion_score,
            accuracy_score,
            score["relevance_score"],
            score["quality_score"],
        ]
        if tool_usage_accuracy is not None:
            overall_components.append(float(tool_usage_accuracy))

        agents[role] = {
            "output_key": output_key,
            "task_completed": task_completed,
            "task_failed_event": task_failed,
            "accuracy_correct": bool(score["accuracy_correct"]),
            "accuracy_score": accuracy_score,
            "accuracy_threshold": threshold,
            "keyword_coverage": score["keyword_coverage"],
            "keyword_groups_matched": score["keyword_groups_matched"],
            "keyword_groups_total": score["keyword_groups_total"],
            "matched_terms": score["matched_terms"],
            "missed_keyword_groups": score["missed_keyword_groups"],
            "required_elements_matched": score["required_elements_matched"],
            "required_elements_total": score["required_elements_total"],
            "relevance_score": score["relevance_score"],
            "completeness_score": score["completeness_score"],
            "correctness_score": score["correctness_score"],
            "clarity_score": score["clarity_score"],
            "quality_score": score["quality_score"],
            "forbidden_checked": bool(forbidden_terms),
            "hallucination_count": score["hallucination_count"],
            "hallucination_terms": score["hallucination_terms"],
            "forbidden_hits": score["forbidden_hits"],
            "tool_usage_accuracy": tool_usage_accuracy,
            "tool_calls": tool_info.get("calls", 0),
            "expected_tools_total": tool_info.get("expected_tools_total", 0),
            "expected_tools_found": tool_info.get("expected_tools_found", 0),
            "task_duration_seconds": task_duration,
            "text_length": score["text_length"],
            "overall_score": round(sum(overall_components) / len(overall_components), 2),
        }

    return {"agents": agents}


def evaluate_clarifier(
    case: dict[str, Any], questions: Sequence[Any] | None
) -> dict[str, Any] | None:
    """Check whether the AI asked for genuinely missing information."""
    expected_clarifier = (case.get("expected", {}) or {}).get("clarifier")
    if not isinstance(expected_clarifier, dict):
        return None

    clean_questions = [
        str(question).strip()
        for question in (questions or [])
        if str(question).strip()
    ]
    asked = bool(clean_questions)
    should_ask = bool(expected_clarifier.get("should_ask", True))
    topic_groups = expected_clarifier.get("topic_groups", []) or []
    joined = " ".join(clean_questions)
    topic_match = match_keyword_groups(joined, topic_groups) if topic_groups else None

    passed = asked == should_ask
    reason = ""
    if asked != should_ask:
        reason = (
            "expected the AI to ask follow-up questions, but none were asked"
            if should_ask
            else "expected no follow-up questions, but questions were asked"
        )
    elif should_ask and topic_groups and topic_match and topic_match["matched_groups"] < 1:
        passed = False
        reason = "questions did not cover any expected missing-information topic"

    return {
        "should_ask": should_ask,
        "asked": asked,
        "question_count": len(clean_questions),
        "passed": passed,
        "reason": reason,
        "topic_groups_total": topic_match["total_groups"] if topic_match else 0,
        "topic_groups_matched": topic_match["matched_groups"] if topic_match else 0,
        "topic_coverage": topic_match["coverage"] if topic_match else None,
        "matched_terms": topic_match["matched_terms"] if topic_match else [],
        "missed_topic_groups": topic_match["missed_groups"] if topic_match else [],
        "questions": clean_questions,
    }


def aggregate_agents(case_results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate per-agent performance across all evaluated test cases."""
    aggregate: dict[str, dict[str, Any]] = {}
    for role in AGENT_OUTPUT_KEYS:
        checks = [
            result["checks"]["agents"][role]
            for result in case_results
            if result.get("checks", {}).get("agents", {}).get(role)
        ]
        cases = len(checks)
        if not cases:
            aggregate[role] = {
                "cases_evaluated": 0,
                "tasks_completed": 0,
                "task_completion_rate": None,
                "accuracy_correct_outputs": 0,
                "output_accuracy": None,
                "average_relevance": None,
                "average_completeness": None,
                "average_correctness": None,
                "average_clarity": None,
                "average_quality_score": None,
                "tool_usage_accuracy": None,
                "tool_calls": 0,
                "expected_tools_found": 0,
                "expected_tools_total": 0,
                "expected_tool_coverage": None,
                "tool_output_utilization_rate": None,
                "average_task_duration_seconds": None,
                "total_task_duration_seconds": None,
                "hallucination_checked_cases": 0,
                "hallucinating_cases": 0,
                "hallucination_rate": None,
                "hallucination_terms": [],
                "overall_score": None,
            }
            continue

        tool_correct = 0
        tool_evaluated = 0
        tool_calls = 0
        found_expected = 0
        total_expected = 0
        util_yes = 0
        util_checked = 0
        for result in case_results:
            tool_info = (
                result.get("checks", {}).get("tools", {}).get("per_agent", {}).get(role)
            )
            if not tool_info:
                continue
            tool_correct += int(tool_info.get("correct_selections", 0))
            tool_evaluated += int(tool_info.get("evaluated_selections", 0))
            tool_calls += int(tool_info.get("calls", 0))
            found_expected += int(tool_info.get("expected_tools_found", 0))
            total_expected += int(tool_info.get("expected_tools_total", 0))
            checked = int(tool_info.get("utilization_checked_calls", 0))
            util_checked += checked
            rate = tool_info.get("tool_output_utilization_rate")
            if checked and rate is not None:
                util_yes += round(float(rate) / 100.0 * checked)

        durations = [
            float(check["task_duration_seconds"])
            for check in checks
            if isinstance(check.get("task_duration_seconds"), (int, float))
        ]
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

        completed_count = sum(1 for check in checks if check.get("task_completed"))
        correct_count = sum(1 for check in checks if check.get("accuracy_correct"))
        completion_rate = safe_pct(completed_count, cases)
        output_accuracy = safe_pct(correct_count, cases)
        avg_relevance = mean_or_none(
            float(check.get("relevance_score", 0.0)) for check in checks
        )
        avg_completeness = mean_or_none(
            float(check.get("completeness_score", 0.0)) for check in checks
        )
        avg_correctness = mean_or_none(
            float(check.get("correctness_score", 0.0)) for check in checks
        )
        avg_clarity = mean_or_none(float(check.get("clarity_score", 0.0)) for check in checks)
        avg_quality = mean_or_none(float(check.get("quality_score", 0.0)) for check in checks)
        tool_accuracy = safe_pct(tool_correct, tool_evaluated)
        tool_utilization = safe_pct(util_yes, util_checked) if util_checked else None
        avg_task_duration = mean_or_none(durations)
        total_task_duration = round(sum(durations), 4) if durations else None

        components = [
            value
            for value in (
                completion_rate,
                output_accuracy,
                avg_relevance,
                avg_quality,
                tool_accuracy,
            )
            if value is not None
        ]
        hallucination_rate = safe_pct(len(hallucinating), len(forbidden_checked))

        aggregate[role] = {
            "cases_evaluated": cases,
            "tasks_completed": completed_count,
            "task_completion_rate": completion_rate,
            "accuracy_correct_outputs": correct_count,
            "output_accuracy": output_accuracy,
            "average_relevance": avg_relevance,
            "average_completeness": avg_completeness,
            "average_correctness": avg_correctness,
            "average_clarity": avg_clarity,
            "average_quality_score": avg_quality,
            "tool_usage_accuracy": tool_accuracy,
            "tool_calls": tool_calls,
            "expected_tools_found": found_expected,
            "expected_tools_total": total_expected,
            "expected_tool_coverage": safe_pct(found_expected, total_expected)
            if total_expected
            else None,
            "tool_output_utilization_rate": tool_utilization,
            "average_task_duration_seconds": avg_task_duration,
            "total_task_duration_seconds": total_task_duration,
            "hallucination_checked_cases": len(forbidden_checked),
            "hallucinating_cases": len(hallucinating),
            "hallucination_rate": hallucination_rate,
            "hallucination_terms": terms,
            "overall_score": round(sum(components) / len(components), 2)
            if components
            else None,
        }
    return aggregate
