"""Evaluation dashboard tab for the Streamlit app.

This tab is read-only. It discovers the JSON reports written by
``python -m evaluation.evaluator`` under ``evaluation/reports/`` and displays
every metric from the selected report. Opening or interacting with the tab
never runs the workflow or makes an API call.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import streamlit as st

from .config import PROJECT_ROOT

REPORT_FILENAME = "evaluation_report.json"

# (field name, display label, format kind)
COUNT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("workflow_executed", "Workflow executions attempted", "int"),
    ("successful_executions", "Successful executions", "int"),
    ("failed_executions", "Failed executions", "int"),
    ("rejected_as_expected", "Validation rejections handled as expected", "int"),
    ("unexpected_outcomes", "Unexpected validation outcomes", "int"),
    ("planned_not_executed", "Valid cases planned but not executed (dry run)", "int"),
    ("validation_rejected_cases", "Cases rejected by validation", "int"),
    ("expected_rejections_total", "Expected rejection cases", "int"),
    ("validation_false_rejections", "Valid cases falsely rejected", "int"),
)

QUALITY_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("relevance", "Relevance", "num"),
    ("completeness", "Completeness", "num"),
    ("correctness", "Correctness", "num"),
    ("clarity", "Clarity", "num"),
    ("overall_quality", "Overall quality", "num"),
    ("hallucination_checked_outputs", "Hallucination-checked outputs", "int"),
    ("hallucinating_outputs", "Hallucinating outputs", "int"),
    ("hallucination_rate", "Unsupported-claim rate", "pct"),
    ("hallucination_terms", "Flagged terms", "value"),
)

TASK_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("completed_tasks", "Completed tasks", "int"),
    ("evaluated_tasks", "Evaluated tasks", "int"),
    ("correct_task_outputs", "Correct task outputs", "int"),
    ("evaluated_task_outputs", "Evaluated task outputs", "int"),
)

TOOL_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("total_calls", "Total tool calls", "int"),
    ("failed_calls", "Failed tool calls", "int"),
    ("incorrect_calls", "Incorrect tool selections", "int"),
    ("unnecessary_or_duplicate_calls", "Unnecessary or duplicate calls", "int"),
    ("expected_tools_found", "Expected tools found", "int"),
    ("expected_tools_total", "Expected tools total", "int"),
    ("expected_tool_coverage", "Expected tool coverage", "pct"),
    ("correct_selections", "Correct tool selections", "int"),
    ("evaluated_selections", "Evaluated tool selections", "int"),
    ("tool_usage_accuracy", "Tool usage accuracy", "pct"),
    ("utilization_checked_calls", "Tool output utilization checks", "int"),
    ("utilized_calls", "Utilized tool outputs", "int"),
    ("tool_output_utilization_rate", "Tool output utilization", "pct"),
)

PERFORMANCE_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("total_execution_time_seconds", "Total workflow execution time", "sec"),
    ("average_execution_time_seconds", "Average execution time per case", "sec"),
    ("successful_llm_calls", "Successful LLM calls", "int"),
    ("failed_llm_calls", "Failed LLM calls", "int"),
    ("total_llm_calls", "Total LLM calls", "int"),
    ("input_tokens", "Input tokens", "tokens"),
    ("output_tokens", "Output tokens", "tokens"),
    ("total_tokens", "Total tokens", "tokens"),
    ("cases_with_token_usage", "Cases with token usage", "int"),
    ("token_usage_missing_calls", "Successful LLM calls missing token usage", "int"),
    ("token_usage_complete", "Token usage complete", "bool"),
    ("api_failures", "LLM API failures", "int"),
    ("retries", "Retries", "value"),
    ("retries_note", "Retries note", "value"),
    ("tool_calls", "Tool calls", "int"),
    ("failed_tool_calls", "Failed tool calls", "int"),
)

AGENT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("cases_evaluated", "Cases evaluated", "int"),
    ("tasks_completed", "Tasks completed", "int"),
    ("task_completion_rate", "Task completion rate", "pct"),
    ("accuracy_correct_outputs", "Correct outputs", "int"),
    ("output_accuracy", "Output accuracy", "pct"),
    ("average_relevance", "Average relevance", "num"),
    ("average_completeness", "Average completeness", "num"),
    ("average_correctness", "Average correctness", "num"),
    ("average_clarity", "Average clarity", "num"),
    ("average_quality_score", "Average quality score", "num"),
    ("tool_usage_accuracy", "Tool usage accuracy", "pct"),
    ("tool_calls", "Tool calls", "int"),
    ("expected_tools_found", "Expected tools found", "int"),
    ("expected_tools_total", "Expected tools total", "int"),
    ("expected_tool_coverage", "Expected tool coverage", "pct"),
    ("tool_output_utilization_rate", "Tool output utilization", "pct"),
    ("average_task_duration_seconds", "Average task duration", "sec"),
    ("total_task_duration_seconds", "Total task duration", "sec"),
    ("hallucination_checked_cases", "Hallucination-checked cases", "int"),
    ("hallucinating_cases", "Hallucinating cases", "int"),
    ("hallucination_rate", "Unsupported-claim rate", "pct"),
    ("hallucination_terms", "Flagged terms", "value"),
    ("overall_score", "Overall score", "num"),
)


# ---------------------------------------------------------------------------
# Report discovery and loading (pure Python; safe to unit test)
# ---------------------------------------------------------------------------

def reports_directory() -> Path:
    """Return the folder that contains evaluation report sub-folders."""
    override = os.getenv("EVALUATION_REPORTS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    candidates = (
        PROJECT_ROOT / "evaluation" / "reports",
        Path.cwd() / "evaluation" / "reports",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def load_report_file(path: Path) -> dict[str, Any] | None:
    """Load one report JSON file, returning ``None`` if it is not usable."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("summary"), dict) or not isinstance(
        data.get("cases"), list
    ):
        return None
    return data


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _parse_timestamp(value: Any) -> float:
    if not isinstance(value, str) or not value:
        return 0.0
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _report_name(path: Path, root: Path) -> str:
    try:
        name = path.parent.relative_to(root).as_posix()
    except ValueError:
        name = path.parent.name
    return root.name if name in ("", ".") else name


def _report_mode(counts: dict[str, Any], cases: list[Any]) -> str:
    flags = {
        bool(case.get("dry_run"))
        for case in cases
        if isinstance(case, dict) and "dry_run" in case
    }
    if flags == {True}:
        return "dry run"
    if flags == {False}:
        return "live"
    if _as_int(counts.get("workflow_executed")) == 0 and _as_int(
        counts.get("planned_not_executed")
    ):
        return "dry run"
    return "live" if flags else "unknown"


def discover_reports(
    reports_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return summaries for every valid report, newest first.

    Each entry contains the parsed ``report`` plus a few derived fields used
    by the selector and default-report logic.
    """
    root = Path(reports_dir) if reports_dir is not None else reports_directory()
    if not root.is_dir():
        return []

    entries: list[dict[str, Any]] = []
    for path in root.rglob(REPORT_FILENAME):
        report = load_report_file(path)
        if report is None:
            continue
        summary = report["summary"]
        scope = summary.get("scope") if isinstance(summary.get("scope"), dict) else {}
        counts = summary.get("counts") if isinstance(summary.get("counts"), dict) else {}
        cases = report["cases"]
        generated_at = str(summary.get("generated_at_utc") or "")
        entries.append(
            {
                "name": _report_name(path, root),
                "path": path,
                "report": report,
                "generated_at": generated_at,
                "timestamp": _parse_timestamp(generated_at),
                "mode": _report_mode(counts, cases),
                "dataset_total": _as_int(scope.get("dataset_total_cases")),
                "selected": _as_int(scope.get("selected_test_cases")),
                "executed": _as_int(counts.get("workflow_executed")),
                "planned": _as_int(counts.get("planned_not_executed")),
                "successful": _as_int(counts.get("successful_executions")),
                "failed": _as_int(counts.get("failed_executions")),
            }
        )
    entries.sort(key=lambda entry: (entry["timestamp"], entry["name"]), reverse=True)
    return entries


def default_report_name(entries: Sequence[dict[str, Any]]) -> str | None:
    """Choose the most informative report to show first.

    Prefer reports with completed workflow executions, then the one with the
    most successful executions; otherwise fall back to the newest report.
    """
    if not entries:
        return None
    successful = [entry for entry in entries if entry["successful"] > 0]
    if successful:
        return max(
            successful, key=lambda entry: (entry["successful"], entry["timestamp"])
        )["name"]
    executed = [entry for entry in entries if entry["executed"] > 0]
    if executed:
        return max(executed, key=lambda entry: entry["timestamp"])["name"]
    return entries[0]["name"]


def report_option_label(entry: dict[str, Any]) -> str:
    """Build the human-readable label for the report selector."""
    stamp = entry["generated_at"][:16].replace("T", " ")
    stamp = f"{stamp} UTC" if stamp else "unknown time"
    if entry["mode"] == "dry run":
        detail = f"{entry['planned']} planned, {entry['executed']} executed"
    else:
        detail = f"{entry['successful']} succeeded, {entry['failed']} failed"
    return f"{entry['name']} · {entry['mode']} · {stamp} · {detail}"


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_pct(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.2f}%"


def _fmt_num(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.2f}"


def _fmt_seconds(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):,.2f} s"


def _fmt_tokens(value: Any) -> str:
    return "N/A" if value is None else f"{int(value):,}"


def _fmt_value(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, (list, tuple, set)):
        items = [str(item) for item in value]
        return ", ".join(items) if items else "—"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = str(value)
    return text if text else "—"


def _format_field(value: Any, kind: str) -> str:
    if kind == "pct":
        return _fmt_pct(value)
    if kind == "num":
        return _fmt_num(value)
    if kind == "sec":
        return _fmt_seconds(value)
    if kind == "tokens":
        return _fmt_tokens(value)
    if kind == "int":
        if value is None:
            return "N/A"
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return _fmt_value(value)
    if kind == "bool":
        return _fmt_value(value)
    return _fmt_value(value)


def _field_rows(
    mapping: dict[str, Any],
    spec: Sequence[tuple[str, str, str]],
    skip_extras: Sequence[str] = (),
) -> list[tuple[str, str]]:
    """Return display rows for every field in ``spec`` plus unexpected extras."""
    rows: list[tuple[str, str]] = []
    known: set[str] = set()
    for key, label, kind in spec:
        known.add(key)
        rows.append((label, _format_field(mapping.get(key), kind)))
    for key, value in mapping.items():
        if key in known or key in skip_extras:
            continue
        rows.append((key.replace("_", " ").capitalize(), _fmt_value(value)))
    return rows


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _metric_grid(
    items: Sequence[tuple[str, str, str | None]], per_row: int = 4
) -> None:
    for start in range(0, len(items), per_row):
        row = items[start : start + per_row]
        columns = st.columns(per_row)
        for column, (label, value, detail) in zip(columns, row):
            with column:
                st.metric(label, value, border=True)
                if detail:
                    st.caption(detail)


def _render_key_value_table(rows: Sequence[tuple[str, str]]) -> None:
    if not rows:
        st.caption("No metrics recorded.")
        return
    st.dataframe(
        [{"Metric": label, "Value": value} for label, value in rows],
        hide_index=True,
        width="stretch",
    )


def _clarifier_counts(cases: Sequence[dict[str, Any]]) -> tuple[int, int]:
    checked = passed = 0
    for case in cases:
        if not isinstance(case, dict):
            continue
        checks = case.get("checks")
        if not isinstance(checks, dict):
            continue
        clarifier = checks.get("clarifier")
        if isinstance(clarifier, dict):
            checked += 1
            if clarifier.get("passed"):
                passed += 1
    return passed, checked


def _agent_compact_row(role: str, info: dict[str, Any]) -> dict[str, str]:
    return {
        "Agent": role,
        "Cases": _format_field(info.get("cases_evaluated"), "int"),
        "Task completion": _format_field(info.get("task_completion_rate"), "pct"),
        "Output accuracy": _format_field(info.get("output_accuracy"), "pct"),
        "Quality": _format_field(info.get("average_quality_score"), "num"),
        "Tool usage": _format_field(info.get("tool_usage_accuracy"), "pct"),
        "Avg task time": _format_field(info.get("average_task_duration_seconds"), "sec"),
        "Overall score": _format_field(info.get("overall_score"), "num"),
    }


# ---------------------------------------------------------------------------
# Main Evaluation tab
# ---------------------------------------------------------------------------

def render_evaluation_tab(reports_dir: str | Path | None = None) -> None:
    """Render the read-only Evaluation tab with every metric from a report."""
    st.markdown(
        '<div class="section-label">Evaluation Dashboard</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Deterministic Python evaluation metrics from reports written by "
        "`python -m evaluation.evaluator`. This tab only reads saved reports: "
        "it never runs the workflow or calls an API."
    )

    root = Path(reports_dir) if reports_dir is not None else reports_directory()
    entries = discover_reports(root)
    if not entries:
        st.info(
            "No evaluation reports were found yet. Generate one from the project "
            "root with a safe dry run (no API calls):"
        )
        st.code(
            "uv run python -m evaluation.evaluator "
            "--output-dir evaluation/reports/dry_run",
            language="bash",
        )
        st.caption(f"Reports are read from: {root}")
        return

    by_name = {entry["name"]: entry for entry in entries}
    names = list(by_name)
    if st.session_state.get("eval_selected_report") not in names:
        st.session_state["eval_selected_report"] = default_report_name(entries)

    selector_col, refresh_col = st.columns([4, 1])
    with selector_col:
        selected_name = st.selectbox(
            "Evaluation report",
            options=names,
            key="eval_selected_report",
            format_func=lambda name: report_option_label(by_name[name]),
            help="Each sub-folder under evaluation/reports/ is one evaluation run.",
        )
    with refresh_col:
        st.write("")
        if st.button("Refresh reports", key="eval_refresh_reports", width="stretch"):
            st.rerun()

    entry = by_name[selected_name]
    report = entry["report"]
    summary = report["summary"]
    cases = report["cases"]
    scope = summary.get("scope") if isinstance(summary.get("scope"), dict) else {}
    counts = summary.get("counts") if isinstance(summary.get("counts"), dict) else {}
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    quality = (
        metrics.get("output_quality")
        if isinstance(metrics.get("output_quality"), dict)
        else {}
    )
    task_counts = (
        summary.get("task_counts") if isinstance(summary.get("task_counts"), dict) else {}
    )
    tool_counts = (
        summary.get("tool_counts") if isinstance(summary.get("tool_counts"), dict) else {}
    )
    agents = summary.get("agents") if isinstance(summary.get("agents"), dict) else {}
    performance = (
        summary.get("performance") if isinstance(summary.get("performance"), dict) else {}
    )
    failed_cases = summary.get("failed_cases") if isinstance(summary.get("failed_cases"), list) else []
    recommendations = (
        summary.get("recommendations")
        if isinstance(summary.get("recommendations"), list)
        else []
    )

    generated = entry["generated_at"] or "unknown time"
    st.caption(
        f"Showing report **{selected_name}** ({entry['mode']}) · "
        f"generated `{generated}` · folder `{entry['path'].parent}`"
    )

    if entry["mode"] == "dry run":
        st.info(
            "This is a dry-run report: invalid/empty cases were validated, but no "
            "valid case executed, so workflow accuracy and performance are N/A."
        )
    if entry["failed"] > 0:
        st.warning(
            f"{entry['failed']} of {entry['executed']} attempted workflow "
            "executions failed. They are included in the failure rate and listed "
            "below."
        )
    if (
        entry["executed"] > 0
        and _as_int(performance.get("total_llm_calls")) == 0
        and _as_int(performance.get("successful_llm_calls")) == 0
    ):
        st.caption(
            "This report was produced before provider-level LLM tracing, so its "
            "LLM-call and token counts are unavailable."
        )

    # -- Scope and execution counts ----------------------------------------
    st.subheader("Scope and execution counts")
    _metric_grid(
        [
            ("Dataset cases", _format_field(scope.get("dataset_total_cases"), "int"), None),
            ("Selected cases", _format_field(scope.get("selected_test_cases"), "int"), None),
            (
                "Workflow executions",
                _format_field(counts.get("workflow_executed"), "int"),
                f"{_format_field(counts.get('successful_executions'), 'int')} succeeded · "
                f"{_format_field(counts.get('failed_executions'), 'int')} failed",
            ),
            (
                "Validation rejections",
                _format_field(counts.get("rejected_as_expected"), "int"),
                "Invalid/empty cases rejected before any API call",
            ),
        ]
    )

    st.markdown("##### Scope")
    selected_ids = scope.get("selected_case_ids")
    _render_key_value_table(
        [
            ("Dataset test cases", _format_field(scope.get("dataset_total_cases"), "int")),
            ("Selected test cases", _format_field(scope.get("selected_test_cases"), "int")),
            ("Executed test cases", _format_field(scope.get("executed_test_cases"), "int")),
            (
                "Valid cases planned but not executed",
                _format_field(scope.get("planned_not_executed_cases"), "int"),
            ),
            ("Not selected in this run", _format_field(scope.get("not_selected_cases"), "int")),
            ("Selected case IDs", _fmt_value(selected_ids)),
        ]
    )

    st.markdown("##### Execution counts")
    _render_key_value_table(_field_rows(counts, COUNT_FIELDS))

    # -- Headline metrics ---------------------------------------------------
    st.subheader("Headline metrics")
    clarifier_passed, clarifier_checked = _clarifier_counts(cases)
    _metric_grid(
        [
            (
                "Task completion rate",
                _fmt_pct(metrics.get("task_completion_rate")),
                f"{_format_field(task_counts.get('completed_tasks'), 'int')} / "
                f"{_format_field(task_counts.get('evaluated_tasks'), 'int')} agent tasks completed",
            ),
            (
                "Answer / task accuracy",
                _fmt_pct(metrics.get("answer_accuracy")),
                f"{_format_field(task_counts.get('correct_task_outputs'), 'int')} / "
                f"{_format_field(task_counts.get('evaluated_task_outputs'), 'int')} agent outputs correct",
            ),
            (
                "Tool usage accuracy",
                _fmt_pct(metrics.get("tool_usage_accuracy")),
                f"{_format_field(tool_counts.get('correct_selections'), 'int')} / "
                f"{_format_field(tool_counts.get('evaluated_selections'), 'int')} tool selections correct",
            ),
            (
                "Failure rate",
                _fmt_pct(metrics.get("failure_rate")),
                f"{_format_field(counts.get('failed_executions'), 'int')} / "
                f"{_format_field(counts.get('workflow_executed'), 'int')} workflow executions failed",
            ),
            (
                "Clarifier check pass rate",
                _fmt_pct(metrics.get("clarifier_pass_rate")),
                f"{clarifier_passed} / {clarifier_checked} cases checked for expected question behavior",
            ),
            (
                "Validation rejection accuracy",
                _fmt_pct(metrics.get("validation_rejection_accuracy")),
                f"{_format_field(counts.get('rejected_as_expected'), 'int')} / "
                f"{_format_field(counts.get('expected_rejections_total'), 'int')} invalid/empty cases rejected as expected",
            ),
            (
                "Tool output utilization",
                _fmt_pct(metrics.get("tool_output_utilization_rate")),
                f"{_format_field(tool_counts.get('utilized_calls'), 'int')} / "
                f"{_format_field(tool_counts.get('utilization_checked_calls'), 'int')} tool outputs utilized",
            ),
        ]
    )

    # -- Output quality -----------------------------------------------------
    st.subheader("Output quality (deterministic heuristics)")
    _metric_grid(
        [
            ("Relevance", f"{_fmt_num(quality.get('relevance'))} / 100", None),
            ("Completeness", f"{_fmt_num(quality.get('completeness'))} / 100", None),
            ("Correctness", f"{_fmt_num(quality.get('correctness'))} / 100", None),
            ("Clarity", f"{_fmt_num(quality.get('clarity'))} / 100", None),
            ("Overall quality", f"{_fmt_num(quality.get('overall_quality'))} / 100", None),
            (
                "Unsupported-claim rate",
                _fmt_pct(quality.get("hallucination_rate")),
                f"{_format_field(quality.get('hallucinating_outputs'), 'int')} / "
                f"{_format_field(quality.get('hallucination_checked_outputs'), 'int')} checked outputs flagged",
            ),
        ],
        per_row=3,
    )
    st.markdown("##### All output quality fields")
    _render_key_value_table(_field_rows(quality, QUALITY_FIELDS))

    # -- Task evaluation counts --------------------------------------------
    st.subheader("Task evaluation")
    _render_key_value_table(_field_rows(task_counts, TASK_FIELDS))

    # -- Individual agents --------------------------------------------------
    st.subheader("Individual agent performance")
    if agents:
        st.dataframe(
            [_agent_compact_row(role, info) for role, info in agents.items()],
            hide_index=True,
            width="stretch",
        )
        for role, info in agents.items():
            with st.expander(f"{role} — all metrics"):
                if isinstance(info, dict):
                    _render_key_value_table(_field_rows(info, AGENT_FIELDS))
                else:
                    st.caption("No metrics recorded.")
    else:
        st.caption("No agent metrics recorded in this report.")

    # -- Execution performance ---------------------------------------------
    st.subheader("Execution performance")
    _metric_grid(
        [
            (
                "Total execution time",
                _fmt_seconds(performance.get("total_execution_time_seconds")),
                "Across workflow executions actually performed",
            ),
            (
                "Average execution time",
                _fmt_seconds(performance.get("average_execution_time_seconds")),
                "Per executed case",
            ),
            (
                "LLM calls",
                _format_field(performance.get("total_llm_calls"), "int"),
                f"{_format_field(performance.get('successful_llm_calls'), 'int')} succeeded · "
                f"{_format_field(performance.get('failed_llm_calls'), 'int')} failed",
            ),
            (
                "Total tokens",
                _fmt_tokens(performance.get("total_tokens")),
                f"{_fmt_tokens(performance.get('input_tokens'))} input · "
                f"{_fmt_tokens(performance.get('output_tokens'))} output",
            ),
        ]
    )
    _render_key_value_table(
        _field_rows(
            performance,
            PERFORMANCE_FIELDS,
            skip_extras=("task_time_totals_seconds", "task_time_averages_seconds"),
        )
    )

    totals = performance.get("task_time_totals_seconds")
    averages = performance.get("task_time_averages_seconds")
    totals = totals if isinstance(totals, dict) else {}
    averages = averages if isinstance(averages, dict) else {}
    task_roles = list(dict.fromkeys([*totals, *averages]))
    if task_roles:
        st.markdown("##### Task execution time by agent")
        st.dataframe(
            [
                {
                    "Agent": role,
                    "Total task time": _fmt_seconds(totals.get(role)),
                    "Average task time": _fmt_seconds(averages.get(role)),
                }
                for role in task_roles
            ],
            hide_index=True,
            width="stretch",
        )

    # -- Tool usage ---------------------------------------------------------
    st.subheader("Tool usage")
    _metric_grid(
        [
            (
                "Tool usage accuracy",
                _fmt_pct(tool_counts.get("tool_usage_accuracy")),
                "Evaluated tool selections",
            ),
            (
                "Expected tool coverage",
                _fmt_pct(tool_counts.get("expected_tool_coverage")),
                f"{_format_field(tool_counts.get('expected_tools_found'), 'int')} / "
                f"{_format_field(tool_counts.get('expected_tools_total'), 'int')} expected tools called",
            ),
            (
                "Tool output utilization",
                _fmt_pct(tool_counts.get("tool_output_utilization_rate")),
                "Keyword-overlap heuristic",
            ),
            (
                "Total tool calls",
                _format_field(tool_counts.get("total_calls"), "int"),
                f"{_format_field(tool_counts.get('failed_calls'), 'int')} failed",
            ),
        ]
    )
    st.markdown("##### All tool usage fields")
    _render_key_value_table(_field_rows(tool_counts, TOOL_FIELDS))

    # -- Failed cases -------------------------------------------------------
    st.subheader("Failed or partially incorrect cases")
    if failed_cases:
        for item in failed_cases:
            if not isinstance(item, dict):
                continue
            title = (
                f"{item.get('case_id', '?')} — {item.get('name', 'Unnamed case')} "
                f"({item.get('category', '?')}, {item.get('status', '?')})"
            )
            with st.expander(title):
                reasons = item.get("reasons")
                if isinstance(reasons, list) and reasons:
                    for reason in reasons:
                        st.markdown(f"- {reason}")
                else:
                    st.caption("No failure details recorded.")
    else:
        st.success("No failed or partially incorrect cases in this report.")

    # -- Recommendations ----------------------------------------------------
    st.subheader("Recommendations for improvement")
    if recommendations:
        for recommendation in recommendations:
            st.markdown(f"- {recommendation}")
    else:
        st.caption("No recommendations recorded in this report.")

    # -- Per-case table -----------------------------------------------------
    with st.expander(f"All case results ({len(cases)})"):
        rows = []
        for case in cases:
            if not isinstance(case, dict):
                continue
            failed_checks = case.get("failed_checks")
            validation_errors = case.get("validation_errors")
            rows.append(
                {
                    "Case ID": case.get("case_id", ""),
                    "Name": case.get("name", ""),
                    "Category": case.get("category", ""),
                    "Expected outcome": case.get("expected_outcome", ""),
                    "Status": case.get("status", ""),
                    "Workflow executed": _fmt_value(bool(case.get("workflow_executed"))),
                    "Dry run": _fmt_value(bool(case.get("dry_run"))),
                    "Execution time (s)": _fmt_value(case.get("execution_time_seconds")),
                    "Validation errors": _fmt_value(validation_errors),
                    "Failed checks": _fmt_value(failed_checks),
                    "Error": _fmt_value(case.get("error")),
                }
            )
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.caption("No case results recorded in this report.")

    # -- Downloads ----------------------------------------------------------
    st.subheader("Report files")
    downloads = (
        ("json", "application/json", "Download JSON"),
        ("csv", "text/csv", "Download CSV"),
        ("md", "text/markdown", "Download Markdown"),
    )
    columns = st.columns(len(downloads))
    safe_name = selected_name.replace("/", "_")
    for column, (extension, mime, label) in zip(columns, downloads):
        artifact = entry["path"].with_name(f"evaluation_report.{extension}")
        if not artifact.is_file():
            continue
        with column:
            st.download_button(
                label,
                data=artifact.read_bytes(),
                file_name=f"{safe_name}_evaluation_report.{extension}",
                mime=mime,
                key=f"eval_download_{extension}_{selected_name}",
                width="stretch",
            )
    st.caption(
        "Metrics are deterministic Python heuristics (no LLM judge). See "
        "`EVALUATION_GUIDE.md` for definitions and methodology."
    )
