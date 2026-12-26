"""Basic Evaluation tab for the Streamlit app.

This tab is read-only. It discovers the JSON reports written by
``python -m evaluation.evaluator`` under ``evaluation/reports/`` and displays
only the core deterministic metrics: execution/validation counts, task
completion, answer accuracy, tool usage accuracy, failure rate, execution time,
LLM calls, and tokens. Opening the tab never runs the workflow or an API.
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
BASIC_METRIC_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("task_completion_rate", "Task completion rate", "pct"),
    ("answer_accuracy", "Answer / task accuracy", "pct"),
    ("tool_usage_accuracy", "Tool usage accuracy", "pct"),
    ("failure_rate", "Failure rate", "pct"),
    ("validation_rejection_accuracy", "Validation rejection accuracy", "pct"),
)

PERFORMANCE_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("total_execution_time_seconds", "Total execution time", "sec"),
    ("average_execution_time_seconds", "Average execution time", "sec"),
    ("successful_llm_calls", "Successful LLM calls", "int"),
    ("failed_llm_calls", "Failed LLM calls", "int"),
    ("total_llm_calls", "Total LLM calls", "int"),
    ("api_failures", "LLM API failures", "int"),
    ("input_tokens", "Input tokens", "tokens"),
    ("output_tokens", "Output tokens", "tokens"),
    ("total_tokens", "Total tokens", "tokens"),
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
    """Return summaries for every valid report, newest first."""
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
    """Prefer reports with successful executions, then newest executed report."""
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
    return _fmt_value(value)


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


def _basic_metric_rows(
    metrics: dict[str, Any],
    counts: dict[str, Any],
    task_counts: dict[str, Any],
    tool_counts: dict[str, Any],
) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for key, label, kind in BASIC_METRIC_FIELDS:
        rows.append((label, _format_field(metrics.get(key), kind)))
    return rows


# ---------------------------------------------------------------------------
# Main Evaluation tab
# ---------------------------------------------------------------------------

def render_evaluation_tab(reports_dir: str | Path | None = None) -> None:
    """Render the read-only Evaluation tab with basic metrics from a report."""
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
    task_counts = (
        summary.get("task_counts") if isinstance(summary.get("task_counts"), dict) else {}
    )
    tool_counts = (
        summary.get("tool_counts") if isinstance(summary.get("tool_counts"), dict) else {}
    )
    performance = (
        summary.get("performance") if isinstance(summary.get("performance"), dict) else {}
    )
    failed_cases = (
        summary.get("failed_cases") if isinstance(summary.get("failed_cases"), list) else []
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

    # -- Summary counts -----------------------------------------------------
    st.subheader("Summary")
    _metric_grid(
        [
            (
                "Dataset cases",
                _format_field(scope.get("dataset_total_cases"), "int"),
                None,
            ),
            (
                "Selected cases",
                _format_field(scope.get("selected_test_cases"), "int"),
                None,
            ),
            (
                "Workflow executions",
                _format_field(counts.get("workflow_executed"), "int"),
                f"{_format_field(counts.get('successful_executions'), 'int')} succeeded · "
                f"{_format_field(counts.get('failed_executions'), 'int')} failed",
            ),
            (
                "Validation rejections",
                _format_field(counts.get("rejected_as_expected"), "int"),
                f"of {_format_field(counts.get('expected_rejections_total'), 'int')} "
                "expected · rejected before any API call",
            ),
        ]
    )

    # -- Basic metrics ------------------------------------------------------
    st.subheader("Basic metrics")
    completed = _format_field(task_counts.get("completed_tasks"), "int")
    evaluated_tasks = _format_field(task_counts.get("evaluated_tasks"), "int")
    correct = _format_field(task_counts.get("correct_task_outputs"), "int")
    evaluated_outputs = _format_field(task_counts.get("evaluated_task_outputs"), "int")
    correct_tools = _format_field(tool_counts.get("correct_selections"), "int")
    evaluated_tools = _format_field(tool_counts.get("evaluated_selections"), "int")
    _metric_grid(
        [
            (
                "Task completion rate",
                _fmt_pct(metrics.get("task_completion_rate")),
                f"{completed} / {evaluated_tasks} agent tasks completed",
            ),
            (
                "Answer / task accuracy",
                _fmt_pct(metrics.get("answer_accuracy")),
                f"{correct} / {evaluated_outputs} evaluated outputs correct",
            ),
            (
                "Tool usage accuracy",
                _fmt_pct(metrics.get("tool_usage_accuracy")),
                f"{correct_tools} / {evaluated_tools} tool selections correct",
            ),
            (
                "Failure rate",
                _fmt_pct(metrics.get("failure_rate")),
                f"{_format_field(counts.get('failed_executions'), 'int')} / "
                f"{_format_field(counts.get('workflow_executed'), 'int')} workflow executions failed",
            ),
            (
                "Validation rejection accuracy",
                _fmt_pct(metrics.get("validation_rejection_accuracy")),
                f"{_format_field(counts.get('rejected_as_expected'), 'int')} / "
                f"{_format_field(counts.get('expected_rejections_total'), 'int')} "
                "invalid/empty cases rejected as expected",
            ),
        ]
    )

    # -- Performance --------------------------------------------------------
    st.subheader("Performance")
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
    if (
        entry["executed"] > 0
        and _as_int(performance.get("total_llm_calls")) == 0
        and _as_int(performance.get("successful_llm_calls")) == 0
    ):
        st.caption(
            "This report was produced before provider-level LLM tracing, so its "
            "LLM-call and token counts are unavailable."
        )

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

    # -- Per-case table -----------------------------------------------------
    with st.expander(f"All case results ({len(cases)})"):
        rows = []
        for case in cases:
            if not isinstance(case, dict):
                continue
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
                    "Validation errors": _fmt_value(case.get("validation_errors")),
                    "Failed checks": _fmt_value(case.get("failed_checks")),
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
        "Basic deterministic Python metrics (no LLM judge). See "
        "`EVALUATION_GUIDE.md` for definitions."
    )
