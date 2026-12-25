"""Tests for the Evaluation tab and its report discovery helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

from crew_resume_agent.evaluation_tab import (
    AGENT_FIELDS,
    COUNT_FIELDS,
    PERFORMANCE_FIELDS,
    QUALITY_FIELDS,
    TASK_FIELDS,
    TOOL_FIELDS,
    default_report_name,
    discover_reports,
    report_option_label,
)


def _sample_report(
    *,
    generated_at: str,
    executed: int,
    successful: int,
    failed: int,
    planned: int = 0,
    selected: int = 24,
    dry_run: bool = False,
) -> dict[str, Any]:
    cases = [
        {
            "case_id": "N01",
            "name": "Example case",
            "category": "normal",
            "expected_outcome": "success",
            "status": "not_executed"
            if dry_run
            else ("completed" if successful else "failed"),
            "workflow_executed": executed > 0 and not dry_run,
            "dry_run": dry_run,
            "execution_time_seconds": 12.5 if executed else 0.0,
            "validation_errors": [],
            "failed_checks": [],
            "error": None if dry_run or successful else "RateLimitError: 429",
            "checks": {"clarifier": {"passed": True, "reason": ""}},
        }
    ]
    return {
        "summary": {
            "generated_at_utc": generated_at,
            "scope": {
                "dataset_total_cases": 24,
                "selected_test_cases": selected,
                "executed_test_cases": executed,
                "planned_not_executed_cases": planned,
                "not_selected_cases": 24 - selected,
                "selected_case_ids": ["N01"],
            },
            "counts": {
                "workflow_executed": executed,
                "successful_executions": successful,
                "failed_executions": failed,
                "rejected_as_expected": 0,
                "unexpected_outcomes": 0,
                "planned_not_executed": planned,
                "validation_rejected_cases": 0,
                "expected_rejections_total": 0,
                "validation_false_rejections": 0,
            },
            "metrics": {
                "task_completion_rate": 100.0 if successful else None,
                "answer_accuracy": 100.0 if successful else None,
                "tool_usage_accuracy": 75.0 if successful else None,
                "failure_rate": 0.0 if successful else (100.0 if failed else None),
                "clarifier_pass_rate": 100.0 if successful else None,
                "validation_rejection_accuracy": None,
                "tool_output_utilization_rate": 100.0 if successful else None,
                "output_quality": {
                    "relevance": 90.94 if successful else None,
                    "completeness": 91.82 if successful else None,
                    "correctness": 90.94 if successful else None,
                    "clarity": 96.67 if successful else None,
                    "overall_quality": 92.59 if successful else None,
                    "hallucination_checked_outputs": 4 if successful else 0,
                    "hallucinating_outputs": 0,
                    "hallucination_rate": 0.0 if successful else None,
                    "hallucination_terms": [],
                },
            },
            "task_counts": {
                "completed_tasks": 4 if successful else 0,
                "evaluated_tasks": 4 if successful else 0,
                "correct_task_outputs": 4 if successful else 0,
                "evaluated_task_outputs": 4 if successful else 0,
            },
            "tool_counts": {
                "total_calls": 3,
                "failed_calls": 0,
                "incorrect_calls": 0,
                "unnecessary_or_duplicate_calls": 0,
                "expected_tools_found": 2,
                "expected_tools_total": 3,
                "expected_tool_coverage": 66.67,
                "correct_selections": 3,
                "evaluated_selections": 4,
                "tool_usage_accuracy": 75.0,
                "utilization_checked_calls": 2,
                "utilized_calls": 2,
                "tool_output_utilization_rate": 100.0,
            },
            "agents": {
                "Tech Job Researcher": {
                    "cases_evaluated": 1,
                    "tasks_completed": 1,
                    "task_completion_rate": 100.0,
                    "accuracy_correct_outputs": 1,
                    "output_accuracy": 100.0,
                    "average_relevance": 90.0,
                    "average_completeness": 91.0,
                    "average_correctness": 92.0,
                    "average_clarity": 93.0,
                    "average_quality_score": 91.5,
                    "tool_usage_accuracy": 75.0,
                    "tool_calls": 3,
                    "expected_tools_found": 2,
                    "expected_tools_total": 3,
                    "expected_tool_coverage": 66.67,
                    "tool_output_utilization_rate": 100.0,
                    "average_task_duration_seconds": 12.5,
                    "total_task_duration_seconds": 12.5,
                    "hallucination_checked_cases": 1,
                    "hallucinating_cases": 0,
                    "hallucination_rate": 0.0,
                    "hallucination_terms": [],
                    "overall_score": 92.0,
                }
            },
            "performance": {
                "total_execution_time_seconds": 12.5 if executed else None,
                "average_execution_time_seconds": 12.5 if executed else None,
                "task_time_totals_seconds": {"Tech Job Researcher": 12.5}
                if executed
                else {},
                "task_time_averages_seconds": {"Tech Job Researcher": 12.5}
                if executed
                else {},
                "successful_llm_calls": 2 if executed else 0,
                "failed_llm_calls": failed,
                "total_llm_calls": 2 + failed if executed else 0,
                "input_tokens": 100 if executed else None,
                "output_tokens": 50 if executed else None,
                "total_tokens": 150 if executed else None,
                "cases_with_token_usage": 1 if executed else 0,
                "token_usage_missing_calls": 0,
                "token_usage_complete": bool(executed),
                "api_failures": failed,
                "retries": None,
                "retries_note": "Not separately exposed; see api_failures.",
                "tool_calls": 3,
                "failed_tool_calls": 0,
            },
            "failed_cases": (
                [
                    {
                        "case_id": "X01",
                        "name": "Failed case",
                        "category": "edge",
                        "status": "failed",
                        "reasons": ["RateLimitError: 429"],
                    }
                ]
                if failed
                else []
            ),
            "recommendations": ["Respect the Groq daily request limit."]
            if failed
            else [],
        },
        "cases": cases,
    }


def _write_report(
    root: Path, folder: str, report: dict[str, Any], raw: str | None = None
) -> Path:
    directory = root / folder
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "evaluation_report.json"
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
    else:
        path.write_text(json.dumps(report), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Discovery and default selection
# ---------------------------------------------------------------------------

def test_discover_reports_orders_newest_first_and_skips_bad_files(tmp_path: Path) -> None:
    _write_report(
        tmp_path,
        "run_old",
        _sample_report(
            generated_at="2026-12-25T10:00:00+00:00",
            executed=2,
            successful=2,
            failed=0,
        ),
    )
    _write_report(
        tmp_path,
        "dry",
        _sample_report(
            generated_at="2026-12-25T09:00:00+00:00",
            executed=0,
            successful=0,
            failed=0,
            planned=15,
            dry_run=True,
        ),
    )
    _write_report(
        tmp_path,
        "run_new_failed",
        _sample_report(
            generated_at="2026-12-25T11:00:00+00:00",
            executed=1,
            successful=0,
            failed=1,
            selected=1,
        ),
    )
    _write_report(tmp_path, "broken", {}, raw="{not valid json")
    _write_report(tmp_path, "wrong_shape", {}, raw=json.dumps({"summary": {}}))
    _write_report(tmp_path, "missing_fields", {"summary": {}}, raw=json.dumps({"summary": {}}))

    entries = discover_reports(tmp_path)
    assert [entry["name"] for entry in entries] == [
        "run_new_failed",
        "run_old",
        "dry",
    ]
    by_name = {entry["name"]: entry for entry in entries}
    assert by_name["run_old"]["mode"] == "live"
    assert by_name["dry"]["mode"] == "dry run"
    assert by_name["run_old"]["successful"] == 2
    assert by_name["dry"]["planned"] == 15
    assert default_report_name(entries) == "run_old"
    assert "run_old" in report_option_label(by_name["run_old"])
    assert "2 succeeded, 0 failed" in report_option_label(by_name["run_old"])
    assert "15 planned" in report_option_label(by_name["dry"])


def test_default_report_selection_fallbacks(tmp_path: Path) -> None:
    assert discover_reports(tmp_path / "missing") == []
    assert default_report_name([]) is None

    _write_report(
        tmp_path,
        "older_failed",
        _sample_report(
            generated_at="2026-12-25T09:00:00+00:00",
            executed=1,
            successful=0,
            failed=1,
        ),
    )
    _write_report(
        tmp_path,
        "newer_failed",
        _sample_report(
            generated_at="2026-12-25T10:00:00+00:00",
            executed=1,
            successful=0,
            failed=1,
        ),
    )
    entries = discover_reports(tmp_path)
    assert default_report_name(entries) == "newer_failed"

    dry_dir = tmp_path / "dry_only"
    _write_report(
        dry_dir,
        "dry",
        _sample_report(
            generated_at="2026-12-25T11:00:00+00:00",
            executed=0,
            successful=0,
            failed=0,
            planned=15,
            dry_run=True,
        ),
    )
    assert default_report_name(discover_reports(dry_dir)) == "dry"


# ---------------------------------------------------------------------------
# Streamlit rendering (AppTest)
# ---------------------------------------------------------------------------

def _render_dashboard(reports_dir: str) -> None:
    from crew_resume_agent.evaluation_tab import render_evaluation_tab

    render_evaluation_tab(reports_dir)


def _render_full_app() -> None:
    from crew_resume_agent.ui import render_app

    render_app()


def _flatten_dataframe_columns(at: AppTest) -> set[str]:
    labels: set[str] = set()
    for element in at.dataframe:
        frame = element.value
        if "Metric" in frame.columns:
            labels.update(str(value) for value in frame["Metric"].tolist())
        if "Value" in frame.columns:
            labels.update(str(value) for value in frame["Value"].tolist())
        for column in frame.columns:
            if column not in ("Metric", "Value"):
                labels.add(str(column))
    return labels


def test_evaluation_tab_renders_all_metrics(tmp_path: Path) -> None:
    _write_report(
        tmp_path,
        "live",
        _sample_report(
            generated_at="2026-12-25T10:00:00+00:00",
            executed=1,
            successful=1,
            failed=0,
        ),
    )
    at = AppTest.from_function(_render_dashboard, args=(str(tmp_path),))
    at.run()

    assert not at.exception
    metric_labels = {metric.label for metric in at.metric}
    assert {
        "Dataset cases",
        "Selected cases",
        "Workflow executions",
        "Validation rejections",
        "Task completion rate",
        "Answer / task accuracy",
        "Tool usage accuracy",
        "Failure rate",
        "Clarifier check pass rate",
        "Validation rejection accuracy",
        "Tool output utilization",
        "Relevance",
        "Completeness",
        "Correctness",
        "Clarity",
        "Overall quality",
        "Unsupported-claim rate",
        "Total execution time",
        "Average execution time",
        "LLM calls",
        "Total tokens",
        "Expected tool coverage",
        "Total tool calls",
    } <= metric_labels
    assert "Expected tool coverage" in metric_labels

    cell_labels = _flatten_dataframe_columns(at)
    for spec in (
        COUNT_FIELDS,
        QUALITY_FIELDS,
        TASK_FIELDS,
        TOOL_FIELDS,
        PERFORMANCE_FIELDS,
        AGENT_FIELDS,
    ):
        for _key, label, _kind in spec:
            assert label in cell_labels, label
    assert len(at.expander) >= 1
    assert any("all metrics" in expander.label for expander in at.expander)


def test_evaluation_tab_switches_between_reports(tmp_path: Path) -> None:
    _write_report(
        tmp_path,
        "failed_live",
        _sample_report(
            generated_at="2026-12-25T11:00:00+00:00",
            executed=1,
            successful=0,
            failed=1,
            selected=1,
        ),
    )
    _write_report(
        tmp_path,
        "dry",
        _sample_report(
            generated_at="2026-12-25T10:00:00+00:00",
            executed=0,
            successful=0,
            failed=0,
            planned=15,
            dry_run=True,
        ),
    )
    at = AppTest.from_function(_render_dashboard, args=(str(tmp_path),))
    at.run()
    assert not at.exception
    # The failed live report is preferred over the dry run.
    assert at.selectbox[0].value == "failed_live"
    assert at.warning
    assert at.metric[0].value == "24"

    at.selectbox[0].select("dry").run()
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Workflow executions"] == "0"
    assert metrics["Task completion rate"] == "N/A"
    # The headline card appears first; the tool-details card later repeats it.
    tool_output_values = [
        metric.value for metric in at.metric if metric.label == "Tool output utilization"
    ]
    assert tool_output_values[0] == "N/A"
    assert any("dry-run report" in info.value for info in at.info)


def test_evaluation_tab_handles_no_reports(tmp_path: Path) -> None:
    at = AppTest.from_function(_render_dashboard, args=(str(tmp_path),))
    at.run()
    assert not at.exception
    assert not at.metric
    assert any("No evaluation reports" in info.value for info in at.info)


def test_full_app_has_evaluation_tab(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _write_report(
        tmp_path,
        "live",
        _sample_report(
            generated_at="2026-12-25T10:00:00+00:00",
            executed=1,
            successful=1,
            failed=0,
        ),
    )
    monkeypatch.setenv("EVALUATION_REPORTS_DIR", str(tmp_path))
    monkeypatch.setenv("SERPER_API_KEY", "test-key")
    app_path = Path(__file__).resolve().parents[1] / "src" / "crew_resume_agent" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception
    tab_labels = [tab.label for tab in at.tabs]
    assert "Resume Tailor" in tab_labels
    assert "Evaluation" in tab_labels
    assert "Resume & Job Details" in tab_labels
    assert "Groq API Key" in tab_labels
    # The Evaluation tab defaulted to the live report and its metrics rendered.
    assert {metric.label for metric in at.metric} >= {
        "Task completion rate",
        "Answer / task accuracy",
        "Overall quality",
    }
    assert {button.label for button in at.get("download_button")} >= {
        "Download JSON",
    }
