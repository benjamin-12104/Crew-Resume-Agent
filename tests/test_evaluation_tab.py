"""Tests for the basic read-only Evaluation tab and report discovery helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

from crew_resume_agent.evaluation_tab import (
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
                "failure_rate": 0.0
                if successful
                else (100.0 if failed else None),
                "validation_rejection_accuracy": None,
            },
            "task_counts": {
                "completed_tasks": 4 if successful else 0,
                "evaluated_tasks": 4 if successful else 0,
                "correct_task_outputs": 4 if successful else 0,
                "evaluated_task_outputs": 4 if successful else 0,
            },
            "tool_counts": {
                "total_calls": 3 if successful else 0,
                "failed_calls": 0,
                "correct_selections": 3 if successful else 0,
                "evaluated_selections": 4 if successful else 0,
            },
            "performance": {
                "total_execution_time_seconds": 12.5 if executed else None,
                "average_execution_time_seconds": 12.5 if executed else None,
                "successful_llm_calls": 2 if successful else 0,
                "failed_llm_calls": failed,
                "total_llm_calls": (2 + failed) if executed else 0,
                "input_tokens": 100 if successful else None,
                "output_tokens": 50 if successful else None,
                "total_tokens": 150 if successful else None,
                "api_failures": failed,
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


EXPECTED_METRIC_LABELS = {
    "Dataset cases",
    "Selected cases",
    "Workflow executions",
    "Validation rejections",
    "Task completion rate",
    "Answer / task accuracy",
    "Tool usage accuracy",
    "Failure rate",
    "Validation rejection accuracy",
    "Total execution time",
    "Average execution time",
    "LLM calls",
    "Total tokens",
}


def test_evaluation_tab_renders_basic_metrics_only(tmp_path: Path) -> None:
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
    assert metric_labels == EXPECTED_METRIC_LABELS
    for unsupported in (
        "Clarifier check pass rate",
        "Tool output utilization",
        "Relevance",
        "Overall quality",
        "Unsupported-claim rate",
        "Expected tool coverage",
        "Total tool calls",
    ):
        assert unsupported not in metric_labels

    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Dataset cases"] == "24"
    assert metrics["Task completion rate"] == "100.00%"
    assert metrics["Answer / task accuracy"] == "100.00%"
    assert metrics["Tool usage accuracy"] == "75.00%"
    assert metrics["Failure rate"] == "0.00%"
    assert metrics["Validation rejection accuracy"] == "N/A"
    assert metrics["Total tokens"] == "150"
    assert any("100 input" in caption.value and "50 output" in caption.value for caption in at.caption)
    assert any("4 / 4 agent tasks completed" in caption.value for caption in at.caption)

    assert len(at.expander) == 1
    assert at.expander[0].label == "All case results (1)"
    frame = at.dataframe[0].value
    assert {"Case ID", "Status", "Workflow executed", "Error"} <= set(frame.columns)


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
    assert any("X01" in expander.label for expander in at.expander)
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Failure rate"] == "100.00%"
    assert metrics["Task completion rate"] == "N/A"

    at.selectbox[0].select("dry").run()
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Workflow executions"] == "0"
    assert metrics["Task completion rate"] == "N/A"
    assert metrics["Answer / task accuracy"] == "N/A"
    assert metrics["Tool usage accuracy"] == "N/A"
    assert metrics["LLM calls"] == "0"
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
    # The Evaluation tab defaulted to the live report and its basic metrics rendered.
    metric_labels = {metric.label for metric in at.metric}
    assert metric_labels >= {
        "Task completion rate",
        "Answer / task accuracy",
        "Tool usage accuracy",
        "Failure rate",
        "Total execution time",
        "Total tokens",
    }
    assert "Overall quality" not in metric_labels
    assert {button.label for button in at.get("download_button")} >= {
        "Download JSON",
    }
