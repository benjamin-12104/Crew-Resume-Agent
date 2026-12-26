"""Tests for dataset loading, preflight validation, and the evaluation runner.

These tests never call Groq or Serper. Live workflow execution is simulated by
monkeypatching ``run_analysis_crew`` and ``run_generation_crew`` so we can test
the whole evaluation pipeline deterministically and for free.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from evaluation import evaluator
from evaluation.evaluator import (
    DatasetError,
    build_case_inputs,
    evaluate_case,
    load_dataset,
    run_evaluation,
    select_cases,
    validate_inputs,
)
from evaluation.fixtures import FIXTURE_PAGES, RESUME_TEXTS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _by_id(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {case["id"]: case for case in cases}


def _first_terms(groups: list[list[str]]) -> list[str]:
    return [group[0] for group in groups]


def _fake_outputs(case: dict[str, Any]) -> dict[str, str]:
    expected = case["expected"]
    research = "Job requirements: " + ", ".join(
        _first_terms(expected["research_keywords"])
    )
    profile = "Candidate profile: " + ", ".join(
        _first_terms(expected["profile_keywords"])
    )
    tailored = (
        "## Summary\n" + ", ".join(_first_terms(expected["resume_keywords"])) + "\n\n"
        "## Experience\nRelevant experience from the verified profile.\n\n"
        "## Skills\n" + ", ".join(_first_terms(expected["resume_keywords"])) + "\n\n"
        "## Education\nVerified education."
    )
    interview = (
        "## Interview Preparation\n"
        + ", ".join(_first_terms(expected["interview_keywords"]))
    )
    clarifier = expected.get("clarifier") or {}
    terms: list[str] = []
    for group in clarifier.get("topic_groups", []):
        if group:
            terms.append(group[0])
    questions = (
        ["Could you clarify these details: " + ", ".join(terms) + "?"]
        if clarifier.get("should_ask") and terms
        else []
    )
    return {
        "research": research,
        "profile": profile,
        "tailored": tailored,
        "interview": interview,
        "questions": questions,
    }


def _install_fake_workflow(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Patch phase 1/2 with deterministic fake outputs and count calls."""
    counts = {"analysis": 0, "generation": 0, "last_case": None}
    state: dict[str, Any] = {"case": None}

    def fake_analysis(**kwargs: Any) -> dict[str, Any]:
        counts["analysis"] += 1
        case = state["case"]
        counts["last_case"] = case["id"]
        outputs = _fake_outputs(case)
        # Record which resolved inputs the workflow received.
        state["analysis_kwargs"] = kwargs
        return {
            "research": outputs["research"],
            "profile": outputs["profile"],
            "questions": outputs["questions"],
        }

    def fake_generation(**kwargs: Any) -> tuple[str, str]:
        counts["generation"] += 1
        case = state["case"]
        outputs = _fake_outputs(case)
        state["generation_kwargs"] = kwargs
        return outputs["tailored"], outputs["interview"]

    monkeypatch.setattr(evaluator, "run_analysis_crew", fake_analysis)
    monkeypatch.setattr(evaluator, "run_generation_crew", fake_generation)
    # Expose state + helper to tests through a mutable attribute.
    counts["_state"] = state  # type: ignore[assignment]
    return counts


@pytest.fixture(scope="module")
def dataset() -> list[dict[str, Any]]:
    return load_dataset()


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def test_dataset_loads_with_at_least_20_cases_and_all_categories(
    dataset: list[dict[str, Any]],
) -> None:
    assert len(dataset) >= 20
    ids = [case["id"] for case in dataset]
    assert len(ids) == len(set(ids))
    categories = {case["category"] for case in dataset}
    assert categories == {"normal", "complex", "invalid", "empty", "edge", "insufficient"}
    assert sum(1 for c in dataset if c["category"] == "normal") >= 4
    assert sum(1 for c in dataset if c["category"] == "complex") >= 4
    assert sum(1 for c in dataset if c["category"] == "insufficient") >= 4
    assert sum(1 for c in dataset if c["category"] == "invalid") >= 4
    assert sum(1 for c in dataset if c["category"] == "empty") >= 4
    assert sum(1 for c in dataset if c["category"] == "edge") >= 3

    valid_cases = [c for c in dataset if c["expected_outcome"] == "success"]
    rejected_cases = [c for c in dataset if c["expected_outcome"] == "rejected"]
    assert valid_cases and rejected_cases
    for case in valid_cases:
        expected = case["expected"]
        for key in (
            "research_keywords",
            "profile_keywords",
            "resume_keywords",
            "interview_keywords",
        ):
            assert expected[key], (case["id"], key)
        assert expected["expected_tools"], case["id"]
        assert "accuracy_threshold" in case["evaluation_criteria"]
    for case in rejected_cases:
        assert case["category"] in {"invalid", "empty"}
        assert case["evaluation_criteria"]["expected_validation_error"]


def test_dataset_fixture_references_exist(dataset: list[dict[str, Any]]) -> None:
    for case in dataset:
        raw = case["inputs"]
        fixture = raw.get("resume_fixture", "")
        if fixture:
            assert fixture in RESUME_TEXTS, (case["id"], fixture)
        for field in ("job_url", "github_url"):
            url = raw.get(field, "")
            if isinstance(url, str) and url.startswith("{fixture_base}"):
                page = url.replace("{fixture_base}", "")
                assert page in FIXTURE_PAGES, (case["id"], field, page)


def test_validate_dataset_rejects_duplicate_ids_and_missing_categories(
    dataset: list[dict[str, Any]],
) -> None:
    with pytest.raises(DatasetError, match="Duplicate case id"):
        evaluator.validate_dataset([*dataset, dataset[0]])
    with pytest.raises(DatasetError, match="unknown category"):
        bad = dict(dataset[0])
        bad["id"] = "X99"
        bad["category"] = "not-a-category"
        evaluator.validate_dataset([*dataset, bad])
    with pytest.raises(DatasetError, match="at least 20"):
        evaluator.validate_dataset(dataset[:3])


def test_select_cases_filters_deduplicates_and_limits(
    dataset: list[dict[str, Any]],
) -> None:
    selected = select_cases(dataset, case_ids=["N02", "N01", "N02"])
    assert [case["id"] for case in selected] == ["N01", "N02"]

    invalid = select_cases(dataset, categories=["invalid"])
    assert [case["id"] for case in invalid] == ["I01", "I02", "I03", "I04", "I05"]

    limited = select_cases(dataset, categories=["normal"], limit=2)
    assert [case["id"] for case in limited] == ["N01", "N02"]
    assert select_cases(dataset, limit=0) == []

    with pytest.raises(DatasetError, match="Unknown case id"):
        select_cases(dataset, case_ids=["missing"])
    with pytest.raises(DatasetError, match="Unknown category"):
        select_cases(dataset, categories=["unknown"])


# ---------------------------------------------------------------------------
# Preflight validation
# ---------------------------------------------------------------------------

def test_validation_mirrors_required_app_fields() -> None:
    inputs = build_case_inputs(
        {
            "inputs": {
                "resume_fixture": "fullstack",
                "job_url": "{fixture_base}/jobs/fullstack.html",
                "github_url": "{fixture_base}/github/alex.html",
                "personal_writeup": "I am Alex Morgan.",
                "groq_api_key": "test-key",
            }
        },
        "http://localhost:1234",
        for_live=True,
    )
    assert validate_inputs(inputs) == []
    assert inputs["job_url"] == "http://localhost:1234/jobs/fullstack.html"
    assert inputs["resume_bytes"].startswith(b"%PDF")

    broken = dict(inputs)
    broken["resume_bytes"] = b""
    broken["job_url"] = " "
    broken["github_url"] = ""
    broken["personal_writeup"] = "\n"
    broken["groq_api_key"] = ""
    errors = validate_inputs(broken)
    assert len(errors) == 1
    for label in (
        "PDF resume",
        "Job Posting URL",
        "GitHub Profile URL",
        "Personal Summary / Write-up",
        "Groq API Key",
    ):
        assert label in errors[0]


def test_invalid_and_empty_cases_are_rejected_without_workflow_calls(
    dataset: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_called(**kwargs: Any) -> Any:  # pragma: no cover - must not run
        raise AssertionError("Workflow must not be called for invalid input")

    monkeypatch.setattr(evaluator, "run_analysis_crew", fail_if_called)
    monkeypatch.setattr(evaluator, "run_generation_crew", fail_if_called)

    selected = [c for c in dataset if c["expected_outcome"] == "rejected"]
    results = [
        evaluate_case(case, fixture_base="http://localhost:9", live=True)
        for case in selected
    ]
    assert len(results) == 9
    for result, case in zip(results, selected):
        assert result["status"] == "rejected_as_expected", result
        assert result["workflow_executed"] is False
        fragment = case["evaluation_criteria"]["expected_validation_error"]
        assert any(fragment in error for error in result["validation_errors"])
        assert result["failed_checks"] == []


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------

def test_dry_run_makes_no_api_calls_and_writes_reports(
    dataset: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_called(**kwargs: Any) -> Any:  # pragma: no cover - must not run
        raise AssertionError("Dry run must not call the workflow")

    monkeypatch.setattr(evaluator, "run_analysis_crew", fail_if_called)
    monkeypatch.setattr(evaluator, "run_generation_crew", fail_if_called)

    output_dir = tmp_path / "reports"
    outcome = run_evaluation(dataset, live=False, output_dir=output_dir)

    summary = outcome["summary"]
    assert summary["scope"]["dataset_total_cases"] == len(dataset)
    assert summary["scope"]["executed_test_cases"] == 0
    assert summary["scope"]["planned_not_executed_cases"] == 15
    assert summary["counts"]["workflow_executed"] == 0
    assert summary["counts"]["rejected_as_expected"] == 9
    assert summary["counts"]["unexpected_outcomes"] == 0
    assert summary["metrics"]["answer_accuracy"] is None
    assert summary["metrics"]["task_completion_rate"] is None
    assert summary["metrics"]["validation_rejection_accuracy"] == 100.0
    assert summary["failed_cases"] == []
    assert any("dry run" in item.lower() for item in summary["recommendations"])

    assert all(count == 1 for count in outcome["execution_counts"].values())
    for suffix in ("json", "csv", "md"):
        assert (output_dir / f"evaluation_report.{suffix}").exists()
    saved = json.loads((output_dir / "evaluation_report.json").read_text())
    assert saved["summary"]["scope"]["selected_test_cases"] == len(dataset)
    markdown = (output_dir / "evaluation_report.md").read_text()
    assert "N/A" in markdown
    assert "Dry run" in markdown or "dry run" in markdown


# ---------------------------------------------------------------------------
# Live mode with fakes (no external APIs)
# ---------------------------------------------------------------------------

def test_fake_live_run_scores_outputs_and_writes_reports(
    dataset: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = _by_id(dataset)
    selected = [cases["N01"], cases["N02"]]
    counts = _install_fake_workflow(monkeypatch)
    state = counts["_state"]  # type: ignore[index]

    original_evaluate_case = evaluator.evaluate_case

    def evaluate_with_case_state(case: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        state["case"] = case
        return original_evaluate_case(case, **kwargs)

    monkeypatch.setattr(evaluator, "evaluate_case", evaluate_with_case_state)

    output_dir = tmp_path / "live"
    outcome = run_evaluation(
        selected,
        live=True,
        output_dir=output_dir,
        fixture_base="http://localhost:4321",
    )

    # Each selected case runs phase 1 and phase 2 exactly once.
    assert counts["analysis"] == 2
    assert counts["generation"] == 2
    assert outcome["execution_counts"] == {"N01": 1, "N02": 1}
    assert state["analysis_kwargs"]["job_posting_url"].startswith("http://localhost:4321/")
    assert "clarifications" in state["generation_kwargs"]

    summary = outcome["summary"]
    assert summary["counts"]["workflow_executed"] == 2
    assert summary["counts"]["successful_executions"] == 2
    assert summary["counts"]["failed_executions"] == 0
    assert summary["metrics"] == {
        "task_completion_rate": 100.0,
        "answer_accuracy": 100.0,
        "tool_usage_accuracy": 0.0,
        "failure_rate": 0.0,
        "validation_rejection_accuracy": None,
    }
    assert summary["task_counts"] == {
        "completed_tasks": 8,
        "evaluated_tasks": 8,
        "correct_task_outputs": 8,
        "evaluated_task_outputs": 8,
    }

    # Fake workflow made no tool calls, so expected tools are missing.
    tools = summary["tool_counts"]
    assert tools == {
        "total_calls": 0,
        "failed_calls": 0,
        "correct_selections": 0,
        "evaluated_selections": 4,
    }
    performance = summary["performance"]
    assert performance["total_llm_calls"] == 0
    assert performance["successful_llm_calls"] == 0
    assert performance["failed_llm_calls"] == 0
    assert performance["api_failures"] == 0
    assert performance["input_tokens"] is None
    assert performance["output_tokens"] is None
    assert performance["total_tokens"] is None

    # Missing expected tools make the cases "partially incorrect" in the report.
    assert {item["case_id"] for item in summary["failed_cases"]} == {"N01", "N02"}
    assert all(
        any("Missing expected tool" in reason for reason in item["reasons"])
        for item in summary["failed_cases"]
    )

    # Reports exist and contain the executed scope.
    json_path = output_dir / "evaluation_report.json"
    csv_path = output_dir / "evaluation_report.csv"
    md_path = output_dir / "evaluation_report.md"
    assert json_path.exists() and csv_path.exists() and md_path.exists()
    saved = json.loads(json_path.read_text())
    assert len(saved["cases"]) == 2
    # Reports keep basic per-case metrics only (no agent/check breakdowns).
    assert set(saved["cases"][0]) == {
        "case_id", "name", "category", "expected_outcome", "status",
        "workflow_executed", "dry_run", "execution_time_seconds",
        "task_completion_pct", "task_accuracy_correct",
        "task_accuracy_evaluated", "tool_usage_accuracy", "tool_calls",
        "failed_tool_calls", "llm_calls_successful", "llm_calls_failed",
        "input_tokens", "output_tokens", "total_tokens", "validation_errors",
        "error", "failed_checks",
    }
    assert "outputs" not in saved["cases"][0]
    assert "agents" not in saved["summary"]
    markdown = md_path.read_text()
    assert "Answer / task accuracy | 100.00%" in markdown
    assert "Overall quality" not in markdown
    assert "N01" in markdown and "N02" in markdown
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["case_id"] == "N01"
    assert rows[0]["status"] == "completed"
    assert rows[0]["task_accuracy_evaluated"] == "4"
    assert "Missing expected tool" in rows[0]["failed_checks"]


def test_duplicate_selected_case_is_executed_only_once(
    dataset: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _by_id(dataset)["N01"]
    counts = _install_fake_workflow(monkeypatch)
    state = counts["_state"]  # type: ignore[index]
    state["case"] = case

    outcome = run_evaluation(
        [case, case],  # duplicate input entries
        live=True,
        output_dir=tmp_path / "dedupe",
        fixture_base="http://localhost:4321",
    )
    assert counts["analysis"] == 1
    assert counts["generation"] == 1
    assert outcome["execution_counts"] == {"N01": 1}
    assert len(outcome["cases"]) == 1


def test_rejected_cases_never_reach_workflow_in_live_mode(
    dataset: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_called(**kwargs: Any) -> Any:  # pragma: no cover - must not run
        raise AssertionError("Workflow must not be called for rejected cases")

    monkeypatch.setattr(evaluator, "run_analysis_crew", fail_if_called)
    monkeypatch.setattr(evaluator, "run_generation_crew", fail_if_called)
    cases = _by_id(dataset)
    selected = [cases["I01"], cases["E01"], cases["I05"]]
    outcome = run_evaluation(
        selected, live=True, output_dir=tmp_path / "rejected",
        fixture_base="http://localhost:4321",
    )
    summary = outcome["summary"]
    assert summary["counts"]["workflow_executed"] == 0
    assert summary["counts"]["rejected_as_expected"] == 3
    assert summary["scope"]["planned_not_executed_cases"] == 0
    assert summary["metrics"]["answer_accuracy"] is None
    assert all(r["status"] == "rejected_as_expected" for r in outcome["cases"])


def test_missing_groq_key_rejects_valid_case_before_api(
    dataset: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_called(**kwargs: Any) -> Any:  # pragma: no cover - must not run
        raise AssertionError("Workflow must not be called without a Groq key")

    monkeypatch.setattr(evaluator, "run_analysis_crew", fail_if_called)
    monkeypatch.setattr(evaluator, "run_generation_crew", fail_if_called)
    monkeypatch.setattr(evaluator, "get_env", lambda name: "")
    case = _by_id(dataset)["N01"]
    outcome = run_evaluation(
        [case], live=True, output_dir=tmp_path / "nokey",
        fixture_base="http://localhost:4321",
    )
    summary = outcome["summary"]
    result = outcome["cases"][0]
    assert result["status"] == "unexpected_rejection"
    assert result["workflow_executed"] is False
    assert summary["counts"]["unexpected_outcomes"] == 1
    assert summary["counts"]["validation_false_rejections"] == 1
    assert summary["scope"]["executed_test_cases"] == 0
    assert any("rejected before execution" in item for item in summary["recommendations"])


def test_workflow_exception_is_recorded_as_failed_execution(
    dataset: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(**kwargs: Any) -> Any:
        raise RuntimeError("simulated API outage")

    monkeypatch.setattr(evaluator, "run_analysis_crew", boom)
    monkeypatch.setattr(evaluator, "run_generation_crew", boom)
    case = _by_id(dataset)["N01"]
    outcome = run_evaluation(
        [case], live=True, output_dir=tmp_path / "failure",
        fixture_base="http://localhost:4321",
    )
    summary = outcome["summary"]
    result = outcome["cases"][0]
    assert result["status"] == "failed"
    assert result["workflow_executed"] is True
    assert "simulated API outage" in (result["error"] or "")
    assert summary["counts"]["failed_executions"] == 1
    assert summary["metrics"]["failure_rate"] == 100.0
    assert summary["metrics"]["task_completion_rate"] is None
    assert summary["metrics"]["answer_accuracy"] is None
    assert summary["failed_cases"][0]["case_id"] == "N01"
    assert any("API" in item or "failed" in item for item in summary["recommendations"])


def test_cli_dry_run_and_list_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert evaluator.main(["--list-cases"]) == 0
    output = capsys.readouterr().out
    assert "Dataset: 24 cases" in output
    assert "insufficient: 4" in output

    code = evaluator.main(["--output-dir", str(tmp_path / "cli"), "--limit", "3"])
    assert code == 0
    output = capsys.readouterr().out
    assert "DRY RUN" in output
    assert "Report (json):" in output
    saved = json.loads(
        (tmp_path / "cli" / "evaluation_report.json").read_text()
    )
    # --limit 3 must actually restrict the evaluated selection, not just
    # change the printed banner.
    assert saved["summary"]["scope"]["selected_test_cases"] == 3
    assert saved["summary"]["scope"]["dataset_total_cases"] == 24

    code = evaluator.main(
        [
            "--case-id",
            "N01",
            "--case-id",
            "I01",
            "--output-dir",
            str(tmp_path / "selected"),
        ]
    )
    assert code == 0
    saved = json.loads(
        (tmp_path / "selected" / "evaluation_report.json").read_text()
    )
    assert saved["summary"]["scope"]["selected_case_ids"] == ["N01", "I01"]
    assert [case["case_id"] for case in saved["cases"]] == ["N01", "I01"]

    assert evaluator.main(["--case-id", "does-not-exist"]) == 2
    assert "Selection error" in capsys.readouterr().err
