#!/usr/bin/env python3
"""Command-line runner for the Crew Resume Agent evaluation system.

The evaluator is completely separate from the Streamlit app. It:

1. loads the JSON test dataset (``evaluation/test_dataset.json``),
2. validates required inputs *before* any API call,
3. runs the existing two-phase workflow once per selected valid case
   (only in ``--live`` mode),
4. traces LLM calls, tokens, tools, tasks, and timing,
5. scores each agent, tool usage, clarifier behavior, and output quality,
6. writes JSON, CSV, and Markdown reports.

By default it runs in **dry-run** mode: it validates the dataset and reports
which inputs would be rejected, without calling Groq, Serper, or any other
API. Use ``--live`` explicitly to execute real workflow runs.

Examples
--------
Dry run (safe, no API calls)::

    uv run python -m evaluation.evaluator

One real case::

    uv run python -m evaluation.evaluator --live --case-id N01 \\
        --output-dir evaluation/reports/smoke_live

A few cases (mind Groq's free-tier rate limits)::

    uv run python -m evaluation.evaluator --live --limit 2
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from crew_resume_agent.config import get_env
from crew_resume_agent.crew import run_analysis_crew, run_generation_crew
from crew_resume_agent.workflow import _remove_file, _write_temp_resume

from .agent_evaluator import evaluate_agent_outputs, evaluate_clarifier
from .fixtures import FixtureServer, build_resume_pdf
from .metrics import AGENT_OUTPUT_KEYS, compute_performance
from .report_generator import build_summary, write_reports
from .tool_evaluator import evaluate_tools
from .tracer import TraceCollector


EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = EVALUATION_DIR / "test_dataset.json"
DEFAULT_OUTPUT_DIR = EVALUATION_DIR / "reports"

ALLOWED_CATEGORIES = ("normal", "complex", "invalid", "empty", "edge", "insufficient")
MIN_DATASET_CASES = 20
REQUIRED_CASE_KEYS = (
    "id",
    "name",
    "category",
    "description",
    "inputs",
    "expected_outcome",
    "expected",
    "evaluation_criteria",
)
EXPECTED_ROLES = set(AGENT_OUTPUT_KEYS)


class DatasetError(ValueError):
    """Raised when the evaluation dataset is malformed."""


# ---------------------------------------------------------------------------
# Dataset loading and validation
# ---------------------------------------------------------------------------

def _is_nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_keyword_groups(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    for group in value:
        if not isinstance(group, list) or not group:
            return False
        if not all(_is_nonempty_text(term) for term in group):
            return False
    return True


def validate_dataset(cases: Any) -> list[dict[str, Any]]:
    """Check the dataset structure and return it as a list of case dicts."""
    if not isinstance(cases, list):
        raise DatasetError("Dataset must be a JSON list of test cases.")
    if len(cases) < MIN_DATASET_CASES:
        raise DatasetError(
            f"Dataset must contain at least {MIN_DATASET_CASES} cases; found {len(cases)}."
        )

    seen_ids: set[str] = set()
    categories: set[str] = set()
    for index, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise DatasetError(f"Case #{index} must be a JSON object.")
        missing_keys = [key for key in REQUIRED_CASE_KEYS if key not in case]
        if missing_keys:
            raise DatasetError(
                f"Case #{index} is missing required keys: {', '.join(missing_keys)}"
            )
        case_id = case["id"]
        if not _is_nonempty_text(case_id):
            raise DatasetError(f"Case #{index} has an empty or invalid id.")
        if case_id in seen_ids:
            raise DatasetError(f"Duplicate case id: {case_id!r}")
        seen_ids.add(case_id)

        category = case["category"]
        if category not in ALLOWED_CATEGORIES:
            raise DatasetError(
                f"Case {case_id}: unknown category {category!r}. "
                f"Allowed: {', '.join(ALLOWED_CATEGORIES)}"
            )
        categories.add(category)

        if case["expected_outcome"] not in ("success", "rejected"):
            raise DatasetError(
                f"Case {case_id}: expected_outcome must be 'success' or 'rejected'."
            )
        if not isinstance(case["inputs"], dict):
            raise DatasetError(f"Case {case_id}: inputs must be an object.")
        if not isinstance(case["expected"], dict):
            raise DatasetError(f"Case {case_id}: expected must be an object.")
        if not isinstance(case["evaluation_criteria"], dict):
            raise DatasetError(f"Case {case_id}: evaluation_criteria must be an object.")

        expected = case["expected"]
        if case["expected_outcome"] == "success":
            for key in (
                "research_keywords",
                "profile_keywords",
                "resume_keywords",
                "interview_keywords",
            ):
                if not _is_keyword_groups(expected.get(key)):
                    raise DatasetError(
                        f"Case {case_id}: expected.{key} must be a non-empty list of "
                        "non-empty keyword groups."
                    )
            expected_tools = expected.get("expected_tools")
            if expected_tools is not None:
                if not isinstance(expected_tools, list):
                    raise DatasetError(f"Case {case_id}: expected.expected_tools must be a list.")
                for item in expected_tools:
                    if not isinstance(item, dict):
                        raise DatasetError(
                            f"Case {case_id}: each expected tool must be an object."
                        )
                    if item.get("agent") not in EXPECTED_ROLES:
                        raise DatasetError(
                            f"Case {case_id}: unknown expected-tool agent {item.get('agent')!r}."
                        )
                    if not _is_nonempty_text(item.get("tool")):
                        raise DatasetError(
                            f"Case {case_id}: expected tool entry needs a tool name."
                        )
        else:
            fragment = case["evaluation_criteria"].get("expected_validation_error")
            if not _is_nonempty_text(fragment):
                raise DatasetError(
                    f"Case {case_id}: rejected cases need "
                    "evaluation_criteria.expected_validation_error."
                )

    missing_categories = [c for c in ALLOWED_CATEGORIES if c not in categories]
    if missing_categories:
        raise DatasetError(
            "Dataset does not cover every required category: "
            + ", ".join(missing_categories)
        )
    return cases


def load_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    """Load and validate the evaluation dataset from a JSON file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetError(f"Dataset file not found: {dataset_path}")
    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Dataset is not valid JSON: {exc}") from exc
    return validate_dataset(raw)


def select_cases(
    cases: Sequence[dict[str, Any]],
    *,
    case_ids: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filter dataset cases while preserving order and removing duplicates."""
    by_id = {case["id"]: case for case in cases}
    selected_ids: list[str] | None = None
    if case_ids:
        selected_ids = []
        for raw_id in case_ids:
            case_id = str(raw_id).strip()
            if case_id not in by_id:
                raise DatasetError(f"Unknown case id: {case_id!r}")
            if case_id not in selected_ids:
                selected_ids.append(case_id)

    category_filter = {str(category).strip().lower() for category in (categories or [])}
    unknown_categories = category_filter - set(ALLOWED_CATEGORIES)
    if unknown_categories:
        raise DatasetError(
            "Unknown category filter: " + ", ".join(sorted(unknown_categories))
        )

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for case in cases:
        case_id = case["id"]
        if case_id in seen:
            continue
        if selected_ids is not None and case_id not in selected_ids:
            continue
        if category_filter and case["category"] not in category_filter:
            continue
        selected.append(case)
        seen.add(case_id)

    if limit is not None:
        if limit < 0:
            raise DatasetError("--limit must be zero or greater.")
        selected = selected[:limit]
    return selected


# ---------------------------------------------------------------------------
# Input preparation and preflight validation
# ---------------------------------------------------------------------------

def _resolve_fixture_url(value: Any, fixture_base: str) -> str:
    return str(value or "").replace("{fixture_base}", fixture_base.rstrip("/"))


def build_case_inputs(
    case: dict[str, Any], fixture_base: str, *, for_live: bool
) -> dict[str, Any]:
    """Turn a dataset case into the same inputs dictionary the app uses."""
    raw = case.get("inputs", {}) or {}

    resume_fixture = str(raw.get("resume_fixture") or "")
    resume_bytes = build_resume_pdf(resume_fixture) if resume_fixture else b""

    raw_key = raw.get("groq_api_key")
    if raw_key is None:
        groq_api_key = ""
    else:
        key_text = str(raw_key)
        if key_text.startswith("env:"):
            env_name = key_text.split(":", 1)[1].strip() or "GROQ_API_KEY"
            groq_api_key = get_env(env_name)
            if not groq_api_key and not for_live:
                # Dry-run does not need a real key; a placeholder lets us still
                # validate every other field. Live mode requires the real key.
                groq_api_key = "dry-run-placeholder"
        else:
            groq_api_key = key_text

    answers = raw.get("clarification_answers") or []
    if not isinstance(answers, list):
        answers = []

    return {
        "resume_fixture": resume_fixture,
        "resume_bytes": resume_bytes,
        "resume_name": f"{resume_fixture or 'missing'}.pdf",
        "job_url": _resolve_fixture_url(raw.get("job_url"), fixture_base).strip(),
        "github_url": _resolve_fixture_url(raw.get("github_url"), fixture_base).strip(),
        "personal_writeup": str(raw.get("personal_writeup") or "").strip(),
        "clarification_answers": [str(answer) for answer in answers],
        "groq_api_key": str(groq_api_key or "").strip(),
    }


def validate_inputs(inputs: dict[str, Any]) -> list[str]:
    """Mirror the Streamlit app's required-field validation.

    The app requires a PDF resume, job posting URL, GitHub URL, personal
    write-up, and Groq API key. We also reject a zero-byte resume upload.
    Returns a list with one friendly message, or an empty list when valid.
    """
    missing: list[str] = []
    if not inputs.get("resume_bytes"):
        missing.append("PDF resume")
    if not str(inputs.get("job_url") or "").strip():
        missing.append("Job Posting URL")
    if not str(inputs.get("github_url") or "").strip():
        missing.append("GitHub Profile URL")
    if not str(inputs.get("personal_writeup") or "").strip():
        missing.append("Personal Summary / Write-up")
    if not str(inputs.get("groq_api_key") or "").strip():
        missing.append("Groq API Key")
    if not missing:
        return []
    return ["Please provide: " + ", ".join(missing)]


def _inputs_summary(inputs: dict[str, Any]) -> dict[str, Any]:
    """Record safe metadata about inputs without storing the API key."""
    try:
        import pymupdf

        doc = pymupdf.open(stream=inputs.get("resume_bytes") or b"", filetype="pdf")
        pages = doc.page_count
        doc.close()
    except Exception:
        pages = None
    return {
        "resume_fixture": inputs.get("resume_fixture"),
        "resume_bytes": len(inputs.get("resume_bytes") or b""),
        "resume_pages": pages,
        "job_url": inputs.get("job_url"),
        "github_url": inputs.get("github_url"),
        "personal_writeup_chars": len(str(inputs.get("personal_writeup") or "")),
        "clarification_answers": len(inputs.get("clarification_answers") or []),
        "has_groq_api_key": bool(inputs.get("groq_api_key")),
    }


# ---------------------------------------------------------------------------
# Workflow execution (one run per case)
# ---------------------------------------------------------------------------

def _clarifications_for(
    case: dict[str, Any], questions: Sequence[Any]
) -> list[dict[str, str]]:
    """Pair clarifier questions with the case's pre-written test answers."""
    answers = list((case.get("inputs") or {}).get("clarification_answers") or [])
    clarifications: list[dict[str, str]] = []
    for index, question in enumerate(questions):
        answer = str(answers[index]) if index < len(answers) else ""
        clarifications.append({"question": str(question), "answer": answer})
    return clarifications


def _extract_generation(generated: Any) -> tuple[str, str]:
    if isinstance(generated, dict):
        return str(generated.get("tailored") or ""), str(generated.get("interview") or "")
    if isinstance(generated, (tuple, list)):
        tailored = str(generated[0]) if len(generated) > 0 and generated[0] else ""
        interview = str(generated[1]) if len(generated) > 1 and generated[1] else ""
        return tailored, interview
    return "", ""


def _run_live_workflow(case: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    """Run phase 1 and phase 2 once for one case while tracing everything."""
    os.environ["CREWAI_TOOLS_ALLOWED_PRIVATE_HOSTS"] = "localhost"

    analysis: dict[str, Any] = {}
    tailored_resume = ""
    interview_materials = ""
    questions: list[str] = []
    clarifications: list[dict[str, str]] = []
    error: str | None = None
    elapsed = 0.0
    tracer = TraceCollector()

    try:
        temp_path: str | None = _write_temp_resume(inputs["resume_bytes"])
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "analysis": {},
            "tailored": "",
            "interview": "",
            "questions": [],
            "clarifications": [],
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed": 0.0,
            "trace": tracer.snapshot(),
        }

    started = time.perf_counter()
    try:
        with tracer:
            try:
                raw_analysis = run_analysis_crew(
                    job_posting_url=inputs["job_url"],
                    github_url=inputs["github_url"],
                    personal_writeup=inputs["personal_writeup"],
                    resume_file_path=temp_path,
                    groq_api_key=inputs["groq_api_key"],
                )
                if isinstance(raw_analysis, dict):
                    analysis = raw_analysis
                questions = [str(q) for q in (analysis.get("questions") or [])]
                clarifications = _clarifications_for(case, questions)

                generated = run_generation_crew(
                    research_output=str(analysis.get("research") or ""),
                    profile_output=str(analysis.get("profile") or ""),
                    clarifications=clarifications,
                    resume_file_path=temp_path,
                    groq_api_key=inputs["groq_api_key"],
                )
                tailored_resume, interview_materials = _extract_generation(generated)
            except Exception as exc:  # noqa: BLE001 - recorded as a failed execution
                error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # pragma: no cover - tracer setup/teardown failure
        error = error or f"{type(exc).__name__}: {exc}"
    finally:
        elapsed = time.perf_counter() - started
        _remove_file(temp_path)

    # TraceCollector.__exit__ has flushed all async handlers by this point.
    return {
        "analysis": analysis,
        "tailored": tailored_resume,
        "interview": interview_materials,
        "questions": questions,
        "clarifications": clarifications,
        "error": error,
        "elapsed": elapsed,
        "trace": tracer.snapshot(),
    }


# ---------------------------------------------------------------------------
# Per-case evaluation
# ---------------------------------------------------------------------------

def _outputs_by_role(analysis: dict[str, Any], tailored: str, interview: str) -> dict[str, str]:
    by_key = {
        "research": str(analysis.get("research") or ""),
        "profile": str(analysis.get("profile") or ""),
        "tailored": str(tailored or ""),
        "interview": str(interview or ""),
    }
    return {role: by_key[key] for role, key in AGENT_OUTPUT_KEYS.items()}


def _build_failed_checks(
    agent_checks: dict[str, Any],
    tool_eval: dict[str, Any] | None,
    clarifier_eval: dict[str, Any] | None,
) -> list[str]:
    failed: list[str] = []
    for role, check in agent_checks.items():
        if not check.get("task_completed"):
            failed.append(f"Task not completed: {role}")
        if not check.get("accuracy_correct"):
            failed.append(
                f"Accuracy: {role} matched "
                f"{check.get('keyword_groups_matched', 0)}/"
                f"{check.get('keyword_groups_total', 0)} keyword groups "
                f"(coverage {float(check.get('keyword_coverage', 0.0)) * 100:.1f}%, "
                f"threshold {float(check.get('accuracy_threshold', 0.0)) * 100:.0f}%)"
            )
        if check.get("hallucination_count"):
            terms = ", ".join(check.get("hallucination_terms") or [])
            failed.append(f"Possible unsupported claim(s) in {role}: {terms}")

    if tool_eval:
        for missing in tool_eval.get("missing_expected", []):
            failed.append(
                f"Missing expected tool: {missing.get('agent')} -> {missing.get('tool')}"
            )
        for call in tool_eval.get("calls", []):
            if not call.get("correct_selection"):
                reasons = "; ".join(call.get("reasons") or []) or "incorrect selection"
                failed.append(
                    f"Incorrect tool call: {call.get('agent')} -> "
                    f"{call.get('tool')} ({reasons})"
                )

    if clarifier_eval and not clarifier_eval.get("passed"):
        failed.append(
            "Clarifier check failed: "
            + (clarifier_eval.get("reason") or "unexpected question behavior")
        )
    return failed


def _rejected_result(
    case: dict[str, Any],
    inputs: dict[str, Any],
    inputs_summary: dict[str, Any],
    validation_errors: list[str],
) -> dict[str, Any]:
    criteria = case.get("evaluation_criteria") or {}
    expected_outcome = case.get("expected_outcome")
    if expected_outcome == "rejected":
        fragment = str(criteria.get("expected_validation_error") or "")
        joined = " ".join(validation_errors)
        passed = not fragment or fragment.lower() in joined.lower()
        status = "rejected_as_expected" if passed else "unexpected_validation_reason"
        failed_checks: list[str] = []
        if not passed:
            failed_checks = [
                f"Expected validation message containing {fragment!r}; got {joined!r}"
            ]
        return {
            "case_id": case["id"],
            "name": case["name"],
            "category": case["category"],
            "description": case.get("description", ""),
            "expected_outcome": expected_outcome,
            "status": status,
            "workflow_executed": False,
            "dry_run": False,
            "execution_time_seconds": 0.0,
            "validation_errors": validation_errors,
            "error": None,
            "failed_checks": failed_checks,
            "inputs_summary": inputs_summary,
            "outputs": {},
            "clarifier_questions": [],
            "clarifications": [],
            "checks": {
                "validation": {
                    "errors": validation_errors,
                    "expected_fragment": fragment,
                    "passed": passed,
                }
            },
            "performance": {},
        }

    return {
        "case_id": case["id"],
        "name": case["name"],
        "category": case["category"],
        "description": case.get("description", ""),
        "expected_outcome": expected_outcome,
        "status": "unexpected_rejection",
        "workflow_executed": False,
        "dry_run": False,
        "execution_time_seconds": 0.0,
        "validation_errors": validation_errors,
        "error": "; ".join(validation_errors),
        "failed_checks": list(validation_errors),
        "inputs_summary": inputs_summary,
        "outputs": {},
        "clarifier_questions": [],
        "clarifications": [],
        "checks": {
            "validation": {
                "errors": validation_errors,
                "expected_fragment": None,
                "passed": False,
            }
        },
        "performance": {},
    }


def _dry_run_result(
    case: dict[str, Any], inputs_summary: dict[str, Any], validation_errors: list[str]
) -> dict[str, Any]:
    if validation_errors:
        return _rejected_result(case, {}, inputs_summary, validation_errors)
    return {
        "case_id": case["id"],
        "name": case["name"],
        "category": case["category"],
        "description": case.get("description", ""),
        "expected_outcome": case.get("expected_outcome"),
        "status": "not_executed",
        "workflow_executed": False,
        "dry_run": True,
        "execution_time_seconds": 0.0,
        "validation_errors": [],
        "error": None,
        "failed_checks": [],
        "inputs_summary": inputs_summary,
        "outputs": {},
        "clarifier_questions": [],
        "clarifications": [],
        "checks": {
            "validation": {"errors": [], "expected_fragment": None, "passed": True}
        },
        "performance": {},
    }


def evaluate_case(
    case: dict[str, Any], *, fixture_base: str, live: bool
) -> dict[str, Any]:
    """Evaluate a single case, rejecting invalid inputs before any API call."""
    expected_outcome = case.get("expected_outcome")
    inputs = build_case_inputs(case, fixture_base, for_live=live)
    inputs_summary = _inputs_summary(inputs)
    validation_errors = validate_inputs(inputs)

    if validation_errors:
        return _rejected_result(case, inputs, inputs_summary, validation_errors)
    if not live:
        return _dry_run_result(case, inputs_summary, validation_errors)

    workflow = _run_live_workflow(case, inputs)
    analysis = workflow["analysis"]
    tailored = workflow["tailored"]
    interview = workflow["interview"]
    error = workflow["error"]
    trace = workflow["trace"]

    outputs_by_key = {
        "research": str(analysis.get("research") or ""),
        "profile": str(analysis.get("profile") or ""),
        "tailored": tailored,
        "interview": interview,
    }
    outputs_by_role = _outputs_by_role(analysis, tailored, interview)
    expected = case.get("expected") or {}
    expected_tools = expected.get("expected_tools") or []

    tool_eval = evaluate_tools(expected_tools, trace.get("tool_calls", []), outputs_by_role)

    has_any_output = any(text.strip() for text in outputs_by_role.values())
    if has_any_output:
        agent_eval = evaluate_agent_outputs(
            case, outputs_by_role, tool_eval, trace.get("tasks", [])
        )
        agent_checks = agent_eval["agents"]
    else:
        agent_checks = {}

    clarifier_eval = evaluate_clarifier(case, workflow["questions"])
    performance = compute_performance(trace, workflow["elapsed"])
    failed_checks = _build_failed_checks(agent_checks, tool_eval, clarifier_eval)
    if error:
        failed_checks.insert(0, error)

    status = "completed" if error is None else "failed"
    return {
        "case_id": case["id"],
        "name": case["name"],
        "category": case["category"],
        "description": case.get("description", ""),
        "expected_outcome": expected_outcome,
        "status": status,
        "workflow_executed": True,
        "dry_run": False,
        "execution_time_seconds": round(float(workflow["elapsed"]), 4),
        "validation_errors": [],
        "error": error,
        "failed_checks": failed_checks,
        "inputs_summary": inputs_summary,
        "outputs": outputs_by_key,
        "clarifier_questions": workflow["questions"],
        "clarifications": workflow["clarifications"],
        "checks": {
            "validation": {"errors": [], "expected_fragment": None, "passed": True},
            "tools": tool_eval,
            "agents": agent_checks,
            "clarifier": clarifier_eval,
        },
        "performance": performance,
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_evaluation(
    cases: Sequence[dict[str, Any]],
    *,
    live: bool = False,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    fixture_base: str | None = None,
    dataset_total_cases: int | None = None,
) -> dict[str, Any]:
    """Evaluate the selected cases and write all reports.

    Each case id is executed at most once in this run, even if it is passed
    multiple times. ``dataset_total_cases`` can be supplied when ``cases`` is
    already a filtered subset so the report still shows the full dataset size.
    Returns ``{"summary", "cases", "report_paths"}``.
    """
    selected_cases = select_cases(cases)
    cache: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    execution_counts: dict[str, int] = {}

    def evaluate_once(case: dict[str, Any], base: str) -> dict[str, Any]:
        case_id = case["id"]
        if case_id in cache:
            return copy.deepcopy(cache[case_id])
        execution_counts[case_id] = execution_counts.get(case_id, 0) + 1
        result = evaluate_case(case, fixture_base=base, live=live)
        cache[case_id] = copy.deepcopy(result)
        return result

    if fixture_base is not None:
        for case in selected_cases:
            results.append(evaluate_once(case, fixture_base))
    elif live:
        with FixtureServer() as server:
            for case in selected_cases:
                results.append(evaluate_once(case, server.base_url))
    else:
        # Dry-run never contacts the fixture server; URLs are only resolved
        # for the input summary.
        for case in selected_cases:
            results.append(evaluate_once(case, "http://localhost:0"))

    summary = build_summary(
        results,
        dataset_total_cases=(
            dataset_total_cases if dataset_total_cases is not None else len(cases)
        ),
        selected_case_ids=[case["id"] for case in selected_cases],
    )
    report_paths = write_reports(summary, results, output_dir)
    return {
        "summary": summary,
        "cases": results,
        "report_paths": report_paths,
        "execution_counts": execution_counts,
    }


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.evaluator",
        description=(
            "Evaluate the Crew Resume Agent with deterministic checks. "
            "Runs in dry-run mode unless --live is given."
        ),
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH),
        help=f"Path to the test dataset JSON (default: {DEFAULT_DATASET_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory for JSON/CSV/Markdown reports (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Run the real CrewAI workflow for each selected valid case. "
            "Calls Groq and possibly Serper APIs. Without this flag, only "
            "preflight validation and planning are performed."
        ),
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        default=[],
        help="Evaluate only this case id (repeatable, e.g. --case-id N01).",
    )
    parser.add_argument(
        "--category",
        action="append",
        dest="categories",
        default=[],
        help="Evaluate only cases in this category (repeatable).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate at most N selected cases (useful for API-quota safety).",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print the dataset summary and exit without running or writing reports.",
    )
    return parser


def _print_dataset_overview(cases: Sequence[dict[str, Any]]) -> None:
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    print(f"Dataset: {len(cases)} cases")
    for category in ALLOWED_CATEGORIES:
        print(f"  {category}: {counts.get(category, 0)}")
    for case in cases:
        print(
            f"  {case['id']:<4} [{case['category']:<12}] "
            f"expect={case['expected_outcome']:<8} {case['name']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        dataset = load_dataset(args.dataset)
    except DatasetError as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return 2

    if args.list_cases:
        _print_dataset_overview(dataset)
        return 0

    try:
        selected = select_cases(
            dataset,
            case_ids=args.case_ids,
            categories=args.categories,
            limit=args.limit,
        )
    except DatasetError as exc:
        print(f"Selection error: {exc}", file=sys.stderr)
        return 2

    mode = "LIVE" if args.live else "DRY RUN (no API calls; use --live to execute)"
    print(f"Evaluation mode: {mode}")
    print(
        f"Selected {len(selected)} of {len(dataset)} dataset cases "
        f"(output: {args.output_dir})"
    )
    if args.live and len(selected) > 2:
        print(
            "Note: live runs call Groq for every selected valid case. "
            "Groq's free tier allows about 10 requests/minute and 100 requests/day; "
            "use --limit or --case-id for small smoke runs."
        )
    if args.live and selected:
        missing_env = []
        if not get_env("GROQ_API_KEY"):
            missing_env.append("GROQ_API_KEY")
        if not get_env("SERPER_API_KEY"):
            missing_env.append("SERPER_API_KEY")
        if missing_env:
            print(
                "Warning: missing environment variable(s): "
                + ", ".join(missing_env)
                + ". Valid cases using the env key will be rejected before execution."
            )

    try:
        outcome = run_evaluation(
            selected,
            live=args.live,
            output_dir=args.output_dir,
            fixture_base=None,
            dataset_total_cases=len(dataset),
        )
    except DatasetError as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return 2

    summary = outcome["summary"]
    scope = summary["scope"]
    print(
        f"Evaluated {scope['selected_test_cases']} selected cases: "
        f"{scope['executed_test_cases']} workflow execution(s), "
        f"{scope['planned_not_executed_cases']} not executed (dry run), "
        f"{summary['counts']['rejected_as_expected']} expected rejection(s)."
    )
    if scope["executed_test_cases"]:
        def _pct(value: Any) -> str:
            return "N/A" if value is None else f"{value}%"

        print(
            "Task completion rate: "
            f"{_pct(summary['metrics']['task_completion_rate'])} | "
            f"Answer accuracy: {_pct(summary['metrics']['answer_accuracy'])} | "
            f"Tool usage accuracy: {_pct(summary['metrics']['tool_usage_accuracy'])}"
        )
    else:
        print("No live workflow executions in this run; accuracy metrics are N/A.")
    for label, path in outcome["report_paths"].items():
        print(f"Report ({label}): {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
