"""Tests for the PDF tool, local fixture server, and tool-usage scoring."""

from __future__ import annotations

import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from crew_resume_agent.tools import ReadResumePDFTool
from evaluation.fixtures import FixtureServer, build_resume_pdf
from evaluation.tool_evaluator import canonical_tool_name, evaluate_tools


# ---------------------------------------------------------------------------
# Real local tools and fixtures
# ---------------------------------------------------------------------------

def test_read_resume_pdf_tool_extracts_fixture_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "resume.pdf"
    pdf_path.write_bytes(build_resume_pdf("fullstack"))

    text = ReadResumePDFTool(pdf_path=str(pdf_path))._run()

    for term in ("ALEX MORGAN", "Python", "TypeScript", "FastAPI", "BrightCart", "38%"):
        assert term in text
    assert "PostgreSQL" in text


def test_build_resume_pdf_handles_unicode_and_empty() -> None:
    pdf_bytes = build_resume_pdf("unicode")
    assert pdf_bytes.startswith(b"%PDF")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
        path = Path(handle.name)
    try:
        path.write_bytes(pdf_bytes)
        extracted = ReadResumePDFTool(pdf_path=str(path))._run()
        assert "RENÉE O'CONNOR-MÜLLER" in extracted
        assert "Zürich Insurance" in extracted
    finally:
        path.unlink(missing_ok=True)

    assert build_resume_pdf("") == b""
    with pytest.raises(KeyError):
        build_resume_pdf("unknown-fixture-name")


def test_fixture_server_serves_pages_and_returns_404() -> None:
    with FixtureServer() as server:
        assert server.base_url.startswith("http://localhost:")

        with urllib.request.urlopen(server.base_url + "/jobs/fullstack.html", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
        assert "BrightLane" in body
        assert "PostgreSQL" in body

        with urllib.request.urlopen(server.base_url + "/github/alex.html", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
        assert "Alex Morgan" in body
        assert "openbudget" in body

        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(server.base_url + "/does-not-exist", timeout=5)
        assert excinfo.value.code == 404
        excinfo.value.close()


# ---------------------------------------------------------------------------
# Tool-name normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("Scrape website", "scrape"),
        ("ScrapeWebsiteTool", "scrape"),
        ("WebsiteSearchTool", "scrape"),
        ("Search the internet with Serper", "search"),
        ("SerperDevTool", "search"),
        ("search", "search"),
        ("Read Resume PDF", "read_resume"),
        ("read_resume", "read_resume"),
        ("Search a PDF's content", "semantic_search"),
        ("PDFSearchTool", "semantic_search"),
        ("semantic_search", "semantic_search"),
        ("custom_tool", "custom_tool"),
        ("", "unknown"),
    ],
)
def test_canonical_tool_names(raw_name: str, expected: str) -> None:
    assert canonical_tool_name(raw_name) == expected


# ---------------------------------------------------------------------------
# Tool usage evaluation
# ---------------------------------------------------------------------------

def _call(
    agent: str,
    tool: str,
    *,
    success: bool = True,
    args: dict[str, Any] | None = None,
    output_text: str = "",
    error: str | None = None,
    duration: float = 0.1,
) -> dict[str, Any]:
    return {
        "agent_role": agent,
        "tool_name": tool,
        "tool_args": args or {},
        "success": success,
        "error": error,
        "duration_seconds": duration,
        "output_text": output_text,
        "output_preview": output_text[:300],
    }


def test_evaluate_tools_rewards_correct_calls_and_flags_problems() -> None:
    researcher = "Tech Job Researcher"
    profiler = "Personal Profiler for Engineers"
    expected = [
        {"agent": researcher, "tool": "scrape"},
        {"agent": profiler, "tool": "read_resume"},
    ]
    outputs = {
        researcher: "BrightLane needs Python and React engineers with PostgreSQL.",
        profiler: "Alex Morgan builds Python and React apps at BrightCart using PostgreSQL.",
    }
    actual = [
        _call(
            researcher, "Scrape website",
            args={"website": "http://localhost/job"},
            output_text="BrightLane job: Python React PostgreSQL AWS Docker",
            duration=0.4,
        ),
        # Exact duplicate of the first call -> duplicate/redundant.
        _call(
            researcher, "Scrape website",
            args={"website": "http://localhost/job"},
            output_text="BrightLane job: Python React PostgreSQL AWS Docker",
            duration=0.3,
        ),
        # Allowed tool name, but not assigned to this agent.
        _call(researcher, "semantic_search", args={"query": "python"}, output_text="Python"),
        _call(
            profiler, "Read Resume PDF",
            output_text="Alex Morgan: Python, React, PostgreSQL, BrightCart",
            duration=0.2,
        ),
        # Failed call from an allowed tool for the profiler.
        _call(
            profiler, "semantic_search",
            success=False,
            error="ValueError: index missing",
            output_text="",
        ),
    ]

    result = evaluate_tools(expected, actual, outputs)

    assert result["evaluated_selections"] == 5
    assert result["correct_selections"] == 2
    assert result["tool_usage_accuracy"] == 40.0
    assert result["expected_tools_total"] == 2
    assert result["expected_tools_found"] == 2
    assert result["expected_tool_coverage"] == 100.0
    assert result["missing_expected"] == []
    assert result["total_calls"] == 5
    assert result["successful_calls"] == 4
    assert result["failed_calls"] == 1
    assert result["incorrect_calls"] == 3
    assert result["unnecessary_or_duplicate_calls"] == 1
    assert result["extra_allowed_calls_count"] == 1

    calls = result["calls"]
    assert calls[0]["correct_selection"] is True
    assert calls[0]["tool"] == "scrape"
    assert calls[0]["tool_output_utilization"]["evaluated"] is True
    assert calls[0]["tool_output_utilization"]["utilized"] is True

    assert calls[1]["correct_selection"] is False
    assert calls[1]["duplicate"] is True
    assert any("duplicate" in reason for reason in calls[1]["reasons"])

    assert calls[2]["allowed_for_agent"] is False
    assert calls[2]["correct_selection"] is False
    assert any("not assigned" in reason for reason in calls[2]["reasons"])

    assert calls[3]["correct_selection"] is True
    assert calls[3]["tool_output_utilization"]["utilized"] is True

    assert calls[4]["success"] is False
    assert calls[4]["correct_selection"] is False
    assert any("tool call failed" in reason for reason in calls[4]["reasons"])
    assert calls[4]["tool_output_utilization"] == {"evaluated": False, "reason": "tool call failed"}

    # All 4 successful calls had usable tool output; all overlapped the agent's
    # final output (the disallowed semantic_search call returned "Python").
    assert result["utilization_checked_calls"] == 4
    assert result["tool_output_utilization_rate"] == 100.0

    per_agent = result["per_agent"]
    assert per_agent[researcher]["calls"] == 3
    assert per_agent[researcher]["successful_calls"] == 3
    assert per_agent[researcher]["incorrect_calls"] == 2
    assert per_agent[researcher]["duplicate_calls"] == 1
    assert per_agent[researcher]["expected_tools_total"] == 1
    assert per_agent[researcher]["expected_tools_found"] == 1
    assert per_agent[researcher]["correct_selections"] == 1
    assert per_agent[researcher]["evaluated_selections"] == 3
    assert per_agent[researcher]["tool_usage_accuracy"] == 33.33

    assert per_agent[profiler]["calls"] == 2
    assert per_agent[profiler]["successful_calls"] == 1
    assert per_agent[profiler]["failed_calls"] == 1
    assert per_agent[profiler]["incorrect_calls"] == 1
    assert per_agent[profiler]["correct_selections"] == 1
    assert per_agent[profiler]["evaluated_selections"] == 2
    assert per_agent[profiler]["tool_usage_accuracy"] == 50.0

    # Every existing agent appears in the per-agent breakdown.
    assert set(per_agent) == {
        "Tech Job Researcher",
        "Personal Profiler for Engineers",
        "Resume Strategist for Engineers",
        "Engineering Interview Preparer",
    }


def test_evaluate_tools_penalizes_missing_expected_tools() -> None:
    researcher = "Tech Job Researcher"
    profiler = "Personal Profiler for Engineers"
    expected = [
        {"agent": researcher, "tool": "scrape"},
        {"agent": profiler, "tool": "read_resume"},
    ]
    result = evaluate_tools(expected, [], {})

    assert result["evaluated_selections"] == 2
    assert result["correct_selections"] == 0
    assert result["tool_usage_accuracy"] == 0.0
    assert result["expected_tools_found"] == 0
    assert result["expected_tool_coverage"] == 0.0
    assert len(result["missing_expected"]) == 2
    assert {item["tool"] for item in result["missing_expected"]} == {"scrape", "read_resume"}
    assert result["tool_output_utilization_rate"] is None
    assert result["utilization_checked_calls"] == 0
    assert result["per_agent"][researcher]["tool_usage_accuracy"] == 0.0
    assert result["per_agent"][profiler]["tool_usage_accuracy"] == 0.0


def test_evaluate_tools_with_no_expectations_or_calls_stays_unavailable() -> None:
    result = evaluate_tools([], [], {})
    assert result["evaluated_selections"] == 0
    assert result["tool_usage_accuracy"] is None
    assert result["expected_tool_coverage"] is None
    assert result["tool_output_utilization_rate"] is None
    assert result["missing_expected"] == []


def test_evaluate_tools_flags_unknown_agent_and_empty_tool_output() -> None:
    unknown_agent = "Unknown Agent"
    call = _call(unknown_agent, "scrape", output_text="")
    result = evaluate_tools([], [call], {unknown_agent: "Some output"})

    evaluated = result["calls"][0]
    assert evaluated["allowed_for_agent"] is False
    assert evaluated["correct_selection"] is False
    assert any("unknown agent role" in reason for reason in evaluated["reasons"])
    assert evaluated["tool_output_utilization"] == {"evaluated": False, "reason": "tool returned no text"}
    assert result["tool_usage_accuracy"] == 0.0
    assert result["per_agent"][unknown_agent]["calls"] == 1


def test_evaluate_tools_marks_output_utilization_when_overlap_is_missing() -> None:
    researcher = "Tech Job Researcher"
    call = _call(
        researcher, "Scrape website",
        args={"website": "http://localhost/job"},
        output_text="BrightLane requires Python, React, PostgreSQL, and AWS.",
    )
    result = evaluate_tools(
        [{"agent": researcher, "tool": "scrape"}],
        [call],
        {researcher: "The role is interesting and I wrote a short note."},
    )
    evaluated = result["calls"][0]
    assert evaluated["correct_selection"] is True
    assert evaluated["tool_output_utilization"]["evaluated"] is True
    assert evaluated["tool_output_utilization"]["utilized"] is False
    assert result["tool_output_utilization_rate"] == 0.0
