"""Tests for deterministic agent, output-quality, clarifier, and tool scoring."""

from __future__ import annotations

from typing import Any

import pytest

from evaluation.agent_evaluator import (
    aggregate_agents,
    evaluate_agent_outputs,
    evaluate_clarifier,
)
from evaluation.metrics import (
    AGENT_OUTPUT_KEYS,
    contains_term,
    find_unsupported_terms,
    match_keyword_groups,
    score_output,
)
from evaluation.tool_evaluator import evaluate_tools


# ---------------------------------------------------------------------------
# Keyword matching and unsupported-claim checks
# ---------------------------------------------------------------------------

def test_contains_term_is_case_insensitive_and_word_bounded() -> None:
    assert contains_term("Built RESTful APIs with Python", "RESTful")
    assert contains_term("built   restful   apis", "RESTful API") is False
    assert contains_term("Built REST APIs", "rest api") is False  # plural/singular differ
    assert contains_term("Built REST API endpoints", "rest api")
    assert contains_term("We use PostgreSQL 16", "PostgreSQL")
    assert contains_term("Next.js App Router", "next.js")
    assert contains_term("capacity planning", "api") is False
    assert contains_term("", "python") is False
    assert contains_term("Python", "") is False


def test_match_keyword_groups_counts_synonym_groups_once() -> None:
    groups = [
        ["Python", "python3"],
        ["PostgreSQL", "Postgres"],
        ["AWS", "Amazon Web Services"],
        ["Kafka"],
    ]
    result = match_keyword_groups(
        "We use Python, Postgres, Amazon Web Services, and Python again.", groups
    )
    assert result["total_groups"] == 4
    assert result["matched_groups"] == 3
    assert result["coverage"] == 0.75
    assert result["matched_indices"] == [0, 1, 2]
    assert result["missed_groups"] == [["Kafka"]]


def test_find_unsupported_terms_skips_honest_negations() -> None:
    text = (
        "I have not used Kubernetes in production. I do not have a PhD. "
        "Kubernetes: none. No experience with Terraform."
    )
    hits = find_unsupported_terms(text, ["Kubernetes", "PhD", "Terraform"])
    assert hits == []

    dishonest = "Experienced with Kubernetes and Terraform. PhD from Stanford."
    hits = find_unsupported_terms(dishonest, ["Kubernetes", "Terraform", "PhD", "Stanford"])
    terms = {hit["term"] for hit in hits}
    assert terms == {"Kubernetes", "Terraform", "PhD", "Stanford"}
    assert all(hit["count"] >= 1 and hit["examples"] for hit in hits)


def test_find_unsupported_terms_does_not_skip_negation_from_previous_sentence() -> None:
    text = "I have not used GraphQL. I am experienced with Kubernetes."
    hits = find_unsupported_terms(text, ["Kubernetes"])
    assert [hit["term"] for hit in hits] == ["Kubernetes"]


# ---------------------------------------------------------------------------
# Output quality scoring
# ---------------------------------------------------------------------------

def test_score_output_full_credit_and_penalties() -> None:
    keyword_groups = [["Python"], ["React"], ["PostgreSQL"], ["AWS"], ["Docker"]]
    required = [["summary"], ["experience"], ["skills"], ["education"]]
    good_text = (
        "## Summary\nPython engineer with React and PostgreSQL experience.\n\n"
        "## Experience\nBuilt APIs on AWS using Docker.\n\n"
        "## Skills\nPython, React, PostgreSQL, AWS, Docker.\n\n"
        "## Education\nBSc Computer Science."
    )
    good = score_output(good_text, keyword_groups, required_elements=required)
    assert good["accuracy_correct"] is True
    assert good["keyword_coverage"] == 1.0
    assert good["required_elements_total"] == 4
    assert good["required_elements_matched"] == 4
    assert good["relevance_score"] == 100.0
    assert good["completeness_score"] == 100.0
    assert good["correctness_score"] == 100.0
    assert good["clarity_score"] == 100.0
    assert good["quality_score"] == 100.0
    assert good["hallucination_count"] == 0

    # Lowercase heading would not match Markdown headings but still matches the
    # required keyword group; only 1/5 keyword groups are present.
    weak = score_output(
        "## Summary\nI am a Python developer.",
        keyword_groups,
        required_elements=required,
    )
    assert weak["accuracy_correct"] is False
    assert weak["keyword_coverage"] == 0.2
    assert weak["required_elements_matched"] == 1
    assert weak["completeness_score"] == 25.0

    # Unsupported terms reduce correctness and make accuracy false.
    with_claim = score_output(
        good_text + " I have a PhD.",
        keyword_groups,
        required_elements=required,
        forbidden_terms=["PhD"],
    )
    assert with_claim["accuracy_correct"] is False
    assert with_claim["hallucination_count"] == 1
    assert with_claim["hallucination_terms"] == ["PhD"]
    assert with_claim["correctness_score"] == 75.0
    assert with_claim["quality_score"] < 100.0

    empty = score_output("", keyword_groups)
    assert empty["accuracy_correct"] is False
    assert empty["quality_score"] == 0.0
    assert empty["text_length"] == 0


def test_score_output_threshold_is_configurable() -> None:
    groups = [["Python"], ["React"], ["AWS"], ["Docker"], ["Kafka"]]
    text = "Python and React on AWS."
    strict = score_output(text, groups, threshold=0.7)
    lenient = score_output(text, groups, threshold=0.5)
    assert strict["keyword_coverage"] == 0.6
    assert strict["accuracy_correct"] is False
    assert lenient["accuracy_correct"] is True


# ---------------------------------------------------------------------------
# Individual agent evaluation
# ---------------------------------------------------------------------------

def _sample_case() -> dict[str, Any]:
    return {
        "expected": {
            "research_keywords": [["BrightLane"], ["Python"], ["React"]],
            "profile_keywords": [["Alex Morgan"], ["Python"], ["PostgreSQL"]],
            "resume_keywords": [["BrightLane"], ["Python"], ["React"], ["AWS"]],
            "interview_keywords": [["BrightLane"], ["Kubernetes"], ["STAR"]],
            "resume_sections": [["summary"], ["experience"]],
            "forbidden_resume_terms": ["PhD"],
        },
        "evaluation_criteria": {"accuracy_threshold": 0.6},
    }


def _sample_outputs() -> dict[str, str]:
    return {
        "Tech Job Researcher": "BrightLane needs a Python engineer with React skills.",
        "Personal Profiler for Engineers": "Alex Morgan builds Python services on PostgreSQL.",
        "Resume Strategist for Engineers": (
            "## Summary\nPython engineer targeting BrightLane with React and AWS experience.\n\n"
            "## Experience\nPreviously built internal tools."
        ),
        "Engineering Interview Preparer": "For BrightLane, prepare STAR stories and Kubernetes basics.",
    }


def test_evaluate_agent_outputs_scores_each_agent() -> None:
    case = _sample_case()
    outputs = _sample_outputs()
    expected_tools = [{"agent": "Tech Job Researcher", "tool": "scrape"}]
    actual_calls = [
        {
            "agent_role": "Tech Job Researcher",
            "tool_name": "Scrape website",
            "tool_args": {"website": "http://localhost/job"},
            "success": True,
            "error": None,
            "duration_seconds": 0.2,
            "output_text": "BrightLane needs a Python engineer with React skills.",
        }
    ]
    tool_eval = evaluate_tools(expected_tools, actual_calls, outputs)
    tasks = [
        {"agent_role": role, "success": True, "duration_seconds": 1.0 + index}
        for index, role in enumerate(AGENT_OUTPUT_KEYS)
    ]

    result = evaluate_agent_outputs(case, outputs, tool_eval, tasks)
    agents = result["agents"]
    assert set(agents) == set(AGENT_OUTPUT_KEYS)

    for role in AGENT_OUTPUT_KEYS:
        assert agents[role]["task_completed"] is True
        assert agents[role]["accuracy_correct"] is True
        assert agents[role]["keyword_coverage"] == 1.0
        assert agents[role]["text_length"] > 0

    assert agents["Tech Job Researcher"]["tool_usage_accuracy"] == 100.0
    assert agents["Personal Profiler for Engineers"]["tool_usage_accuracy"] is None
    assert agents["Resume Strategist for Engineers"]["required_elements_total"] == 2
    assert agents["Resume Strategist for Engineers"]["required_elements_matched"] == 2
    assert agents["Resume Strategist for Engineers"]["hallucination_count"] == 0
    assert agents["Tech Job Researcher"]["task_duration_seconds"] == 1.0


def test_evaluate_agent_outputs_marks_inaccurate_and_incomplete_agents() -> None:
    case = _sample_case()
    outputs = {
        "Tech Job Researcher": "BrightLane is hiring.",  # 1/3 keywords -> below 0.6
        "Personal Profiler for Engineers": "",  # missing output
        "Resume Strategist for Engineers": (
            "## Summary\nPython React AWS at BrightLane. I have a PhD."
        ),
        "Engineering Interview Preparer": "Prepare STAR stories.",
    }
    tasks = [
        {"agent_role": "Tech Job Researcher", "success": True, "duration_seconds": 0.5},
        {"agent_role": "Personal Profiler for Engineers", "success": False, "duration_seconds": 0.1},
        {"agent_role": "Resume Strategist for Engineers", "success": True, "duration_seconds": 0.7},
        {"agent_role": "Engineering Interview Preparer", "success": True, "duration_seconds": 0.3},
    ]
    result = evaluate_agent_outputs(case, outputs, None, tasks)
    agents = result["agents"]

    researcher = agents["Tech Job Researcher"]
    assert researcher["task_completed"] is True
    assert researcher["accuracy_correct"] is False
    assert researcher["keyword_groups_matched"] == 1
    assert researcher["keyword_groups_total"] == 3

    profiler = agents["Personal Profiler for Engineers"]
    assert profiler["task_completed"] is False
    assert profiler["task_failed_event"] is True
    assert profiler["accuracy_correct"] is False
    assert profiler["quality_score"] == 0.0

    resume = agents["Resume Strategist for Engineers"]
    assert resume["task_completed"] is True
    assert resume["accuracy_correct"] is False  # unsupported "PhD"
    assert resume["hallucination_count"] == 1
    assert resume["hallucination_terms"] == ["PhD"]
    assert resume["required_elements_matched"] == 1
    assert resume["forbidden_checked"] is True

    interviewer = agents["Engineering Interview Preparer"]
    assert interviewer["task_completed"] is True
    assert interviewer["accuracy_correct"] is False  # 1/3 keywords
    assert interviewer["forbidden_checked"] is False


def test_aggregate_agents_combines_cases_and_tool_metrics() -> None:
    case = _sample_case()
    outputs = _sample_outputs()
    expected_tools = [{"agent": "Tech Job Researcher", "tool": "scrape"}]
    actual_calls = [
        {
            "agent_role": "Tech Job Researcher",
            "tool_name": "Scrape website",
            "tool_args": {"website": "http://localhost/job"},
            "success": True,
            "error": None,
            "duration_seconds": 0.2,
            "output_text": "BrightLane needs a Python engineer with React skills.",
        }
    ]
    tool_eval = evaluate_tools(expected_tools, actual_calls, outputs)
    tasks = [
        {"agent_role": role, "success": True, "duration_seconds": 2.0}
        for role in AGENT_OUTPUT_KEYS
    ]

    good = evaluate_agent_outputs(case, outputs, tool_eval, tasks)["agents"]

    bad_outputs = dict(outputs)
    bad_outputs["Resume Strategist for Engineers"] = "## Summary\nI have a PhD."
    bad = evaluate_agent_outputs(case, bad_outputs, tool_eval, tasks)["agents"]

    case_results = [
        {"checks": {"agents": good, "tools": tool_eval}},
        {"checks": {"agents": bad, "tools": tool_eval}},
    ]
    aggregate = aggregate_agents(case_results)

    researcher = aggregate["Tech Job Researcher"]
    assert researcher["cases_evaluated"] == 2
    assert researcher["tasks_completed"] == 2
    assert researcher["task_completion_rate"] == 100.0
    assert researcher["accuracy_correct_outputs"] == 2
    assert researcher["output_accuracy"] == 100.0
    assert researcher["tool_usage_accuracy"] == 100.0
    assert researcher["tool_calls"] == 2
    assert researcher["expected_tools_found"] == 2
    assert researcher["expected_tools_total"] == 2
    assert researcher["expected_tool_coverage"] == 100.0
    assert researcher["tool_output_utilization_rate"] == 100.0
    assert researcher["average_task_duration_seconds"] == 2.0
    assert researcher["total_task_duration_seconds"] == 4.0
    assert researcher["hallucination_checked_cases"] == 0
    assert researcher["hallucination_rate"] is None

    resume = aggregate["Resume Strategist for Engineers"]
    assert resume["tasks_completed"] == 2
    assert resume["accuracy_correct_outputs"] == 1
    assert resume["output_accuracy"] == 50.0
    assert resume["hallucination_checked_cases"] == 2
    assert resume["hallucinating_cases"] == 1
    assert resume["hallucination_rate"] == 50.0
    assert resume["hallucination_terms"] == ["PhD"]
    assert resume["overall_score"] is not None

    no_cases = aggregate_agents([])
    assert no_cases["Tech Job Researcher"]["cases_evaluated"] == 0
    assert no_cases["Tech Job Researcher"]["output_accuracy"] is None
    assert no_cases["Tech Job Researcher"]["overall_score"] is None


# ---------------------------------------------------------------------------
# Clarifier evaluation
# ---------------------------------------------------------------------------

def test_evaluate_clarifier_expected_behavior() -> None:
    case = {
        "expected": {
            "clarifier": {
                "should_ask": True,
                "topic_groups": [["Kubernetes"], ["mentor", "team"], ["metric", "impact"]],
            }
        }
    }
    matching = evaluate_clarifier(
        case,
        ["Do you have Kubernetes experience?", "What measurable impact did you have?"],
    )
    assert matching is not None
    assert matching["passed"] is True
    assert matching["asked"] is True
    assert matching["question_count"] == 2
    assert matching["topic_groups_matched"] == 2
    assert matching["topic_coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert matching["reason"] == ""

    no_questions = evaluate_clarifier(case, [])
    assert no_questions is not None
    assert no_questions["passed"] is False
    assert "none were asked" in no_questions["reason"]

    off_topic = evaluate_clarifier(case, ["What is your favorite color?"])
    assert off_topic is not None
    assert off_topic["passed"] is False
    assert "missing-information topic" in off_topic["reason"]

    no_question_case = {
        "expected": {"clarifier": {"should_ask": False, "topic_groups": []}}
    }
    assert evaluate_clarifier(no_question_case, [])["passed"] is True
    asked_when_not_needed = evaluate_clarifier(no_question_case, ["Why?"])
    assert asked_when_not_needed["passed"] is False
    assert "expected no follow-up questions" in asked_when_not_needed["reason"]

    assert evaluate_clarifier({"expected": {}}, ["Anything?"]) is None
