"""Tests for metrics aggregation and the CrewAI trace collector."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from crewai import LLM

from evaluation.metrics import (
    compute_performance,
    safe_pct,
    summarize_llm_calls,
)
from evaluation.tracer import TraceCollector, _usage_delta, _usage_snapshot


class _FakeLLM:
    model = "fake/model"

    def __init__(self) -> None:
        self.usage = {
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cache_creation_tokens": 0,
            "total_tokens": 0,
            "successful_requests": 0,
        }

    def get_token_usage_summary(self) -> dict[str, int]:
        return dict(self.usage)


def test_trace_collector_hooks_llm_calls_and_measures_token_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_call(
        llm_self: Any,
        messages: Any,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        prompt = str(messages)
        if "fail" in prompt:
            raise RuntimeError("simulated provider failure")
        llm_self.usage["prompt_tokens"] += 100
        llm_self.usage["completion_tokens"] += 25
        llm_self.usage["total_tokens"] += 125
        llm_self.usage["successful_requests"] += 1
        return "fake answer"

    monkeypatch.setattr(LLM, "call", fake_call)

    llm = _FakeLLM()
    agent = SimpleNamespace(role="Tech Job Researcher")
    task = SimpleNamespace(name="Research the job", description="desc", agent=agent)

    with TraceCollector() as tracer:
        assert LLM.call(llm, ["hello"], from_task=task, from_agent=agent) == "fake answer"
        assert LLM.call(llm, ["hello again"]) == "fake answer"  # direct clarifier-style call
        with pytest.raises(RuntimeError, match="simulated provider failure"):
            LLM.call(llm, ["fail"], from_task=task, from_agent=agent)

    snapshot = tracer.snapshot()
    calls = snapshot["llm_calls"]
    assert len(calls) == 3

    first = calls[0]
    assert first["agent_role"] == "Tech Job Researcher"
    assert first["role_label"] == "Tech Job Researcher"
    assert first["task_name"] == "Research the job"
    assert first["model"] == "fake/model"
    assert first["success"] is True
    assert first["error"] is None
    assert first["usage_available"] is True
    assert first["usage"]["prompt_tokens"] == 100
    assert first["usage"]["completion_tokens"] == 25
    assert first["usage"]["total_tokens"] == 125
    assert first["usage"]["successful_requests"] == 1
    assert first["duration_seconds"] >= 0

    second = calls[1]
    assert second["agent_role"] is None
    assert second["role_label"] == "Clarifier / direct LLM call"
    assert second["success"] is True
    assert second["usage"]["prompt_tokens"] == 100
    assert second["usage"]["total_tokens"] == 125

    third = calls[2]
    assert third["success"] is False
    assert "simulated provider failure" in (third["error"] or "")
    assert third["usage_available"] is False
    assert third["usage"]["total_tokens"] == 0

    # The hook is removed after the context exits.
    assert LLM.call is fake_call


def test_trace_collector_hooks_real_create_llm_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tracer must wrap the concrete LLM class returned by create_llm.

    ``create_llm`` returns a ``RateLimitedGroqLLM`` (a LiteLLM-backed LLM
    subclass); patching only crewai's base method would miss that override.
    """
    from crew_resume_agent import crew
    from crew_resume_agent.crew import create_llm

    class _StubPacer:
        min_interval = 0.0

        def wait(self) -> float:
            return 0.0

    monkeypatch.setattr(crew, "get_request_pacer", lambda max_rpm: _StubPacer())

    agent = SimpleNamespace(id="agent-1", role="Tech Job Researcher")
    task = SimpleNamespace(
        id="task-1",
        name="Research the job",
        description="desc",
        agent=agent,
    )

    with TraceCollector() as tracer:
        llm = create_llm("test-key")
        provider_cls = type(llm)

        def fake_non_streaming(
            self: Any, params: Any, *args: Any, **kwargs: Any
        ) -> str:
            self._token_usage["prompt_tokens"] += 11
            self._token_usage["completion_tokens"] += 7
            self._token_usage["total_tokens"] += 18
            self._token_usage["successful_requests"] += 1
            return "provider answer"

        # The tracer already wrapped provider_cls.call; stubbing the network
        # layer lets the real wrapper run without a provider request.
        monkeypatch.setattr(
            provider_cls, "_handle_non_streaming_response", fake_non_streaming
        )
        assert llm.call("hello", from_task=task, from_agent=agent) == "provider answer"

    calls = tracer.snapshot()["llm_calls"]
    assert len(calls) == 1
    assert calls[0]["agent_role"] == "Tech Job Researcher"
    assert calls[0]["task_name"] == "Research the job"
    assert calls[0]["success"] is True
    assert calls[0]["usage_available"] is True
    assert calls[0]["usage"]["prompt_tokens"] == 11
    assert calls[0]["usage"]["completion_tokens"] == 7
    assert calls[0]["usage"]["total_tokens"] == 18
    assert calls[0]["usage"]["successful_requests"] == 1


def test_trace_collector_is_reentrant_safe() -> None:
    tracer = TraceCollector()
    with tracer:
        with pytest.raises(RuntimeError, match="already active"):
            tracer.__enter__()
    # Can be used again after cleanup.
    with tracer:
        pass
    assert tracer.snapshot()["llm_calls"] == []


def test_usage_helpers_handle_missing_or_fake_usage() -> None:
    class NoUsage:
        pass

    assert _usage_snapshot(NoUsage()) is None
    assert _usage_snapshot(object()) is None

    before = {"prompt_tokens": 10, "total_tokens": 12, "successful_requests": 1}
    after = {"prompt_tokens": 25, "total_tokens": 30, "successful_requests": 2}
    delta = _usage_delta(before, after)
    assert delta["prompt_tokens"] == 15
    assert delta["total_tokens"] == 18
    assert delta["successful_requests"] == 1
    assert _usage_delta(None, after)["total_tokens"] == 0


def test_summarize_llm_calls_aggregates_tokens_failures_and_missing_usage() -> None:
    llm_calls = [
        {
            "success": True,
            "usage_available": True,
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
            "role_label": "Tech Job Researcher",
            "task_name": "Research",
        },
        {
            "success": True,
            "usage_available": True,
            "usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
            "role_label": "Tech Job Researcher",
            "task_name": "Research",
        },
        {
            "success": True,
            "usage_available": False,
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "successful_requests": 0,
            },
            "role_label": "Resume Strategist for Engineers",
        },
        {
            "success": False,
            "usage_available": False,
            "usage": {},
            "role_label": "Tech Job Researcher",
            "error": "RateLimitError: try again later",
        },
    ]

    summary = summarize_llm_calls(llm_calls)
    assert summary["total_llm_calls"] == 4
    assert summary["successful_llm_calls"] == 3
    assert summary["failed_llm_calls"] == 1
    assert summary["api_failures"] == 1
    assert summary["errors"] == ["RateLimitError: try again later"]
    assert summary["input_tokens"] == 300
    assert summary["output_tokens"] == 120
    assert summary["total_tokens"] == 420
    assert summary["token_usage_missing_calls"] == 1
    assert summary["token_usage_complete"] is False

    per_role = summary["per_role"]
    assert per_role["Tech Job Researcher"] == {
        "successful_calls": 2,
        "input_tokens": 300,
        "output_tokens": 120,
        "total_tokens": 420,
        "usage_missing_calls": 0,
    }
    assert per_role["Resume Strategist for Engineers"] == {
        "successful_calls": 1,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "usage_missing_calls": 1,
    }

    all_missing = summarize_llm_calls(
        [{"success": True, "usage_available": False, "usage": {}, "role_label": "A"}]
    )
    assert all_missing["successful_llm_calls"] == 1
    assert all_missing["input_tokens"] is None
    assert all_missing["output_tokens"] is None
    assert all_missing["total_tokens"] is None
    assert all_missing["token_usage_missing_calls"] == 1
    assert all_missing["token_usage_complete"] is False

    empty = summarize_llm_calls([])
    assert empty["total_llm_calls"] == 0
    assert empty["total_tokens"] is None
    assert empty["api_failures"] == 0


def test_compute_performance_combines_llm_tasks_and_tools() -> None:
    trace = {
        "llm_calls": [
            {
                "success": True,
                "usage_available": True,
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
                "role_label": "Tech Job Researcher",
            },
            {
                "success": True,
                "usage_available": True,
                "usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
                "role_label": "Tech Job Researcher",
            },
            {
                "success": True,
                "usage_available": False,
                "usage": {},
                "role_label": "Resume Strategist for Engineers",
            },
            {
                "success": False,
                "usage_available": False,
                "usage": {},
                "role_label": "Resume Strategist for Engineers",
                "error": "APIError",
            },
        ],
        "tasks": [
            {"agent_role": "Tech Job Researcher", "success": True, "duration_seconds": 1.5},
            {"agent_role": "Tech Job Researcher", "success": False, "duration_seconds": 0.5},
            {"agent_role": "Resume Strategist for Engineers", "success": True, "duration_seconds": None},
        ],
        "tool_calls": [
            {"success": True, "duration_seconds": 0.2},
            {"success": False, "duration_seconds": 0.3},
            {"success": True, "duration_seconds": None},
        ],
    }
    perf = compute_performance(trace, 2.34567)

    assert perf["execution_time_seconds"] == 2.3457
    assert perf["successful_llm_calls"] == 3
    assert perf["failed_llm_calls"] == 1
    assert perf["total_llm_calls"] == 4
    assert perf["input_tokens"] == 300
    assert perf["output_tokens"] == 120
    assert perf["total_tokens"] == 420
    assert perf["api_failures"] == 1
    assert perf["errors"] == ["APIError"]
    assert perf["token_usage_missing_calls"] == 1
    assert perf["token_usage_complete"] is False
    assert perf["tool_calls"] == 3
    assert perf["failed_tool_calls"] == 1
    assert perf["tool_time_total_seconds"] == 0.5
    assert perf["retries"] is None

    researcher_tasks = perf["task_times"]["Tech Job Researcher"]
    assert researcher_tasks["recorded_tasks"] == 2
    assert researcher_tasks["successful"] == 1
    assert researcher_tasks["total_seconds"] == 2.0
    assert researcher_tasks["average_seconds"] == 1.0

    strategist_tasks = perf["task_times"]["Resume Strategist for Engineers"]
    assert strategist_tasks["recorded_tasks"] == 1
    assert strategist_tasks["total_seconds"] == 0.0
    assert strategist_tasks["average_seconds"] == 0.0


def test_safe_pct_returns_none_for_zero_denominator() -> None:
    assert safe_pct(1, 4) == 25.0
    assert safe_pct(0, 0) is None
    assert safe_pct(3, 2) == 150.0
