"""Tests for live agent/work progress shown while the AI is running."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from crewai.events import crewai_event_bus
from crewai.events.types.llm_events import (
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallStartedEvent,
    LLMCallType,
)
from crewai.events.types.task_events import TaskCompletedEvent, TaskStartedEvent
from crewai.events.types.tool_usage_events import (
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)
from crewai.tasks.task_output import TaskOutput
from streamlit.testing.v1 import AppTest

from crew_resume_agent.progress import (
    CLARIFIER_ROLE,
    WorkProgress,
    track_work_progress,
)
from crew_resume_agent.ui import _progress_details, _progress_label


def _fake_task(role: str, task_id: str = "task-1") -> SimpleNamespace:
    return SimpleNamespace(
        id=task_id,
        name="Assigned task",
        description="Assigned task",
        fingerprint=None,
        agent=SimpleNamespace(role=role, crew=None),
    )


def test_progress_tracks_current_agent_tools_and_completion() -> None:
    progress = WorkProgress("Analyzing job posting and candidate profile")

    initial = progress.snapshot()
    assert initial["current_agent"] is None
    assert initial["current_action"] == "Getting ready"
    assert initial["steps"] == []

    progress.on_agent_started("Tech Job Researcher", "task-1")
    snapshot = progress.snapshot()
    assert snapshot["current_agent"] == "Tech Job Researcher"
    assert snapshot["current_action"] == "Researching the job posting"
    assert snapshot["steps"][0]["status"] == "active"

    progress.on_tool_started("Tech Job Researcher", "Scrape website", "task-1")
    snapshot = progress.snapshot()
    assert snapshot["current_action"] == "Using tool `Scrape website`"
    assert len(snapshot["steps"]) == 2
    assert snapshot["steps"][1]["status"] == "active"

    progress.on_tool_finished(
        "Tech Job Researcher", "Scrape website", task_id="task-1"
    )
    snapshot = progress.snapshot()
    assert snapshot["current_action"] == "Finished tool `Scrape website`"
    assert snapshot["steps"][1]["status"] == "done"

    progress.on_agent_completed("Tech Job Researcher", "task-1")
    snapshot = progress.snapshot()
    assert snapshot["steps"][0]["status"] == "done"
    assert snapshot["current_action"] == "Finished its task"
    # Only the agent step and the tool step exist (no duplicate agent step).
    assert len(snapshot["steps"]) == 2
    assert snapshot["steps"][0]["agent"] == "Tech Job Researcher"


def test_progress_tool_without_task_id_completes_agent_step() -> None:
    progress = WorkProgress("Writing")
    progress.on_agent_started("Resume Strategist for Engineers", "task-3")
    progress.on_tool_started("Resume Strategist for Engineers", "Read file")
    progress.on_tool_finished("Resume Strategist for Engineers", "Read file")
    progress.on_agent_completed("Resume Strategist for Engineers", "task-3")

    snapshot = progress.snapshot()
    agent_steps = [
        step
        for step in snapshot["steps"]
        if step["agent"] == "Resume Strategist for Engineers"
        and "tool" not in step["action"].lower()
    ]
    assert len(agent_steps) == 1
    assert agent_steps[0]["status"] == "done"
    assert snapshot["current_action"] == "Finished its task"


def test_progress_marks_tool_and_agent_errors() -> None:
    progress = WorkProgress("Writing")
    progress.on_agent_started("Resume Strategist for Engineers", "task-1")
    progress.on_tool_started("Resume Strategist for Engineers", "Read file", "task-1")
    progress.on_tool_finished(
        "Resume Strategist for Engineers",
        "Read file",
        error="Permission denied",
        task_id="task-1",
    )
    snapshot = progress.snapshot()
    assert snapshot["current_action"] == "Tool `Read file` failed: Permission denied"
    assert snapshot["steps"][-1]["status"] == "error"

    progress.on_agent_failed("Resume Strategist for Engineers", "task-1")
    snapshot = progress.snapshot()
    assert snapshot["current_action"] == "Stopped because of an error"
    assert snapshot["steps"][0]["status"] == "error"


def test_progress_tracks_clarifier_and_final_error() -> None:
    progress = WorkProgress("Analyzing")
    progress.on_clarifier_started()
    snapshot = progress.snapshot()
    assert snapshot["current_agent"] == CLARIFIER_ROLE
    assert snapshot["current_action"] == "Checking for missing information"
    assert snapshot["steps"][-1]["status"] == "active"

    progress.on_clarifier_finished()
    snapshot = progress.snapshot()
    assert snapshot["steps"][-1]["status"] == "done"
    assert snapshot["steps"][-1]["action"] == "Checked for missing information"
    assert "Finished checking" in snapshot["current_action"]

    progress.on_clarifier_started()
    progress.on_clarifier_finished(error="quota exhausted")
    snapshot = progress.snapshot()
    assert snapshot["steps"][-1]["status"] == "error"
    assert "quota exhausted" in snapshot["steps"][-1]["action"]

    progress.on_agent_started("Personal Profiler for Engineers", "task-2")
    progress.set_error("GroqRateLimitError: daily quota reached")
    snapshot = progress.snapshot()
    assert snapshot["current_agent"] == "Personal Profiler for Engineers"
    assert snapshot["current_action"].startswith("Error: GroqRateLimitError")


def test_progress_snapshot_is_a_copy() -> None:
    progress = WorkProgress("Testing")
    progress.on_agent_started("Tech Job Researcher", "task-1")
    snapshot = progress.snapshot()
    snapshot["steps"][0]["status"] = "changed"
    snapshot["steps"].append({"id": "fake"})

    fresh = progress.snapshot()
    assert len(fresh["steps"]) == 1
    assert fresh["steps"][0]["status"] == "active"


def test_track_work_progress_listens_to_crewai_events() -> None:
    progress = WorkProgress("Analyzing")
    task = _fake_task("Tech Job Researcher", "task-1")

    with track_work_progress(progress):
        crewai_event_bus.emit(task, TaskStartedEvent(context="", task=task))
        crewai_event_bus.flush(timeout=5.0)
        assert progress.snapshot()["current_agent"] == "Tech Job Researcher"
        assert progress.snapshot()["current_action"] == "Researching the job posting"

        crewai_event_bus.emit(
            task,
            ToolUsageStartedEvent(
                tool_name="Scrape website",
                tool_args={"url": "https://example.test/job"},
                agent_role="Tech Job Researcher",
                task_id="task-1",
            ),
        )
        crewai_event_bus.flush(timeout=5.0)
        assert progress.snapshot()["current_action"] == "Using tool `Scrape website`"

        now = datetime.now(timezone.utc)
        crewai_event_bus.emit(
            task,
            ToolUsageFinishedEvent(
                tool_name="Scrape website",
                tool_args={"url": "https://example.test/job"},
                agent_role="Tech Job Researcher",
                task_id="task-1",
                started_at=now,
                finished_at=now,
                output="Job details",
            ),
        )
        crewai_event_bus.flush(timeout=5.0)
        assert progress.snapshot()["steps"][-1]["status"] == "done"

        crewai_event_bus.emit(
            task,
            TaskCompletedEvent(
                output=TaskOutput(
                    description="Assigned task",
                    raw="Research done",
                    agent="Tech Job Researcher",
                ),
                task=task,
            ),
        )
        crewai_event_bus.flush(timeout=5.0)
        snapshot = progress.snapshot()
        assert snapshot["steps"][0]["status"] == "done"
        assert snapshot["current_action"] == "Finished its task"

        # Direct clarifier LLM calls have no agent role.
        crewai_event_bus.emit(task, LLMCallStartedEvent(call_id="call-1"))
        crewai_event_bus.flush(timeout=5.0)
        assert progress.snapshot()["current_agent"] == CLARIFIER_ROLE

        crewai_event_bus.emit(
            task,
            LLMCallCompletedEvent(
                call_id="call-1",
                response="[]",
                call_type=LLMCallType.LLM_CALL,
            ),
        )
        crewai_event_bus.flush(timeout=5.0)
        assert progress.snapshot()["steps"][-1]["status"] == "done"

        crewai_event_bus.emit(
            task, LLMCallFailedEvent(call_id="call-2", error="rate limited")
        )
        crewai_event_bus.flush(timeout=5.0)
        assert progress.snapshot()["steps"][-1]["status"] == "error"
        assert "rate limited" in progress.snapshot()["steps"][-1]["action"]


def test_progress_label_and_details_show_current_agent_work() -> None:
    progress = WorkProgress("Creating tailored resume")
    progress.on_agent_started("Resume Strategist for Engineers", "task-1")
    progress.on_tool_started("Resume Strategist for Engineers", "Read resume", "task-1")

    snapshot = progress.snapshot()
    label = _progress_label(snapshot, "Fallback")
    assert "Resume Strategist for Engineers" in label
    assert "Using tool `Read resume`" in label

    details = _progress_details(snapshot)
    assert "**Phase:** Creating tailored resume" in details
    assert "**Current agent:** Resume Strategist for Engineers" in details
    assert "**Doing now:** Using tool `Read resume`" in details
    assert "In progress:" in details

    snapshot = progress.snapshot()
    snapshot["current_agent"] = None
    assert _progress_label(snapshot, "Fallback") == "Working: Using tool `Read resume`"

    empty = {
        "phase_label": "Testing phase",
        "current_agent": None,
        "current_action": None,
        "steps": [],
        "version": 0,
    }
    assert _progress_label(empty, "Fallback message") == "Fallback message"
    assert "_Waiting for the first agent to start" in _progress_details(empty)


def _render_progress_worker() -> None:
    """AppTest entry point that runs the background helper to completion."""
    import streamlit as st

    from crew_resume_agent.progress import WorkProgress
    from crew_resume_agent.ui import _run_worker_in_background

    def fake_worker(result_queue, progress):
        progress.on_agent_started("Tech Job Researcher", "task-1")
        progress.on_tool_started("Tech Job Researcher", "Scrape website", "task-1")
        progress.on_tool_finished(
            "Tech Job Researcher", "Scrape website", task_id="task-1"
        )
        progress.on_agent_completed("Tech Job Researcher", "task-1")
        result_queue.put(("finished", {"ok": True}))

    progress = WorkProgress("Testing phase")
    kind, payload = _run_worker_in_background(
        fake_worker, (), "Starting work", progress
    )
    st.session_state["worker_result"] = (kind, payload)


def test_run_worker_renders_collapsible_agent_work_dropdown() -> None:
    at = AppTest.from_function(_render_progress_worker, default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.status) == 1
    status = at.status[0]
    assert status.state == "complete"
    assert status.label == "Agents finished their work"
    assert status.proto.expanded is False

    rendered = "\n".join(markdown.value for markdown in status.markdown)
    assert "**Current agent:** Tech Job Researcher" in rendered
    assert "Scrape website" in rendered
    assert "Done:" in rendered
    assert at.session_state["worker_result"] == ("finished", {"ok": True})


def test_worker_failure_is_recorded_in_progress_and_queue(
    monkeypatch: Any,
) -> None:
    import queue

    from crew_resume_agent import workflow

    def failing_analysis(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Rate limit exhausted")

    monkeypatch.setattr(workflow, "run_analysis_crew", failing_analysis)
    progress = WorkProgress("Analyzing job posting and candidate profile")
    result_queue: queue.Queue = queue.Queue()

    workflow.analyze_worker(
        {
            "resume_bytes": b"%PDF-1.4 synthetic",
            "job_url": "https://example.test/job",
            "github_url": "https://example.test/github",
            "personal_writeup": "Python developer",
            "groq_api_key": "test-key",
        },
        result_queue,
        progress,
    )

    kind, payload = result_queue.get_nowait()
    assert kind == "failed"
    assert "RuntimeError: Rate limit exhausted" in payload
    snapshot = progress.snapshot()
    assert snapshot["current_action"].startswith(
        "Error: RuntimeError: Rate limit exhausted"
    )
