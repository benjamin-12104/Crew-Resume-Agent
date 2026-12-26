"""Thread-safe live work progress for the Streamlit UI.

The app runs each workflow phase in a background thread. While it runs, this
module listens to CrewAI's event bus and records a small, user-friendly log of
which agent is active, what tool it is using, and which tasks have finished.
The UI polls :meth:`WorkProgress.snapshot` and updates a collapsed status
dropdown without blocking or exposing model reasoning.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Iterator

from crewai.events import crewai_event_bus
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionErrorEvent,
    AgentExecutionStartedEvent,
)
from crewai.events.types.llm_events import (
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallStartedEvent,
)
from crewai.events.types.task_events import (
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskStartedEvent,
)
from crewai.events.types.tool_usage_events import (
    ToolSelectionErrorEvent,
    ToolUsageErrorEvent,
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
    ToolValidateInputErrorEvent,
)


AGENT_WORK_LABELS: dict[str, str] = {
    "Tech Job Researcher": "Researching the job posting",
    "Personal Profiler for Engineers": "Building the candidate profile",
    "Resume Strategist for Engineers": "Writing the tailored resume",
    "Engineering Interview Preparer": "Preparing interview questions and talking points",
    "Clarifier": "Checking for missing information",
}

CLARIFIER_ROLE = "Clarifier (follow-up questions)"
MAX_STEPS = 40


def _short(text: Any, limit: int = 180) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def _task_id(event: Any) -> str:
    task = getattr(event, "task", None)
    return str(
        getattr(event, "task_id", None)
        or getattr(task, "id", None)
        or ""
    )


def _role_from_task(task: Any) -> str | None:
    return getattr(getattr(task, "agent", None), "role", None)


def _role_from_event(event: Any) -> str | None:
    role = getattr(event, "agent_role", None)
    if role:
        return str(role)
    agent = getattr(event, "agent", None)
    role = getattr(agent, "role", None)
    if role:
        return str(role)
    return _role_from_task(getattr(event, "task", None))


class WorkProgress:
    """Mutable progress state shared between a worker thread and the UI."""

    def __init__(
        self,
        phase_label: str,
        *,
        current_agent: str | None = None,
        current_action: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._phase_label = phase_label
        self._current_agent = current_agent
        self._current_action = current_action or "Getting ready"
        self._steps: list[dict[str, str]] = []
        self._next_step_id = 0
        self._active_agent_steps: dict[str, str] = {}
        self._active_tool_steps: dict[str, list[str]] = {}
        self._clarifier_step_id: str | None = None
        self._version = 0

    # -- internal helpers -------------------------------------------------

    def _touch(self) -> None:
        self._version += 1

    def _new_step(self, agent: str, action: str, status: str) -> str:
        self._next_step_id += 1
        step_id = f"step-{self._next_step_id}"
        self._steps.append(
            {
                "id": step_id,
                "agent": agent,
                "action": action,
                "status": status,
            }
        )
        if len(self._steps) > MAX_STEPS:
            removed = self._steps[: len(self._steps) - MAX_STEPS]
            self._steps = self._steps[len(self._steps) - MAX_STEPS :]
            removed_ids = {step["id"] for step in removed}
            self._active_agent_steps = {
                key: value
                for key, value in self._active_agent_steps.items()
                if value not in removed_ids
            }
            self._active_tool_steps = {
                key: [value for value in values if value not in removed_ids]
                for key, values in self._active_tool_steps.items()
            }
            if self._clarifier_step_id in removed_ids:
                self._clarifier_step_id = None
        self._touch()
        return step_id

    def _find_step(self, step_id: str | None) -> dict[str, str] | None:
        if not step_id:
            return None
        for step in self._steps:
            if step["id"] == step_id:
                return step
        return None

    def _update_step(
        self,
        step_id: str | None,
        *,
        action: str | None = None,
        status: str | None = None,
    ) -> None:
        step = self._find_step(step_id)
        if step is None:
            return
        changed = False
        if action is not None and step["action"] != action:
            step["action"] = action
            changed = True
        if status is not None and step["status"] != status:
            step["status"] = status
            changed = True
        if changed:
            self._touch()

    def _set_current(self, agent: str | None, action: str | None = None) -> None:
        changed = False
        if agent is not None and self._current_agent != agent:
            self._current_agent = agent
            changed = True
        if action is not None and self._current_action != action:
            self._current_action = action
            changed = True
        if changed:
            self._touch()

    def _ensure_agent_step(self, role: str, task_id: str = "") -> None:
        key = task_id or role
        existing = self._active_agent_steps.get(key)
        if existing:
            return
        # Tool and task events do not always carry the same task id. Reuse the
        # active step for this agent so completing the task marks it done.
        for step_id in self._active_agent_steps.values():
            step = self._find_step(step_id)
            if step is not None and step["agent"] == role:
                self._active_agent_steps[key] = step_id
                return
        label = AGENT_WORK_LABELS.get(role, "Working on its assigned task")
        step_id = self._new_step(role, label, "active")
        self._active_agent_steps[key] = step_id

    def _finish_agent_step(
        self, role: str, task_id: str = "", *, failed: bool = False
    ) -> None:
        keys = [key for key, value in self._active_agent_steps.items()]
        matched = False
        for key in keys:
            step_id = self._active_agent_steps.get(key)
            step = self._find_step(step_id)
            if step is None:
                self._active_agent_steps.pop(key, None)
                continue
            if step["agent"] != role:
                continue
            if task_id and key not in (task_id, role) and key != task_id:
                continue
            self._update_step(step_id, status="error" if failed else "done")
            self._active_agent_steps.pop(key, None)
            matched = True
        if matched and self._current_agent == role:
            self._set_current(
                role,
                "Stopped because of an error" if failed else "Finished its task",
            )

    # -- event updates (called from CrewAI handlers) ----------------------

    def on_agent_started(self, role: str, task_id: str = "") -> None:
        with self._lock:
            label = AGENT_WORK_LABELS.get(role, "Working on its assigned task")
            self._ensure_agent_step(role, task_id)
            self._set_current(role, label)

    def on_agent_completed(self, role: str, task_id: str = "") -> None:
        with self._lock:
            self._finish_agent_step(role, task_id)

    def on_agent_failed(self, role: str, task_id: str = "") -> None:
        with self._lock:
            self._finish_agent_step(role, task_id, failed=True)

    def on_tool_started(
        self, role: str, tool_name: str, task_id: str = ""
    ) -> None:
        with self._lock:
            self._ensure_agent_step(role, task_id)
            action = f"Using tool `{tool_name}`"
            self._set_current(role, action)
            step_id = self._new_step(role, action, "active")
            key = f"{role}|{tool_name}"
            self._active_tool_steps.setdefault(key, []).append(step_id)

    def on_tool_finished(
        self,
        role: str,
        tool_name: str,
        *,
        error: str | None = None,
        task_id: str = "",
    ) -> None:
        with self._lock:
            key = f"{role}|{tool_name}"
            stack = self._active_tool_steps.get(key) or []
            step_id = stack.pop() if stack else None
            if not stack:
                self._active_tool_steps.pop(key, None)
            if error:
                action = f"Tool `{tool_name}` failed: {_short(error, 100)}"
                if step_id is None:
                    self._new_step(role, action, "error")
                else:
                    self._update_step(step_id, action=action, status="error")
            else:
                action = f"Finished tool `{tool_name}`"
                if step_id is None:
                    self._new_step(role, action, "done")
                else:
                    self._update_step(step_id, action=action, status="done")
            if self._current_agent == role:
                self._set_current(role, action)

    def on_clarifier_started(self) -> None:
        with self._lock:
            action = AGENT_WORK_LABELS["Clarifier"]
            self._set_current(CLARIFIER_ROLE, action)
            if self._clarifier_step_id is None:
                self._clarifier_step_id = self._new_step(
                    CLARIFIER_ROLE, action, "active"
                )
            else:
                self._update_step(self._clarifier_step_id, status="active")

    def on_clarifier_finished(self, *, error: str | None = None) -> None:
        with self._lock:
            if error:
                action = f"Follow-up-question check failed: {_short(error, 100)}"
                if self._clarifier_step_id is None:
                    self._new_step(CLARIFIER_ROLE, action, "error")
                else:
                    self._update_step(
                        self._clarifier_step_id, action=action, status="error"
                    )
                self._set_current(CLARIFIER_ROLE, action)
            else:
                if self._clarifier_step_id is None:
                    self._new_step(
                        CLARIFIER_ROLE,
                        "Checked for missing information",
                        "done",
                    )
                else:
                    self._update_step(
                        self._clarifier_step_id,
                        action="Checked for missing information",
                        status="done",
                    )
                self._set_current(
                    CLARIFIER_ROLE,
                    "Finished checking for missing information",
                )
            self._clarifier_step_id = None

    def set_error(self, message: str) -> None:
        with self._lock:
            self._set_current(self._current_agent, f"Error: {_short(message, 200)}")

    # -- reading state ----------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Return a plain copy of the progress state for UI rendering."""
        with self._lock:
            return {
                "phase_label": self._phase_label,
                "current_agent": self._current_agent,
                "current_action": self._current_action,
                "steps": [dict(step) for step in self._steps],
                "version": self._version,
            }


def _event_role(event: Any) -> str:
    return _role_from_event(event) or "AI agent"


@contextmanager
def track_work_progress(progress: WorkProgress) -> Iterator[WorkProgress]:
    """Listen to CrewAI events while one workflow phase runs."""

    def on_agent_started(source: Any, event: Any) -> None:
        progress.on_agent_started(_event_role(event), _task_id(event))

    def on_agent_completed(source: Any, event: Any) -> None:
        progress.on_agent_completed(_event_role(event), _task_id(event))

    def on_agent_error(source: Any, event: Any) -> None:
        progress.on_agent_failed(_event_role(event), _task_id(event))

    def on_task_started(source: Any, event: Any) -> None:
        role = _event_role(event)
        if role != "AI agent":
            progress.on_agent_started(role, _task_id(event))

    def on_task_completed(source: Any, event: Any) -> None:
        role = _event_role(event)
        if role != "AI agent":
            progress.on_agent_completed(role, _task_id(event))

    def on_task_failed(source: Any, event: Any) -> None:
        role = _event_role(event)
        if role != "AI agent":
            progress.on_agent_failed(role, _task_id(event))

    def on_tool_started(source: Any, event: Any) -> None:
        progress.on_tool_started(
            _event_role(event),
            str(getattr(event, "tool_name", "tool")),
            _task_id(event),
        )

    def on_tool_finished(source: Any, event: Any) -> None:
        failure = getattr(event, "failure", None)
        error = None
        if failure is not None:
            error = str(
                getattr(failure, "message", None)
                or getattr(failure, "reason", None)
                or failure
            )
        progress.on_tool_finished(
            _event_role(event),
            str(getattr(event, "tool_name", "tool")),
            error=error,
            task_id=_task_id(event),
        )

    def on_tool_error(source: Any, event: Any) -> None:
        progress.on_tool_finished(
            _event_role(event),
            str(getattr(event, "tool_name", "tool")),
            error=str(getattr(event, "error", "unknown error")),
            task_id=_task_id(event),
        )

    # Direct clarifier calls have no agent role.
    def on_llm_started(source: Any, event: Any) -> None:
        if not getattr(event, "agent_role", None):
            progress.on_clarifier_started()

    def on_llm_completed(source: Any, event: Any) -> None:
        if not getattr(event, "agent_role", None):
            progress.on_clarifier_finished()

    def on_llm_failed(source: Any, event: Any) -> None:
        if not getattr(event, "agent_role", None):
            progress.on_clarifier_finished(
                error=str(getattr(event, "error", "LLM call failed"))
            )

    handlers: list[tuple[type, Any]] = [
        (AgentExecutionStartedEvent, on_agent_started),
        (AgentExecutionCompletedEvent, on_agent_completed),
        (AgentExecutionErrorEvent, on_agent_error),
        (TaskStartedEvent, on_task_started),
        (TaskCompletedEvent, on_task_completed),
        (TaskFailedEvent, on_task_failed),
        (ToolUsageStartedEvent, on_tool_started),
        (ToolUsageFinishedEvent, on_tool_finished),
        (ToolUsageErrorEvent, on_tool_error),
        (ToolSelectionErrorEvent, on_tool_error),
        (ToolValidateInputErrorEvent, on_tool_error),
        (LLMCallStartedEvent, on_llm_started),
        (LLMCallCompletedEvent, on_llm_completed),
        (LLMCallFailedEvent, on_llm_failed),
    ]
    for event_type, handler in handlers:
        crewai_event_bus.register_handler(event_type, handler)
    try:
        yield progress
    finally:
        try:
            crewai_event_bus.flush(timeout=2.0)
        except Exception:
            pass
        for event_type, handler in handlers:
            try:
                crewai_event_bus.off(event_type, handler)
            except Exception:
                pass
