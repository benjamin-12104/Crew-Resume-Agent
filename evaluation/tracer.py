"""Collect execution traces while the existing CrewAI workflow runs.

This module records three things without editing any agent, task, or tool:

1. **LLM calls and tokens** - concrete CrewAI provider ``call`` methods (for
   example ``OpenAICompletion.call``, which is what ``LLM(...)`` actually
   returns for Groq) are temporarily wrapped while a test case is running.
   Before and after each call we read CrewAI's own token counter, so we get
   accurate request counts and token deltas (including the tool-calling
   iterations that CrewAI's public events do not expose).
2. **Tool calls** - CrewAI's event bus emits tool start/finish/error events.
   We collect tool name, agent, arguments, success, duration, and output.
3. **Task timing/output** - CrewAI's event bus emits task start/finish/fail
   events. We collect duration, success, and output size per agent task.

Everything is local to the evaluation process and is removed when the
``TraceCollector`` context exits.
"""

from __future__ import annotations

import copy
import threading
import time
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import Any, Callable

from crewai.events import crewai_event_bus
from crewai.events.types.task_events import (
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskStartedEvent,
)
from crewai.events.types.tool_usage_events import (
    ToolSelectionErrorEvent,
    ToolUsageErrorEvent,
    ToolUsageFinishedEvent,
    ToolValidateInputErrorEvent,
)
from crewai.llms.base_llm import BaseLLM


USAGE_FIELDS = (
    "prompt_tokens",
    "cached_prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cache_creation_tokens",
    "total_tokens",
    "successful_requests",
)


def _ensure_provider_classes_imported() -> None:
    """Load native provider classes so they can be wrapped before first use.

    CrewAI imports a native provider lazily inside ``LLM(...)``; if the tracer
    entered earlier, the concrete subclass would not exist yet when we scan for
    ``call`` methods. Importing them up front fixes that. Optional providers
    whose extras are not installed are simply skipped.
    """
    import importlib

    providers = (
        "openai",
        "openai_compatible",
        "anthropic",
        "azure",
        "gemini",
        "bedrock",
        "snowflake",
    )
    for name in providers:
        try:
            importlib.import_module(f"crewai.llms.providers.{name}.completion")
        except Exception:
            pass


def _llm_call_classes() -> list[type]:
    """Return every loaded BaseLLM class that defines its own ``call``.

    ``crewai.LLM`` is a factory-style class: creating ``LLM(...)`` returns a
    provider-specific subclass such as ``OpenAICompletion``, whose ``call``
    method overrides the base one. Patching only ``LLM.call`` therefore misses
    real agent calls, so the tracer wraps every concrete implementation.
    """
    _ensure_provider_classes_imported()
    classes: list[type] = [BaseLLM]
    pending = list(BaseLLM.__subclasses__())
    seen: set[type] = set()
    while pending:
        cls = pending.pop()
        if cls in seen:
            continue
        seen.add(cls)
        classes.append(cls)
        pending.extend(cls.__subclasses__())
    return [cls for cls in classes if "call" in cls.__dict__]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    return None


def _duration_seconds(start: Any, end: Any) -> float | None:
    if not isinstance(start, datetime) or not isinstance(end, datetime):
        return None
    try:
        return round(max(0.0, (end - start).total_seconds()), 4)
    except TypeError:
        return None


def _short(text: Any, limit: int = 500) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit] + "..."


def _task_label(task: Any) -> str:
    if task is None:
        return ""
    name = getattr(task, "name", None)
    if name:
        return _short(name, 160)
    description = getattr(task, "description", None)
    return _short(description, 160)


def _task_agent_role(task: Any) -> str | None:
    agent = getattr(task, "agent", None)
    return getattr(agent, "role", None)


def _safe_value(value: Any, depth: int = 0) -> Any:
    """Convert an arbitrary tool argument/output into JSON-safe data."""
    if depth > 4:
        return _short(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _safe_value(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_value(v, depth + 1) for v in value]
    return _short(value)


def _text_output(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        try:
            import json

            return json.dumps(_safe_value(value), ensure_ascii=False)
        except Exception:  # pragma: no cover - defensive
            pass
    return str(value)


def _usage_snapshot(llm: Any) -> dict[str, int] | None:
    """Read CrewAI's per-LLM token summary as a plain dictionary."""
    getter = getattr(llm, "get_token_usage_summary", None)
    if not callable(getter):
        return None
    try:
        summary = getter()
    except Exception:  # pragma: no cover - defensive
        return None
    if summary is None:
        return None
    if hasattr(summary, "model_dump"):
        raw = summary.model_dump()
    elif isinstance(summary, dict):
        raw = summary
    else:
        raw = {field: getattr(summary, field, 0) for field in USAGE_FIELDS}
    return {field: int(raw.get(field, 0) or 0) for field in USAGE_FIELDS}


def _usage_delta(before: dict[str, int] | None, after: dict[str, int] | None) -> dict[str, int]:
    if before is None or after is None:
        return {field: 0 for field in USAGE_FIELDS}
    return {field: max(0, after.get(field, 0) - before.get(field, 0)) for field in USAGE_FIELDS}


class TraceCollector(AbstractContextManager["TraceCollector"]):
    """Temporary tracer for one evaluation test case."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._llm_calls: list[dict[str, Any]] = []
        self._tool_calls: list[dict[str, Any]] = []
        self._tasks: list[dict[str, Any]] = []
        self._task_starts: dict[str, dict[str, Any]] = {}
        self._registered_handlers: list[tuple[type, Callable[..., Any]]] = []
        self._original_llm_calls: dict[type, Any] = {}
        self._active = False
        self._started_at = 0.0

    # -- context management -------------------------------------------------

    def __enter__(self) -> "TraceCollector":
        if self._active:
            raise RuntimeError("TraceCollector is already active.")
        self._active = True
        self._started_at = time.perf_counter()
        self._install_llm_hook()
        self._register_event_handlers()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            # Event handlers run in a thread pool, so wait for all of them
            # before taking a snapshot or unregistering them.
            crewai_event_bus.flush(timeout=15.0)
        finally:
            self._unregister_event_handlers()
            self._remove_llm_hook()
            self._active = False
        return False

    # -- LLM call hook ------------------------------------------------------

    def _install_llm_hook(self) -> None:
        collector = self

        def make_traced(original: Callable[..., Any]) -> Callable[..., Any]:
            def traced_call(llm_self: Any, *args: Any, **kwargs: Any) -> Any:
                return collector._run_traced_llm_call(original, llm_self, args, kwargs)

            return traced_call

        for cls in _llm_call_classes():
            original = cls.__dict__["call"]
            self._original_llm_calls[cls] = original
            cls.call = make_traced(original)  # type: ignore[method-assign]

    def _remove_llm_hook(self) -> None:
        for cls, original in self._original_llm_calls.items():
            cls.call = original  # type: ignore[method-assign]
        self._original_llm_calls.clear()

    def _run_traced_llm_call(
        self,
        original: Callable[..., Any],
        llm_self: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        # LLM.call(messages, tools=None, callbacks=None, available_functions=None,
        #          from_task=None, from_agent=None, response_model=None)
        from_task = kwargs.get("from_task")
        from_agent = kwargs.get("from_agent")
        if from_task is None and len(args) >= 5:
            from_task = args[4]
        if from_agent is None and len(args) >= 6:
            from_agent = args[5]

        agent_role = getattr(from_agent, "role", None)
        task_name = _task_label(from_task)
        before = _usage_snapshot(llm_self)
        started = _utc_now()
        started_perf = time.perf_counter()
        error_text: str | None = None
        success = False

        try:
            result = original(llm_self, *args, **kwargs)
            success = True
            return result
        except Exception as exc:
            error_text = _short(f"{type(exc).__name__}: {exc}", 500)
            raise
        finally:
            duration = round(max(0.0, time.perf_counter() - started_perf), 4)
            after = _usage_snapshot(llm_self)
            delta = _usage_delta(before, after)
            usage_available = bool(
                before is not None
                and after is not None
                and (delta.get("successful_requests", 0) > 0 or delta.get("total_tokens", 0) > 0)
            )
            record = {
                "agent_role": agent_role,
                "role_label": agent_role or "Clarifier / direct LLM call",
                "task_name": task_name,
                "model": getattr(llm_self, "model", None),
                "started_utc": started,
                "duration_seconds": duration,
                "success": success,
                "error": error_text,
                "usage_available": usage_available,
                "usage": delta,
            }
            with self._lock:
                self._llm_calls.append(record)

    # -- CrewAI event handlers ---------------------------------------------

    def _register_event_handlers(self) -> None:
        event_handlers: list[tuple[type, Callable[..., Any]]] = [
            (TaskStartedEvent, self._on_task_started),
            (TaskCompletedEvent, self._on_task_completed),
            (TaskFailedEvent, self._on_task_failed),
            (ToolUsageFinishedEvent, self._on_tool_finished),
            (ToolUsageErrorEvent, self._on_tool_error),
            (ToolSelectionErrorEvent, self._on_tool_error),
            (ToolValidateInputErrorEvent, self._on_tool_error),
        ]
        for event_type, handler in event_handlers:
            crewai_event_bus.register_handler(event_type, handler)
            self._registered_handlers.append((event_type, handler))

    def _unregister_event_handlers(self) -> None:
        for event_type, handler in self._registered_handlers:
            try:
                crewai_event_bus.off(event_type, handler)
            except Exception:  # pragma: no cover - defensive
                pass
        self._registered_handlers.clear()

    def _on_task_started(self, source: Any, event: TaskStartedEvent) -> None:
        task = getattr(event, "task", None)
        record = {
            "timestamp": event.timestamp,
            "agent_role": _task_agent_role(task) or event.agent_role,
            "task_name": _task_label(task) or _short(event.task_name, 160),
        }
        with self._lock:
            self._task_starts[str(event.task_id or id(event))] = record

    def _on_task_completed(self, source: Any, event: TaskCompletedEvent) -> None:
        task_id = str(event.task_id or "")
        with self._lock:
            started = self._task_starts.pop(task_id, None)
        output = getattr(event, "output", None)
        role = (
            getattr(output, "agent", None)
            or (started or {}).get("agent_role")
            or event.agent_role
        )
        record = {
            "event": "completed",
            "agent_role": role,
            "task_name": (started or {}).get("task_name") or _short(event.task_name, 160),
            "success": True,
            "error": None,
            "duration_seconds": _duration_seconds(
                (started or {}).get("timestamp"), event.timestamp
            ),
            "output_chars": len(getattr(output, "raw", "") or ""),
        }
        with self._lock:
            self._tasks.append(record)

    def _on_task_failed(self, source: Any, event: TaskFailedEvent) -> None:
        task = getattr(event, "task", None)
        task_id = str(event.task_id or "")
        with self._lock:
            started = self._task_starts.pop(task_id, None)
        role = (
            _task_agent_role(task)
            or (started or {}).get("agent_role")
            or event.agent_role
        )
        record = {
            "event": "failed",
            "agent_role": role,
            "task_name": (started or {}).get("task_name")
            or _task_label(task)
            or _short(event.task_name, 160),
            "success": False,
            "error": _short(getattr(event, "error", ""), 500),
            "duration_seconds": _duration_seconds(
                (started or {}).get("timestamp"), event.timestamp
            ),
            "output_chars": 0,
        }
        with self._lock:
            self._tasks.append(record)

    def _on_tool_finished(self, source: Any, event: ToolUsageFinishedEvent) -> None:
        failure = getattr(event, "failure", None)
        error_text = None
        if failure is not None:
            error_text = _short(
                getattr(failure, "message", None) or getattr(failure, "reason", None) or failure,
                500,
            )
        output_text = _text_output(getattr(event, "output", ""))
        record = {
            "event": "finished",
            "agent_role": event.agent_role,
            "task_name": _short(event.task_name, 160),
            "tool_name": event.tool_name,
            "tool_args": _safe_value(event.tool_args),
            "success": failure is None,
            "error": error_text,
            "started_utc": _iso(getattr(event, "started_at", None)),
            "duration_seconds": _duration_seconds(
                getattr(event, "started_at", None), getattr(event, "finished_at", None)
            ),
            "from_cache": bool(getattr(event, "from_cache", False)),
            "output_text": output_text[:8000],
            "output_preview": _short(output_text, 300),
        }
        with self._lock:
            self._tool_calls.append(record)

    def _on_tool_error(self, source: Any, event: Any) -> None:
        record = {
            "event": "error",
            "agent_role": getattr(event, "agent_role", None),
            "task_name": _short(getattr(event, "task_name", ""), 160),
            "tool_name": getattr(event, "tool_name", ""),
            "tool_args": _safe_value(getattr(event, "tool_args", {})),
            "success": False,
            "error": _short(getattr(event, "error", ""), 500),
            "started_utc": None,
            "duration_seconds": None,
            "from_cache": False,
            "output_text": "",
            "output_preview": "",
        }
        with self._lock:
            self._tool_calls.append(record)

    # -- reading results ----------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Return a plain, JSON-safe copy of everything collected so far."""
        with self._lock:
            return {
                "llm_calls": copy.deepcopy(self._llm_calls),
                "tool_calls": copy.deepcopy(self._tool_calls),
                "tasks": copy.deepcopy(self._tasks),
            }
