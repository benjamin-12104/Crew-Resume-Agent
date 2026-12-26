"""Tests for global Groq request pacing and safe 429 handling."""

from __future__ import annotations

from typing import Any, Callable

import litellm
import pytest

from crew_resume_agent import crew
from crew_resume_agent.config import (
    CREW_MAX_RPM,
    GROQ_API_BASE_URL,
    GROQ_LLM_MODEL,
    GROQ_MAX_TOKENS,
)
from crew_resume_agent.crew import RateLimitedGroqLLM, create_llm
from crew_resume_agent.rate_limit import (
    GroqRateLimitError,
    RequestPacer,
    call_with_rate_limit,
    get_request_pacer,
    parse_retry_after_seconds,
    reset_request_pacers,
)


RPD_MESSAGE = (
    "Rate limit reached for model `openai/gpt-oss-120b` on requests per day "
    "(RPD): Limit 100, Used 100, Requested 1. "
    "Please try again in 14m24s."
)


class _FakeRateLimitError(Exception):
    def __init__(self, message: str, *, status_code: int = 429) -> None:
        super().__init__(message)
        self.status_code = status_code


class _StubPacer:
    """Minimal pacer for retry tests (records waits without sleeping)."""

    def __init__(self, min_interval: float = 0.0) -> None:
        self.min_interval = min_interval
        self.waits = 0

    def wait(self) -> float:
        self.waits += 1
        return 0.0


def test_request_pacer_spaces_every_request_evenly_from_a_fake_clock() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    pacer = RequestPacer(
        2, safety_margin_seconds=0.0, clock=clock, sleep=sleep
    )

    assert pacer.wait() == 0.0
    first_slot = pacer.wait()
    second_slot = pacer.wait()
    assert first_slot == 30.0
    assert second_slot == 30.0
    assert sleeps == [30.0, 30.0]

    # Once the clock has caught up, the next request starts immediately.
    now[0] = 100.0
    assert pacer.wait() == 0.0


def test_get_request_pacer_is_process_wide_and_resettable() -> None:
    reset_request_pacers()
    try:
        first = get_request_pacer(2)
        same = get_request_pacer(2)
        other_setting = get_request_pacer(1)
        assert first is same
        assert first is not other_setting
        assert first.min_interval < other_setting.min_interval

        reset_request_pacers()
        assert get_request_pacer(2) is not first
    finally:
        reset_request_pacers()


def test_parse_retry_after_reads_groq_duration_and_header() -> None:
    exc = _FakeRateLimitError(RPD_MESSAGE)
    assert parse_retry_after_seconds(exc) == 14 * 60 + 24

    header_exc = _FakeRateLimitError("too many requests")
    header_exc.response = type(  # type: ignore[attr-defined]
        "Resp", (), {"headers": {"retry-after": "2.5"}}
    )()
    assert parse_retry_after_seconds(header_exc) == 2.5


def test_call_with_rate_limit_does_not_retry_daily_rpd_quota() -> None:
    pacer = _StubPacer()
    tries = 0
    sleeps: list[float] = []

    def call() -> str:
        nonlocal tries
        tries += 1
        raise _FakeRateLimitError(RPD_MESSAGE)

    with pytest.raises(GroqRateLimitError, match="daily quota"):
        call_with_rate_limit(
            call,
            pacer=pacer,  # type: ignore[arg-type]
            max_retries=5,
            sleep=sleeps.append,
        )

    assert tries == 1
    assert pacer.waits == 1
    assert sleeps == []


def test_call_with_rate_limit_retries_a_short_429_once_then_succeeds() -> None:
    pacer = _StubPacer()
    outcomes: list[Callable[[], str]] = [
        _FakeRateLimitError("Rate limit reached; try again in 5s"),
        "recovered",
    ]
    tries = 0
    sleeps: list[float] = []

    def call() -> str:
        nonlocal tries
        tries += 1
        outcome = outcomes[tries - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    result = call_with_rate_limit(
        call,
        pacer=pacer,  # type: ignore[arg-type]
        max_retries=1,
        max_wait_seconds=65,
        sleep=sleeps.append,
    )

    assert result == "recovered"
    assert tries == 2
    assert sleeps == [5.25]
    assert pacer.waits == 2


def test_call_with_rate_limit_stops_after_bounded_retry_and_surfaces_error() -> None:
    pacer = _StubPacer()
    sleeps: list[float] = []
    tries = 0

    def call() -> str:
        nonlocal tries
        tries += 1
        raise _FakeRateLimitError("Rate limit reached; try again in 1s")

    with pytest.raises(GroqRateLimitError, match="still active after 2"):
        call_with_rate_limit(
            call,
            pacer=pacer,  # type: ignore[arg-type]
            max_retries=1,
            sleep=sleeps.append,
        )

    assert tries == 2
    assert sleeps == [1.25]


def test_call_with_rate_limit_does_not_sleep_for_long_retry_hints() -> None:
    pacer = _StubPacer()
    sleeps: list[float] = []
    tries = 0

    def call() -> str:
        nonlocal tries
        tries += 1
        raise _FakeRateLimitError("Rate limit reached; try again in 120s")

    with pytest.raises(GroqRateLimitError, match="Wait about 120s"):
        call_with_rate_limit(
            call,
            pacer=pacer,  # type: ignore[arg-type]
            max_retries=1,
            max_wait_seconds=65,
            sleep=sleeps.append,
        )
    assert tries == 1
    assert sleeps == []


def test_call_with_rate_limit_passes_other_errors_through() -> None:
    pacer = _StubPacer()

    def call() -> str:
        raise ValueError("not a rate limit")

    with pytest.raises(ValueError, match="not a rate limit"):
        call_with_rate_limit(call, pacer=pacer, max_retries=3)  # type: ignore[arg-type]
    assert pacer.waits == 1


def test_create_llm_forwards_retry_disabling_params_to_litellm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = create_llm("test-key")
    assert isinstance(llm, RateLimitedGroqLLM)
    assert llm.model == GROQ_LLM_MODEL
    assert llm.base_url == GROQ_API_BASE_URL
    assert llm.max_tokens == GROQ_MAX_TOKENS
    assert llm.additional_params == {"num_retries": 0, "max_retries": 0}

    params = llm._prepare_completion_params(
        [{"role": "user", "content": "hello"}]
    )
    assert params["num_retries"] == 0
    assert params["max_retries"] == 0
    assert params["base_url"] == GROQ_API_BASE_URL


def test_rate_limited_call_sends_one_request_for_rpd_and_paces_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pacer = _StubPacer()
    requested_rpms: list[int] = []

    def fake_pacer(max_rpm: int | None) -> _StubPacer:
        requested_rpms.append(int(max_rpm or 0))
        return pacer

    monkeypatch.setattr(crew, "get_request_pacer", fake_pacer)

    completion_calls: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Any:
        completion_calls.append(kwargs)
        raise _FakeRateLimitError(RPD_MESSAGE)

    monkeypatch.setattr(litellm, "completion", fake_completion)

    llm = create_llm("test-key")
    with pytest.raises(GroqRateLimitError) as exc_info:
        llm.call("hello")

    assert len(completion_calls) == 1
    assert completion_calls[0]["num_retries"] == 0
    assert completion_calls[0]["max_retries"] == 0
    assert requested_rpms == [CREW_MAX_RPM]
    assert pacer.waits == 1
    message = str(exc_info.value)
    assert "daily quota" in message
    assert "RPD" in message or "requests per day" in message
