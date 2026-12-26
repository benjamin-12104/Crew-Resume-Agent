"""Groq request pacing and rate-limit handling.

Groq's free tier has both per-minute limits (RPM/TPM) and per-day limits
(RPD/TPD). CrewAI's ``max_rpm`` helps with bursts inside one crew, but it does
not pace the direct clarifier call, new crews start with a fresh counter, and
SDK/litellm retries can silently turn one failed call into several requests.
This module adds one process-wide, evenly-spaced request pacer and a small
rate-limit handler around every LLM call created by the app.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Callable, TypeVar


T = TypeVar("T")


class GroqRateLimitError(RuntimeError):
    """Actionable error raised when Groq rejects a request with HTTP 429."""


class RequestPacer:
    """Space request starts at least ``min_interval`` seconds apart.

    Unlike a fixed 60-second counter that allows a burst of ``max_rpm`` calls
    at the start of each minute, this reserves evenly-spaced start times across
    all callers sharing the pacer.
    """

    def __init__(
        self,
        max_rpm: int | None,
        *,
        safety_margin_seconds: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_rpm = max_rpm if (max_rpm is not None and max_rpm > 0) else None
        if self.max_rpm is None:
            self.min_interval = 0.0
        else:
            self.min_interval = (60.0 / float(self.max_rpm)) + max(
                0.0, safety_margin_seconds
            )
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_start: float | None = None

    def wait(self) -> float:
        """Wait for this caller's reserved slot and return the slept seconds."""
        if self.min_interval <= 0:
            return 0.0
        with self._lock:
            now = self._clock()
            if self._next_start is None or self._next_start < now:
                start_at = now
            else:
                start_at = self._next_start
            self._next_start = start_at + self.min_interval
        delay = max(0.0, start_at - now)
        if delay > 0:
            self._sleep(delay)
        return delay


_pacers: dict[int, RequestPacer] = {}
_pacers_lock = threading.Lock()


def get_request_pacer(max_rpm: int | None) -> RequestPacer:
    """Return the shared pacer for one RPM setting (process-wide)."""
    key = int(max_rpm or 0)
    with _pacers_lock:
        pacer = _pacers.get(key)
        if pacer is None:
            pacer = RequestPacer(key or None)
            _pacers[key] = pacer
        return pacer


def reset_request_pacers() -> None:
    """Drop cached pacers (useful in tests after changing config)."""
    with _pacers_lock:
        _pacers.clear()


_DAILY_QUOTA_PATTERN = re.compile(
    r"\((?:rpd|tpd)\)|\brequests?\s+per\s+day\b|\btokens?\s+per\s+day\b",
    re.IGNORECASE,
)

_RETRY_AFTER_PATTERN = re.compile(
    r"(?:try again|retry)\s+in\s+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)",
    re.IGNORECASE,
)

_DURATION_TOKEN_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)(?![a-zA-Z])", re.IGNORECASE
)

_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def _is_rate_limit_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status == 429:
        return True
    name = type(exc).__name__.lower()
    return "ratelimit" in name or "rate_limit" in name


def _is_daily_quota_error(text: str) -> bool:
    return bool(_DAILY_QUOTA_PATTERN.search(text or ""))


def _parse_duration(raw: str) -> float | None:
    tokens = _DURATION_TOKEN_PATTERN.findall(raw or "")
    if not tokens:
        return None
    return sum(float(value) * _UNIT_SECONDS[unit.lower()] for value, unit in tokens)


def parse_retry_after_seconds(exc: BaseException) -> float | None:
    """Read Retry-After header or Groq's "try again in ..." hint."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        value = headers.get("retry-after") or headers.get("Retry-After")
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                parsed = _parse_duration(str(value))
                if parsed is not None:
                    return parsed
    match = _RETRY_AFTER_PATTERN.search(str(exc))
    if match:
        return _parse_duration(match.group(1))
    return None


def _short_error(text: str, limit: int = 600) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "..."


def _daily_quota_message(original: str) -> str:
    return (
        "Groq free-tier daily quota is exhausted (requests/day or tokens/day). "
        "Lowering requests-per-minute (RPM) pacing does not reset the daily "
        "quota. Wait for the quota to reset, use a Groq key with remaining "
        "quota, or reduce live workflow/evaluation runs. "
        f"Original error: {_short_error(original)}"
    )


def _transient_limit_message(original: str, retry_seconds: float | None, attempts: int) -> str:
    wait_hint = (
        f" Wait about {retry_seconds:.0f}s before trying again."
        if retry_seconds is not None
        else " Wait for the rate-limit window to reset before trying again."
    )
    return (
        f"Groq rate limit is still active after {attempts} request(s)."
        + wait_hint
        + " The app paces requests globally; reduce concurrent runs or upgrade "
        "your Groq plan if this persists. "
        f"Original error: {_short_error(original)}"
    )


def call_with_rate_limit(
    call: Callable[[], T],
    *,
    pacer: RequestPacer,
    max_retries: int = 1,
    max_wait_seconds: float = 65.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run one logical LLM call with global pacing and safe 429 handling.

    - Every attempt starts through ``pacer.wait()``.
    - Daily RPD/TPD quota errors are not retried (waiting/retrying cannot help
      and used to trigger hidden SDK retry storms).
    - Short per-minute 429s are retried once after the server's suggested wait.
    """
    attempts = 0
    pacer.wait()
    while True:
        try:
            return call()
        except Exception as exc:
            if not _is_rate_limit_error(exc):
                raise
            original = str(exc)
            if _is_daily_quota_error(original):
                raise GroqRateLimitError(_daily_quota_message(original)) from exc

            retry_seconds = parse_retry_after_seconds(exc)
            attempts += 1
            if attempts > max(0, int(max_retries)):
                raise GroqRateLimitError(
                    _transient_limit_message(original, retry_seconds, attempts)
                ) from exc

            wait_seconds = (
                retry_seconds
                if retry_seconds is not None
                else (pacer.min_interval or 60.0)
            )
            if wait_seconds > max_wait_seconds:
                raise GroqRateLimitError(
                    _transient_limit_message(original, retry_seconds, attempts)
                ) from exc

            if wait_seconds > 0:
                sleep(wait_seconds + 0.25)
            pacer.wait()
