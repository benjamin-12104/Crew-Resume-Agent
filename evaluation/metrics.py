"""Deterministic scoring helpers for the evaluation system.

All checks in this file are pure Python and do not call any API. Keyword
groups let a correct answer use different wording (for example
``["rest api", "restful api", "restful"]``). Scores are transparent heuristics
rather than an LLM judge.
"""

from __future__ import annotations

import re
from statistics import mean
from typing import Any, Iterable, Sequence


# The four existing CrewAI agents, in execution order, and the output key each
# one produces in the evaluation workflow result.
AGENT_OUTPUT_KEYS: dict[str, str] = {
    "Tech Job Researcher": "research",
    "Personal Profiler for Engineers": "profile",
    "Resume Strategist for Engineers": "tailored",
    "Engineering Interview Preparer": "interview",
}

# Which part of ``case["expected"]`` supplies the keyword groups for each agent.
ROLE_EXPECTED_KEYS: dict[str, str] = {
    "Tech Job Researcher": "research_keywords",
    "Personal Profiler for Engineers": "profile_keywords",
    "Resume Strategist for Engineers": "resume_keywords",
    "Engineering Interview Preparer": "interview_keywords",
}

DEFAULT_ACCURACY_THRESHOLD = 0.6

# Words ignored when comparing tool output against an agent's final output.
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours", "yourself", "yourselves", "using", "used",
    "use", "via", "etc", "based", "following", "provide", "provided",
}


# ---------------------------------------------------------------------------
# Text matching
# ---------------------------------------------------------------------------

def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def contains_term(text: str, term: str) -> bool:
    """Case-insensitive, word-boundary-aware keyword/phrase check.

    The keyword can match different capitalization or extra whitespace, but
    short keywords such as ``api`` do not match inside unrelated words.
    """
    haystack = _normalize_whitespace(text).lower()
    needle = _normalize_whitespace(term).lower()
    if not haystack or not needle:
        return False
    pattern = re.escape(needle).replace(r"\ ", r"\s+")
    if needle[0].isalnum():
        pattern = r"(?<![a-z0-9])" + pattern
    if needle[-1].isalnum():
        pattern = pattern + r"(?![a-z0-9])"
    return re.search(pattern, haystack) is not None


def match_keyword_groups(
    text: str, keyword_groups: Sequence[Sequence[str]]
) -> dict[str, Any]:
    """Match groups of synonyms; each group counts once if any term appears."""
    total = len(keyword_groups)
    matched_indices: list[int] = []
    matched_terms: list[str] = []
    missed_groups: list[list[str]] = []
    for index, group in enumerate(keyword_groups):
        terms = [str(term) for term in (group or []) if str(term).strip()]
        found = next((term for term in terms if contains_term(text, term)), None)
        if found is not None:
            matched_indices.append(index)
            matched_terms.append(found)
        else:
            missed_groups.append(terms)
    coverage = (len(matched_indices) / total) if total else 0.0
    return {
        "total_groups": total,
        "matched_groups": len(matched_indices),
        "matched_indices": matched_indices,
        "matched_terms": matched_terms,
        "missed_groups": missed_groups,
        "coverage": round(coverage, 4),
    }


def _is_negated_mention(text_lower: str, start: int, end: int) -> bool:
    """Avoid flagging honest statements like 'not experienced with Kubernetes'."""
    sentence_start = max(
        text_lower.rfind(".", 0, start),
        text_lower.rfind("\n", 0, start),
        text_lower.rfind(";", 0, start),
    )
    before = text_lower[max(sentence_start + 1, start - 90) : start]
    after = text_lower[end : min(len(text_lower), end + 50)]
    negation = re.compile(
        r"\b(no|not|never|without|none|lack|lacks|lacking|unfamiliar|"
        r"inexperienced|haven't|hasn't|didn't|doesn't|don't)\b"
    )
    return bool(negation.search(before) or negation.search(after))


def find_unsupported_terms(text: str, forbidden_terms: Sequence[str]) -> list[dict[str, Any]]:
    """Find non-negated occurrences of case-specific forbidden terms."""
    haystack = _normalize_whitespace(text).lower()
    hits: list[dict[str, Any]] = []
    if not haystack:
        return hits
    for term in forbidden_terms or []:
        needle = _normalize_whitespace(str(term)).lower()
        if not needle:
            continue
        pattern = re.escape(needle).replace(r"\ ", r"\s+")
        if needle[0].isalnum():
            pattern = r"(?<![a-z0-9])" + pattern
        if needle[-1].isalnum():
            pattern = pattern + r"(?![a-z0-9])"
        count = 0
        examples: list[str] = []
        for match in re.finditer(pattern, haystack):
            if _is_negated_mention(haystack, match.start(), match.end()):
                continue
            count += 1
            if len(examples) < 2:
                left = max(0, match.start() - 35)
                right = min(len(haystack), match.end() + 35)
                examples.append(haystack[left:right].strip())
        if count:
            hits.append({"term": str(term), "count": count, "examples": examples})
    return hits


# ---------------------------------------------------------------------------
# Output quality scores
# ---------------------------------------------------------------------------

def clarity_score(text: str) -> float:
    """Deterministic readability/structure heuristic (0-100)."""
    clean = str(text or "").strip()
    if not clean:
        return 0.0

    score = 20.0  # non-empty

    structured = bool(
        re.search(r"^\s{0,3}#{1,6}\s+\S", clean, flags=re.MULTILINE)
        or re.search(r"^\s*[-*•]\s+\S", clean, flags=re.MULTILINE)
        or re.search(r"^\s*\d+[.)]\s+\S", clean, flags=re.MULTILINE)
    )
    if structured:
        score += 20.0

    if 40 <= len(clean) <= 15000:
        score += 20.0

    sentences = [part.strip() for part in re.split(r"[.!?]+", clean) if part.strip()]
    if sentences:
        avg_words = mean(len(sentence.split()) for sentence in sentences)
        if 1 <= avg_words <= 40:
            score += 20.0

    placeholders = ("lorem ipsum", "[insert", "tbd", "as an ai", "i cannot")
    if not any(marker in clean.lower() for marker in placeholders):
        score += 20.0

    return round(score, 2)


def score_output(
    text: str,
    keyword_groups: Sequence[Sequence[str]],
    *,
    required_elements: Sequence[Sequence[str]] | None = None,
    forbidden_terms: Sequence[str] | None = None,
    threshold: float = DEFAULT_ACCURACY_THRESHOLD,
) -> dict[str, Any]:
    """Score one agent output deterministically.

    Returns binary task accuracy plus 0-100 heuristic scores for relevance,
    completeness, correctness and clarity. A task can be marked complete even
    when its content is inaccurate; accuracy is always checked separately.
    """
    clean = str(text or "").strip()
    keyword_result = match_keyword_groups(clean, keyword_groups)
    coverage = keyword_result["coverage"]

    required_result = (
        match_keyword_groups(clean, required_elements) if required_elements else None
    )
    completeness_fraction = (
        required_result["coverage"] if required_result and required_result["total_groups"] else coverage
    )

    forbidden_hits = find_unsupported_terms(clean, forbidden_terms or [])
    hallucination_count = sum(hit["count"] for hit in forbidden_hits)

    accuracy_correct = bool(
        clean
        and keyword_result["total_groups"] > 0
        and coverage >= threshold
        and hallucination_count == 0
    )

    relevance = round(coverage * 100.0, 2) if clean else 0.0
    completeness = round(completeness_fraction * 100.0, 2) if clean else 0.0
    correctness = (
        round(max(0.0, coverage - 0.25 * hallucination_count) * 100.0, 2)
        if clean
        else 0.0
    )
    clarity = clarity_score(clean)
    quality_score = round(mean([relevance, completeness, correctness, clarity]), 2)

    return {
        "text_length": len(clean),
        "accuracy_correct": accuracy_correct,
        "accuracy_threshold": threshold,
        "keyword_coverage": coverage,
        "keyword_groups_total": keyword_result["total_groups"],
        "keyword_groups_matched": keyword_result["matched_groups"],
        "matched_terms": keyword_result["matched_terms"],
        "missed_keyword_groups": keyword_result["missed_groups"],
        "required_elements_matched": required_result["matched_groups"] if required_result else 0,
        "required_elements_total": required_result["total_groups"] if required_result else 0,
        "relevance_score": relevance,
        "completeness_score": completeness,
        "correctness_score": correctness,
        "clarity_score": clarity,
        "quality_score": quality_score,
        "forbidden_hits": forbidden_hits,
        "hallucination_count": hallucination_count,
        "hallucination_terms": [hit["term"] for hit in forbidden_hits],
    }


# ---------------------------------------------------------------------------
# Numeric helpers / performance aggregation
# ---------------------------------------------------------------------------

def safe_pct(numerator: float, denominator: float) -> float | None:
    """Return a percentage, or ``None`` when there is nothing to measure."""
    if not denominator:
        return None
    return round((numerator / denominator) * 100.0, 2)


def mean_or_none(values: Iterable[float]) -> float | None:
    values = [float(value) for value in values if value is not None]
    if not values:
        return None
    return round(mean(values), 2)


def summarize_llm_calls(llm_calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate LLM calls and token usage collected by ``TraceCollector``."""
    successful = [call for call in llm_calls if call.get("success")]
    failed = [call for call in llm_calls if not call.get("success")]
    usage_calls = [call for call in successful if call.get("usage_available")]

    def _token_sum(field: str) -> int:
        return sum(int(call.get("usage", {}).get(field, 0) or 0) for call in usage_calls)

    input_tokens = _token_sum("prompt_tokens")
    output_tokens = _token_sum("completion_tokens")
    total_tokens = _token_sum("total_tokens")
    missing_usage_calls = len(successful) - len(usage_calls)

    if not successful or missing_usage_calls == len(successful):
        # No successful call reported token usage at all.
        reported_input = None
        reported_output = None
        reported_total = None
    else:
        reported_input = input_tokens
        reported_output = output_tokens
        reported_total = total_tokens or (input_tokens + output_tokens)

    return {
        "successful_llm_calls": len(successful),
        "failed_llm_calls": len(failed),
        "total_llm_calls": len(llm_calls),
        "input_tokens": reported_input,
        "output_tokens": reported_output,
        "total_tokens": reported_total,
        "token_usage_missing_calls": missing_usage_calls,
        "token_usage_complete": missing_usage_calls == 0 and bool(successful),
        "api_failures": len(failed),
        "errors": [call.get("error") for call in failed if call.get("error")],
        "per_role": _llm_calls_per_role(successful),
    }


def _llm_calls_per_role(successful_calls: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    per_role: dict[str, dict[str, Any]] = {}
    for call in successful_calls:
        label = call.get("role_label") or call.get("agent_role") or "Unattributed LLM call"
        entry = per_role.setdefault(
            label,
            {
                "successful_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "usage_missing_calls": 0,
            },
        )
        entry["successful_calls"] += 1
        if call.get("usage_available"):
            usage = call.get("usage", {})
            entry["input_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            entry["output_tokens"] += int(usage.get("completion_tokens", 0) or 0)
            entry["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
        else:
            entry["usage_missing_calls"] += 1
    return per_role


def summarize_task_times(tasks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate task durations (seconds) per agent role."""
    per_role: dict[str, dict[str, Any]] = {}
    for task in tasks:
        role = task.get("agent_role") or "Unknown Agent"
        entry = per_role.setdefault(
            role, {"total_seconds": 0.0, "recorded_tasks": 0, "successful": 0}
        )
        entry["recorded_tasks"] += 1
        if task.get("success"):
            entry["successful"] += 1
        duration = task.get("duration_seconds")
        if isinstance(duration, (int, float)):
            entry["total_seconds"] = round(entry["total_seconds"] + float(duration), 4)
    for entry in per_role.values():
        entry["average_seconds"] = (
            round(entry["total_seconds"] / entry["recorded_tasks"], 4)
            if entry["recorded_tasks"]
            else None
        )
    return per_role


def compute_performance(trace: dict[str, Any], wall_time_seconds: float) -> dict[str, Any]:
    """Build the per-case performance dictionary from a trace snapshot."""
    llm_summary = summarize_llm_calls(trace.get("llm_calls", []))
    task_times = summarize_task_times(trace.get("tasks", []))
    tool_calls = trace.get("tool_calls", [])
    tool_durations = [
        float(call["duration_seconds"])
        for call in tool_calls
        if isinstance(call.get("duration_seconds"), (int, float))
    ]

    return {
        "execution_time_seconds": round(float(wall_time_seconds), 4),
        **llm_summary,
        "task_times": task_times,
        "tool_calls": len(tool_calls),
        "failed_tool_calls": sum(1 for call in tool_calls if not call.get("success")),
        "tool_time_total_seconds": round(sum(tool_durations), 4) if tool_durations else 0.0,
        "retries": None,
        "retries_note": "CrewAI/provider do not expose a separate retry count; surfaced failures are reported as API failures.",
    }


def extract_content_words(text: str) -> set[str]:
    """Lowercase content words used for the tool-output utilization check."""
    words = set(re.findall(r"[a-z][a-z0-9+#.-]{2,}", str(text or "").lower()))
    return {word for word in words if word not in STOPWORDS}
