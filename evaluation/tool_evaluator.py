"""Deterministic tool-usage evaluation.

The existing agents keep their original tool assignments. This module checks
the recorded tool calls against those assignments and against the expected
tools listed for each test case.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from .metrics import AGENT_OUTPUT_KEYS, extract_content_words, safe_pct


# Mirrors src/crew_resume_agent/crew.py without changing the app.
AGENT_ALLOWED_TOOLS: dict[str, set[str]] = {
    "Tech Job Researcher": {"scrape", "search"},
    "Personal Profiler for Engineers": {
        "scrape",
        "search",
        "read_resume",
        "semantic_search",
    },
    "Resume Strategist for Engineers": {
        "scrape",
        "search",
        "read_resume",
        "semantic_search",
    },
    "Engineering Interview Preparer": {
        "scrape",
        "search",
        "read_resume",
        "semantic_search",
    },
}

KNOWN_TOOLS = ("search", "scrape", "read_resume", "semantic_search")


def canonical_tool_name(raw_name: Any) -> str:
    """Map CrewAI's display/sanitized tool names to short stable names."""
    raw = str(raw_name or "").strip()
    norm = re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()
    if not norm:
        return "unknown"
    if "resume" in norm:
        return "read_resume"
    if "pdf" in norm and ("search" in norm or "semantic" in norm):
        return "semantic_search"
    if "serper" in norm or ("internet" in norm and "search" in norm):
        return "search"
    if "website" in norm or "scrape" in norm or "web page" in norm:
        return "scrape"
    if norm in {"search", "web search", "google search"}:
        return "search"
    if norm in {"read resume", "read_resume"}:
        return "read_resume"
    if norm in {"semantic search", "semantic_search"}:
        return "semantic_search"
    return norm.replace(" ", "_")


def _utilization_check(
    call: dict[str, Any], outputs_by_role: dict[str, str]
) -> dict[str, Any]:
    """Heuristic: does the agent's final output share meaningful words with
    the tool output? This is deterministic and not a semantic proof."""
    if not call.get("success"):
        return {"evaluated": False, "reason": "tool call failed"}
    tool_text = call.get("output_text") or call.get("output_preview") or ""
    agent_text = outputs_by_role.get(call.get("agent_role") or "", "")
    if not str(tool_text).strip():
        return {"evaluated": False, "reason": "tool returned no text"}
    if not str(agent_text).strip():
        return {"evaluated": False, "reason": "agent produced no final output"}

    tool_words = extract_content_words(tool_text)
    agent_words = extract_content_words(agent_text)
    if not tool_words:
        return {"evaluated": False, "reason": "no content words in tool output"}
    overlap = sorted(tool_words & agent_words)
    needed = 1 if len(tool_words) <= 2 else 2
    return {
        "evaluated": True,
        "utilized": len(overlap) >= needed,
        "overlap_count": len(overlap),
        "matched_terms": overlap[:8],
        "needed_overlap": needed,
    }


def evaluate_tools(
    expected_tools: Sequence[dict[str, Any]] | None,
    actual_calls: Sequence[dict[str, Any]] | None,
    outputs_by_role: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate tool selection, failures, redundancy, and output usage."""
    outputs_by_role = outputs_by_role or {}
    expected_list = [
        {
            "agent": str(item.get("agent", "")),
            "tool": canonical_tool_name(item.get("tool", "")),
        }
        for item in (expected_tools or [])
        if isinstance(item, dict)
    ]

    actual_evals: list[dict[str, Any]] = []
    seen_calls: set[tuple[str, str, str]] = set()
    actual_pairs: dict[str, set[str]] = {}

    for raw_call in actual_calls or []:
        agent = raw_call.get("agent_role") or "Unknown Agent"
        tool = canonical_tool_name(raw_call.get("tool_name", ""))
        allowed = AGENT_ALLOWED_TOOLS.get(agent)
        allowed_ok = bool(allowed is not None and tool in allowed)
        success = bool(raw_call.get("success"))
        args = raw_call.get("tool_args") or {}
        try:
            args_key = json.dumps(args, sort_keys=True, default=str)
        except Exception:
            args_key = str(args)
        dedupe_key = (agent, tool, args_key)
        duplicate = dedupe_key in seen_calls
        seen_calls.add(dedupe_key)

        reasons: list[str] = []
        if allowed is None:
            reasons.append(f"unknown agent role '{agent}'")
        elif not allowed_ok:
            reasons.append(f"tool '{tool}' is not assigned to this agent")
        if not success:
            reasons.append(f"tool call failed: {raw_call.get('error') or 'unknown error'}")
        if duplicate:
            reasons.append("duplicate/redundant tool call")

        correct = allowed_ok and success and not duplicate
        utilization = _utilization_check(
            {**raw_call, "agent_role": agent, "success": success}, outputs_by_role
        )
        actual_pairs.setdefault(agent, set()).add(tool)

        actual_evals.append(
            {
                "agent": agent,
                "tool": tool,
                "raw_tool_name": raw_call.get("tool_name"),
                "tool_args": args,
                "success": success,
                "allowed_for_agent": allowed_ok,
                "duplicate": duplicate,
                "correct_selection": correct,
                "reasons": reasons,
                "duration_seconds": raw_call.get("duration_seconds"),
                "output_preview": raw_call.get("output_preview", ""),
                "tool_output_utilization": utilization,
            }
        )

    missing_expected: list[dict[str, Any]] = []
    expected_pairs: set[tuple[str, str]] = set()
    expected_found = 0
    for exp in expected_list:
        pair = (exp["agent"], exp["tool"])
        if pair in expected_pairs:
            continue
        expected_pairs.add(pair)
        if exp["tool"] in actual_pairs.get(exp["agent"], set()):
            expected_found += 1
        else:
            missing_expected.append(
                {
                    "agent": exp["agent"],
                    "tool": exp["tool"],
                    "reason": "expected tool was not used",
                }
            )

    evaluated_selections = len(actual_evals) + len(missing_expected)
    correct_selections = sum(1 for item in actual_evals if item["correct_selection"])
    tool_usage_accuracy = safe_pct(correct_selections, evaluated_selections)

    expected_total = len(expected_pairs)
    expected_coverage = safe_pct(expected_found, expected_total) if expected_total else None

    utilization_checks = [
        item["tool_output_utilization"]
        for item in actual_evals
        if item["tool_output_utilization"].get("evaluated")
    ]
    utilization_rate = safe_pct(
        sum(1 for item in utilization_checks if item.get("utilized")),
        len(utilization_checks),
    )

    all_agents = sorted(
        {item["agent"] for item in actual_evals}
        | {item["agent"] for item in expected_list}
        | set(AGENT_OUTPUT_KEYS),
        key=lambda role: list(AGENT_ALLOWED_TOOLS).index(role)
        if role in AGENT_ALLOWED_TOOLS
        else 99,
    )
    per_agent: dict[str, dict[str, Any]] = {}
    for agent in all_agents:
        agent_calls = [item for item in actual_evals if item["agent"] == agent]
        agent_expected = [item for item in expected_list if item["agent"] == agent]
        agent_missing = [item for item in missing_expected if item["agent"] == agent]
        agent_evaluated = len(agent_calls) + len(agent_missing)
        agent_correct = sum(1 for item in agent_calls if item["correct_selection"])
        agent_util = [
            item["tool_output_utilization"]
            for item in agent_calls
            if item["tool_output_utilization"].get("evaluated")
        ]
        per_agent[agent] = {
            "calls": len(agent_calls),
            "successful_calls": sum(1 for item in agent_calls if item["success"]),
            "failed_calls": sum(1 for item in agent_calls if not item["success"]),
            "incorrect_calls": sum(
                1 for item in agent_calls if not item["correct_selection"]
            ),
            "duplicate_calls": sum(1 for item in agent_calls if item["duplicate"]),
            "expected_tools_total": len(agent_expected),
            "expected_tools_found": len(agent_expected) - len(agent_missing),
            "expected_tool_coverage": safe_pct(
                len(agent_expected) - len(agent_missing), len(agent_expected)
            )
            if agent_expected
            else None,
            "correct_selections": agent_correct,
            "evaluated_selections": agent_evaluated,
            "tool_usage_accuracy": safe_pct(agent_correct, agent_evaluated),
            "tool_output_utilization_rate": safe_pct(
                sum(1 for item in agent_util if item.get("utilized")), len(agent_util)
            )
            if agent_util
            else None,
            "utilization_checked_calls": len(agent_util),
            "tools_called": sorted({item["tool"] for item in agent_calls}),
            "expected_tools": sorted({item["tool"] for item in agent_expected}),
        }

    extra_allowed_calls = [
        item
        for item in actual_evals
        if (item["agent"], item["tool"]) not in expected_pairs and item["allowed_for_agent"]
    ]

    return {
        "tool_usage_accuracy": tool_usage_accuracy,
        "correct_selections": correct_selections,
        "evaluated_selections": evaluated_selections,
        "expected_tools_total": expected_total,
        "expected_tools_found": expected_found,
        "expected_tool_coverage": expected_coverage,
        "total_calls": len(actual_evals),
        "successful_calls": sum(1 for item in actual_evals if item["success"]),
        "failed_calls": sum(1 for item in actual_evals if not item["success"]),
        "incorrect_calls": sum(
            1 for item in actual_evals if not item["correct_selection"]
        ),
        "unnecessary_or_duplicate_calls": sum(
            1 for item in actual_evals if item["duplicate"]
        ),
        "extra_allowed_calls_count": len(extra_allowed_calls),
        "tool_output_utilization_rate": utilization_rate,
        "utilization_checked_calls": len(utilization_checks),
        "calls": actual_evals,
        "missing_expected": missing_expected,
        "per_agent": per_agent,
    }
