"""Public tool-visibility observations; never copy a benchmark's grader payload."""
from __future__ import annotations

from copy import deepcopy


def public_tool_events(row: dict) -> list[dict]:
    """Normalize recorded agent inputs without inventing message alignment.

    BFCL's legacy adapter called its one-based inference-step counter
    `after_messages`. It is NOT an offset in the normalized message array.
    The tools came from native inference_input.tools, not candidate/gold tools.
    """
    events = row.get("agent_tool_events")
    legacy = events is None and row.get("benchmark") == "bfcl"
    if legacy:
        events = (row.get("bench_specific") or {}).get("tools_over_time")
    if events is None:
        return []
    if not isinstance(events, list):
        raise ValueError("Agent tool events must be a list")
    result, previous = [], 0
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Malformed tool-visibility observation")
        step = event.get("after_messages" if legacy else "inference_step")
        tools = event.get("tools")
        if type(step) is not int or step <= previous or not isinstance(tools, list) or any(
                not isinstance(tool, dict) for tool in tools):
            raise ValueError("Tool visibility needs ordered native steps and recorded tool schemas")
        if not legacy and event.get("position_basis") != "native_inference_step_ordinal":
            raise ValueError("Do not guess the coordinate system of tool observations")
        result.append({"inference_step": step, "tools": deepcopy(tools),
                       "position_basis": "native_inference_step_ordinal",
                       "scope": "Agent-visible tool definitions at this recorded inference step; not a normalized-message offset or a union visible from the beginning."})
        previous = step
    return result
