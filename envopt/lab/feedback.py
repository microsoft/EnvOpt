"""Publish dev outcomes and agent-visible messages, never native grader internals."""
from __future__ import annotations

import json
from pathlib import Path

if "." in __package__:
    from ..evolution.observations import public_tool_events
    from ..evolution.trajectories import normalize
else:
    from evolution.observations import public_tool_events
    from evolution.trajectories import normalize


def public_case(row: dict, *, include_tool_events: bool = False) -> dict:
    fields = ("case_id", "benchmark", "category", "passed", "reward", "repeat_index", "record_id")
    result = {key: row[key] for key in fields if key in row}
    visible, _ = normalize(row)
    result.update(messages=visible["messages"], tools=visible["tools"],
                  tools_recorded=visible["tools"] is not None, termination=visible["termination"])
    if visible.get("bench_specific"):
        result["bench_specific"] = visible["bench_specific"]
    if include_tool_events and (events := public_tool_events(row)):
        result["agent_tool_events"] = events
    result["user_request"] = next((message["content"] for message in visible["messages"]
                                   if message["role"] == "user" and isinstance(message.get("content"), str)), "")
    return result


def publish(source: Path, destination: Path, metrics: dict, *, include_tool_events: bool = False) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    cases = [public_case(row, include_tool_events=include_tool_events)
             for row in json.loads((source / "eval_cases.json").read_text())]
    (destination / "eval_cases.json").write_text(json.dumps(cases, ensure_ascii=False))
    (destination / "eval_results.json").write_text(json.dumps({"metrics": metrics}, indent=2))
