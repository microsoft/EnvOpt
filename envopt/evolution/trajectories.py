"""One complete agent-visible eval trajectory; native provenance stays separate."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from .api import digest, write_json

FORMAT = "envopt.eval_trajectory.v1"
ROLES = {"system", "developer", "user", "assistant", "tool"}


def normalize_call(value):
    """Normalize known representations without repairing invalid model output."""
    original = value
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {"raw": original}
    if not isinstance(value, dict):
        return {"raw": original}
    if set(value) == {"raw"}:
        return deepcopy(value)
    if isinstance(value.get("function"), dict):
        return deepcopy({k: v for k, v in value.items() if k in ("id", "type", "function")})
    if "name" in value:
        function = {"name": value["name"]}
        for key in ("arguments", "args"):
            if key in value:
                function["arguments"] = deepcopy(value[key])
                break
        return {**({"id": value["id"]} if value.get("id") else {}),
                "type": "function", "function": function}
    return {"raw": deepcopy(original)}


def visible_messages(messages: list) -> list[dict]:
    """Keep policy text/calls, but exclude private user-tool turns and results."""
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    private_ids = {c["id"] for m in messages if isinstance(m, dict)
                   for c in (m.get("tool_calls") or []) if isinstance(c, dict) and c.get("id")
                   and (m.get("role") == "user" or c.get("requestor") == "user")}
    result = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise ValueError("Unrecognized recorded message; adapter must handle it explicitly")
        role = message["role"]
        if role == "tool" and (message.get("requestor") == "user" or
                (message.get("tool_call_id") or message.get("id")) in private_ids):
            continue
        public = {k: deepcopy(message[k]) for k in ("role", "content", "name", "tool_call_id")
                  if k in message}
        if role == "tool" and "tool_call_id" not in public and message.get("id"):
            public["tool_call_id"] = message["id"]
        if role == "assistant" and "tool_calls" in message:
            public["tool_calls"] = [normalize_call(c) for c in message["tool_calls"] or []
                                    if not (isinstance(c, dict) and c.get("requestor") == "user")]
        if role == "user" and message.get("tool_calls"):
            continue
        result.append(public)
    return result


def recorded_tools(row: dict):
    """Deduplicate actual presented schemas, never invent schemas from call names."""
    specific = row.get("bench_specific") or {}
    snapshots = specific.get("tools_over_time") or row.get("agent_tool_events") or []
    lists = [event["tools"] for event in snapshots
             if isinstance(event, dict) and isinstance(event.get("tools"), list)]
    tools = row.get("tools")
    if isinstance(tools, list) and (tools or row.get("tools_recorded") or row.get("format") == FORMAT):
        lists.insert(0, tools)
    if not lists:
        return None
    result, seen = [], set()
    for collection in lists:
        for tool in collection:
            if not isinstance(tool, dict):
                raise ValueError("Recorded tool schema must be an object")
            identity = digest(tool)
            if identity not in seen:
                result.append(deepcopy(tool))
                seen.add(identity)
    return result


def termination(value: str) -> str:
    text = str(value or "unknown").lower()
    if text in {"completed", "turn_limit", "context_limit", "infrastructure_error", "unknown"}:
        return text
    if text in {"passed", "wrong_output", "assertion_failed", "agent_stop", "user_stop", "agent_done", "user_done"}:
        return "completed"
    if any(t in text for t in ("max_turn", "max_step", "turn_limit")):
        return "turn_limit"
    if any(t in text for t in ("context_length", "context_limit", "context_window")):
        return "context_limit"
    if any(t in text for t in ("infrastructure", "transport", "api_error")):
        return "infrastructure_error"
    return "unknown"


def normalize(row: dict, *, source_index: int = 0) -> tuple[dict, dict]:
    """Return the small public record and a controller-only source mapping."""
    if row.get("format") == FORMAT:
        validate(row)
        return deepcopy(row), {"id": row["id"], "source_index": source_index}
    benchmark = {"tau2_bench": "tau2"}.get(row.get("benchmark"), row.get("benchmark"))
    native_id = row.get("case_id")
    if not benchmark or not native_id:
        raise ValueError("Native eval record needs benchmark and case_id")
    repeat = row.get("repeat_index")
    native_record = row.get("record_id") or native_id
    identity = digest([benchmark, native_id, native_record, repeat])[:32]
    messages = visible_messages(row.get("messages") or [])
    tools = recorded_tools(row)
    native_end = row.get("termination", "unknown")
    result = {"format": FORMAT, "id": identity, "benchmark": benchmark,
              "category": str(row.get("category") or "unknown"), "messages": messages,
              "tools": tools, "passed": row.get("passed"), "reward": row.get("reward"),
              "termination": termination(native_end)}
    extras = {}
    for key in ("retrieval_config", "services", "task_contract_sha256", "tool_visibility", "interaction_protocol", "policy_input_format", "recording_limitations"):
        value = (row.get("bench_specific") or {}).get(key)
        if value is not None:
            extras[key] = deepcopy(value)
    if not messages:
        extras["recording_limitations"] = ["Agent-visible messages were not recorded; no transcript reconstructed."]
    if tools is None:
        extras.setdefault("recording_limitations", []).append("Presented tool definitions were not recorded.")
    if extras:
        result["bench_specific"] = extras
    validate(result)
    mapping = {"id": identity, "case_id": native_id, "record_id": native_record,
               "repeat_index": repeat, "source_index": source_index,
               "native_termination": native_end, "source_sha256": digest(row)}
    return result, mapping


def validate(row: dict) -> None:
    required = {"format", "id", "benchmark", "category", "messages", "tools", "passed", "reward", "termination"}
    if not required <= row.keys() or set(row) - required - {"bench_specific"} or row["format"] != FORMAT:
        raise ValueError("Invalid unified trajectory fields/version")
    if any(not isinstance(row[k], str) or not row[k] for k in ("id", "benchmark", "category")):
        raise ValueError("Trajectory identity and category must be nonempty strings")
    if row["passed"] is not None and type(row["passed"]) is not bool:
        raise ValueError("Use the official boolean passed result or null")
    reward = row["reward"]
    if reward is not None and (type(reward) not in (float, int) or not math.isfinite(reward) or not 0 <= reward <= 1):
        raise ValueError("Normalized reward must be finite and in [0, 1], or null")
    if row["tools"] is not None and not isinstance(row["tools"], list):
        raise ValueError("tools must be a list or null (not recorded)")
    if termination(row["termination"]) != row["termination"]:
        raise ValueError("Use a normalized termination category")
    if visible_messages(row["messages"]) != row["messages"]:
        raise ValueError("messages must contain only normalized agent-visible content")


def load(path: Path, *, benchmark: str | list[str], allowed_cases: set[str]) -> tuple[list[dict], list[dict]]:
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or not allowed_cases:
        raise ValueError("Need eval records and a nonempty explicit dev allowlist")
    trajectories, mappings, seen = [], [], set()
    for index, row in enumerate(rows):
        if row.get("case_id") not in allowed_cases:
            raise ValueError(f"Case outside the dev protocol: {row.get('case_id')}")
        trajectory, mapping = normalize(row, source_index=index)
        targets = [benchmark] if isinstance(benchmark, str) else benchmark
        if trajectory["benchmark"] not in targets:
            raise ValueError("Benchmark mismatch")
        if not isinstance(benchmark, str) and not row['case_id'].startswith(trajectory['benchmark'] + '/'):
            raise ValueError('Joint case namespace differs from its native benchmark')
        if trajectory["id"] in seen:
            raise ValueError("Duplicate trajectory identity; missing/ambiguous native repeat provenance")
        seen.add(trajectory["id"])
        trajectories.append(trajectory)
        mappings.append(mapping)
    return trajectories, mappings


def persist(rows: list[dict], mappings: list[dict], directory: Path):
    directory = Path(directory)
    for row in rows:
        validate(row)
        write_json(directory / "trajectories" / (row["id"] + ".json"), row)
    manifest = {"format": FORMAT, "trajectories": [{"id": row["id"], "sha256": digest(row)} for row in rows]}
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "sources.json", mappings)
    return manifest
