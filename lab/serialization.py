"""Conversions at the EnvOpt-to-trainer boundary."""
from __future__ import annotations

import json


def to_swift(messages: list[dict]) -> list[dict]:
    """Convert OpenAI tool calls to the message roles consumed by ms-swift."""
    out: list[dict] = []
    for message in messages:
        role = message.get("role")
        reasoning = (message.get("reasoning_content") or "").strip()
        if role == "assistant" and message.get("tool_calls"):
            if reasoning:
                out.append({
                    "role": "assistant",
                    "content": reasoning if "<think>" in reasoning
                    else f"<think>\n{reasoning}\n</think>",
                })
            for call in message["tool_calls"]:
                function = call.get("function") or {}
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                out.append({
                    "role": "tool_call",
                    "content": json.dumps({
                        "name": function.get("name", ""),
                        "arguments": arguments,
                    }, ensure_ascii=False),
                })
        elif role == "assistant":
            content = message.get("content") or ""
            if reasoning and "<think>" not in content:
                content = f"<think>\n{reasoning}\n</think>\n\n{content}"
            out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": role, "content": message.get("content") or ""})
    return out
