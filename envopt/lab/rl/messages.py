"""Faithful Chat Completions messages for EnvOpt's multi-tool interaction loop."""
from __future__ import annotations

import json
import secrets


def assistant_message(parsed, *, eos_token: str | None = None) -> dict:
    """Keep text, reasoning and every tool call; framing tokens stay in the loss only."""
    text = parsed.text or ""
    if eos_token and text.endswith(eos_token):
        text = text[:-len(eos_token)]
    message = {"role": "assistant", "content": text or None}
    if parsed.reasoning:
        message["reasoning_content"] = parsed.reasoning
    calls = []
    for call in parsed.tool_uses:
        arguments = call.get("input")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            arguments = {"_raw_arguments": str(arguments)}
        calls.append({"id": "call_" + secrets.token_hex(12), "type": "function",
                      "function": {"name": call.get("name", "tool"),
                                   "arguments": json.dumps(arguments, ensure_ascii=False)}})
    if calls:
        message["tool_calls"] = calls
    return message
