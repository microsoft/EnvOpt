"""Observation helpers shared by benchmark adapters; no evaluator internals."""
from __future__ import annotations

from copy import deepcopy


def from_requests(events):
    """Recover an append-only conversation from recorded real model requests.

    Do not infer correspondence from call names or concatenate repeated prefixes.
    A harness that edits/prunes earlier messages needs its own explicit adapter.
    """
    history = []
    def visible(message):
        return {k: deepcopy(message[k]) for k in ("role", "content", "tool_calls", "tool_call_id", "name")
                if message.get(k) is not None}
    for event in events:
        messages = [visible(m) for m in event["messages"]]
        if messages[:len(history)] != history:
            raise ValueError("Recorded model inputs are not append-only; cannot guess a conversation")
        history = messages
        if event.get("response"):
            history.append(visible(event["response"]))
    return history
