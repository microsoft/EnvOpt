"""The hub that hangs off the household. One hop, unlike telecom's two."""
from __future__ import annotations


def hub_of(state, ctx) -> str | None:
    hid = ctx.seed.get("household_id")
    if not hid:
        return None
    row = next((r for r in state.rows("hubs") if r.get("household_id") == hid), None)
    return row.get("hub_id") if row else None
