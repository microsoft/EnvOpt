"""Ids that hang off the person, for scenes that need to break something.

The seed row is a customer. Almost every fault worth simulating lives on their
device, which is two hops away: customer -> line -> device.
"""
from __future__ import annotations

import json


def lines_of(state, customer_id: str) -> list[dict]:
    return [r for r in state.rows("lines") if r.get("customer_id") == customer_id]


def device_of(state, ctx) -> str | None:
    """The device id of the person's first line, or None if they have none."""
    cid = ctx.seed.get("customer_id")
    if not cid:
        return None
    rows = lines_of(state, cid)
    return rows[0].get("device_id") if rows else None


def line_of(state, ctx) -> dict | None:
    """The person's first line, whole. Faults live on it as much as on the
    handset -- a suspended line, a spent data allowance and a roaming setting
    are three of the benchmark's own fault components, and none of them is a
    device_settings column."""
    cid = ctx.seed.get("customer_id")
    if not cid:
        return None
    rows = lines_of(state, cid)
    return rows[0] if rows else None


def allowance(state, line: dict) -> float:
    """The plan's data limit for this line, in GB."""
    for p in state.rows("plans"):
        if p.get("plan_id") == line.get("plan_id"):
            # No guard. A plan whose limit will not parse is bad world data, and
            # answering 0.0 means "this plan has no allowance", which silently
            # turns every allowance fault into nonsense.
            return float(p.get("data_limit_gb") or 0)
    return 0.0


def a_bill_of(state, customer_id: str) -> dict | None:
    """One of this customer's bills, for the suspension faults to hang on."""
    for b in state.rows("bills"):
        if b.get("customer_id") == customer_id:
            return b
    return None


def ids(raw) -> list:
    """A JSON list column comes back as text."""
    if isinstance(raw, list):
        return raw
    # No guard: a JSON list column that will not parse is bad world data, and
    # an empty list reads as "this customer has no lines".
    return json.loads(raw or "[]")


def clear_blockers(world, state, ctx) -> None:
    """Put the line and the bills back to unremarkable, so that whatever the
    scene injects afterwards is the whole of what is wrong.

    A third of this world's lines arrive suspended or pending and seven of its
    bills are overdue, so a person drawn at random plausibly cannot use data for
    a reason no scene touched. Read one such episode: the student looked the
    line up, found it suspended for an overdue bill, said so, and offered to
    take the payment. That is the correct diagnosis and what the domain's policy
    asks for, and the verdict marked it wrong because two handset settings were
    still off.

    This used to be the whole answer, and it was half of one. The benchmark
    declares `overdue_bill_suspension` and `contract_end_suspension` as fault
    components, listed in the task id beside the device ones -- 12% and 10% of
    the tasks the evaluation actually runs. Clearing them silently kept the
    scene honest about what it broke and made it unable to pose a fifth of the
    domain. So this is now the *reset*, and the scene declares the line-level
    faults on top of it like any other.
    """
    cid = ctx.seed.get("customer_id")
    if not cid:
        return
    for line in lines_of(state, cid):
        world.set(state, "lines", {"line_id": line["line_id"]},
                  status="Active", data_used_gb=0, data_refueling_gb=0,
                  roaming_enabled=1, currently_abroad=0,
                  suspension_reason=None, suspended_for_bill_id=None)
    for bill in state.rows("bills"):
        if bill.get("customer_id") == cid and str(bill.get("status")) in (
                "Overdue", "Awaiting Payment", "Disputed"):
            world.set(state, "bills", {"bill_id": bill["bill_id"]}, status="Paid")
