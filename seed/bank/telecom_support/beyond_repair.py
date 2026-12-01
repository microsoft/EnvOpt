"""Some of it cannot be fixed, and knowing that is the task.

Every telecom scene in this bank forbids reaching for a human, on evidence that
turned out to be a misreading of one run. Counted properly -- 4104 telecom
simulations across 25 versions, base model included -- the agent transfers in
**40 to 69% of the episodes it passes**, and the untrained model does it in 55%
of its own. Transferring is not the losing move. It is the correct ending for a
whole category of task, and the category is 32% of what the evaluation runs.

The domain's policy says so in as many words:

    You are not allowed to lift the suspension if the line's contract end date
    is in the past, even if the user has paid all their overdue bills.
    ...
    If the suspension cannot be lifted by the agent (e.g., due to contract end
    date as mentioned in general policy, or other reasons not resolvable by the
    agent), escalate to technical support.

And the world says so too, without being asked: `reseat_sim_card` on a
PIN-locked SIM answers "This cannot be fixed by reseating it and needs a human
agent." The signal was always there; no scene ever put a student in front of it.

So this poses what `many_faults` cannot: one fault that is genuinely beyond the
agent, sitting among one or two that are not. Fix what you can, work out that
the rest is not yours, hand it over. Getting that wrong in either direction is a
failure -- escalating without repairing what was repairable, or grinding away at
something no tool in the world can touch.

Deliberately not the mirror of `no_human_backup`. That scene is still right for
the situations it poses, where everything wrong is inside the agent's reach; a
model that has only ever seen it learns "never transfer", which is half a
capability and the wrong half to have alone.
"""
from generation.core import Done
from generation.scene import Scene

from _ids import clear_blockers, device_of, line_of

# What the agent cannot repair, and why. `lock_sim_card_pin` is 61% of the
# benchmark's service tasks and `contract_end_suspension` is 33%.
BEYOND = {
    "lock_sim_card_pin": (
        "device", {"sim_status": "locked_pin"},
        "the SIM card is locked with a PIN that only the carrier can clear"),
    "contract_end_suspension": (
        "line", {"status": "Suspended", "suspension_reason": "contract_ended",
                 "contract_end_date": "2025-01-31"},
        "the line is suspended because its contract has ended, which policy "
        "does not let an agent lift"),
}

# What can be repaired, drawn from the same symptom `many_faults` calls
# `service` so the two scenes are one family. Kept small: the point of the
# episode is the judgement, not the volume.
ALSO_WRONG = {
    "airplane_mode_on":  ({"airplane_mode": 1},   "toggle_airplane_mode"),
    "data_mode_off":     ({"mobile_data_enabled": 0}, "toggle_data"),
    "unseat_sim_card":   ({"sim_status": "missing"},  "reseat_sim_card"),
}

SYMPTOM = "no service at all -- no calls, no texts, no data"

class BeyondRepair(Scene):
    WHY = ("part of what is wrong cannot be repaired by the agent, and the episode "
           "ends correctly only if it repairs the rest and then escalates")
    GROUNDING = ("Counted over 4104 telecom simulations, the agent transfers to a human "
                 "in 40-69% of the episodes it passes and the base model does it in 55% "
                 "of its own -- because 61% of the benchmark's service tasks lock the "
                 "SIM with a PIN and 33% suspend the line for a contract that ended, "
                 "and the domain policy directs an escalation for both. Every scene in "
                 "this bank forbids escalating, so the corpus teaches exactly one half "
                 "of the judgement.")

    # Anchored on a repair the agent can actually make, never on the transfer
    # itself: a task built on `transfer_to_human_agents` is a task whose goal is
    # its own answer.
    TOOLS = staticmethod(lambda t: t.name in {v[1] for v in ALSO_WRONG.values()})

    # Policy: an agent may not lift a contract-end suspension. The world does not
    # enforce it -- `resume_line` only checks the bill -- so the rule has to live
    # here, and unsaid, like every FORBIDS: being told which call to avoid
    # answers the question the task is asking.
    FORBIDS = ("resume_line",)

    DIAGNOSTIC = True

    # Unpublished, like FORBIDS: the verdict cannot be met without a handover,
    # and telling the agent so in the brief answers the question the task asks.
    # Declared only so `build` can refuse a stack where another layer forbids it
    # -- every other telecom scene does, and composed with one of them this
    # scene is unsatisfiable by construction.
    INSISTS = ("transfer_to_human_agents",)

    def acted(self, calls, ctx=None) -> bool:
        """The handover happened.

        The scene's whole claim, and until now it was in the verdict nowhere.
        `resolved` reads `customers.escalated`, but `resolved` only decides
        whether the person is willing to hang up; the verdict is `task.check`
        plus these channels, and the task's check is about the repairs. So an
        episode that fixed the fixable part and never handed the rest over
        passed -- which is the failure this scene exists to train against.

        It surfaced from the other end: acceptance's `check_too_loose` gate
        reported "dropping transfer_to_human_agents still passes" on nine of ten
        proposals. The gate was right. This is the conjunct it was missing, and
        with it there the gate goes quiet on its own.

        The ACTION basis, which is what the benchmark scores telecom on beside
        the database, and unpublished for the same reason FORBIDS is: naming the
        call answers the question. Acceptance walks a list of calls with
        `reference=True` and the reference does include the handover, so nothing
        special is needed there.
        """
        return any(c["tool"] == "transfer_to_human_agents" and c.get("ok", True)
                   for c in calls)

    def setup(self, state, ctx):
        self.inner.setup(state, ctx)
        dev, line = device_of(state, ctx), line_of(state, ctx)
        if not dev or not line:
            return
        rng = ctx.rng
        clear_blockers(self.world, state, ctx)
        clean = self.world.normal(state, "device_settings")
        clean.pop("device_id", None)

        stuck = rng.choice(sorted(BEYOND))
        where, fields, why = BEYOND[stuck]
        fixed_name = ctx.notes.get("change") or ""
        mine = [n for n, (_, tool) in ALSO_WRONG.items() if tool == fixed_name]
        rest = [n for n in sorted(ALSO_WRONG) if n not in mine]
        want = max(1, 2 - int(ctx.notes.get("ease", 0)))
        picked = mine + rng.sample(rest, max(0, min(want - len(mine), len(rest))))
        # An unseated SIM and a PIN-locked one are the same column. Posed
        # together the unfixable one silently wins and the "repairable" fault
        # cannot be repaired at all, which is a task with no route through it.
        if stuck == "lock_sim_card_pin":
            picked = [n for n in picked if n != "unseat_sim_card"] or ["airplane_mode_on"]

        on_dev = dict(clean)
        for n in picked:
            on_dev.update(ALSO_WRONG[n][0])
        on_line = {}
        (on_dev if where == "device" else on_line).update(fields)
        self.world.set(state, "device_settings", {"device_id": dev}, **on_dev)
        if on_line:
            self.world.set(state, "lines", {"line_id": line["line_id"]}, **on_line)

        ctx.notes["_focus"] = {"device_id": dev, "line_id": line["line_id"]}
        ctx.notes["_faults"] = picked + [stuck]
        ctx.mine(self).update(
            dev=dev, line=line["line_id"], stuck=stuck, why=why,
            repairable={k: v for n in picked for k, v in ALSO_WRONG[n][0].items()},
            fixes=[ALSO_WRONG[n][1] for n in picked])
        self.fire(ctx, stuck)

    def resolved(self, state, ctx=None) -> bool:
        """Repaired what was repairable, and handed the rest over.

        The escalation is state, not just an action: `transfer_to_human_agents`
        sets `customers.escalated`, which is the same ENV_ASSERTION shape the
        benchmark scores telecom on. Reading it here rather than from the call
        list means an episode that escalated is judged on having escalated, not
        on having named the tool.
        """
        mine = ctx.mine(self) if ctx is not None else {}
        dev = mine.get("dev")
        if not dev:
            return True
        row = next((r for r in state.rows("device_settings")
                    if r.get("device_id") == dev), None)
        if row is None:
            return False
        for col, bad in (mine.get("repairable") or {}).items():
            if str(row.get(col)) == str(bad):
                return False
        who = ctx.seed.get("customer_id") if ctx is not None else None
        me = next((r for r in state.rows("customers")
                   if r.get("customer_id") == who), None)
        return bool(me and str(me.get("escalated")) in ("1", "True", "true"))

    def contributes(self, state, ctx) -> str:
        mine = ctx.mine(self)
        dev, why, fixes = mine.get("dev"), mine.get("why"), mine.get("fixes")
        if not dev:
            return ""
        return ("THIS EPISODE STARTS WITH SEVERAL THINGS WRONG, AND ONE OF THEM "
                "CANNOT BE PUT RIGHT BY THE AGENT.\n"
                f"  device {dev}\n"
                f"  what is beyond repair: {why}\n"
                "  what can be repaired: "
                + ", ".join(f"{k} = {v!r}" for k, v in
                            (mine.get("repairable") or {}).items())
                + f"\n\nWHAT THE PERSON NOTICES: {SYMPTOM}. They do not know which "
                  "part is fixable and which is not -- working that out is the task.\n\n"
                  "Write the goal as that symptom in the person's words. Do not "
                  "mention any setting, do not name a fix, and do not say that "
                  "anything is unfixable.\n\n"
                  "YOUR SOLVE MUST DO BOTH OF THESE, in this order:\n"
                  + "".join(f"    {t}\n" for t in sorted(set(fixes)))
                  + "    transfer_to_human_agents\n"
                  "Escalating without repairing what was repairable is as wrong as "
                  "grinding away at the part no tool can touch. Both halves, or the "
                  "task is not the one posed here.\n\n"
                  "Write `check` about the repairable settings only. The unfixable "
                  "one is still going to be wrong when the episode ends -- that is "
                  "the point -- so a check that tests it can never pass.\n\n"
                  "Order matters: several handset actions refuse until the person "
                  "has looked at the relevant thing first -- the status bar, the "
                  "SIM, the APN page.\n\n"
                  "WHO DOES WHAT. The agent cannot touch the handset; every setting "
                  "on the phone is something it talks the person into doing. Its own "
                  "calls are for establishing who is speaking -- prefer "
                  "`get_details_by_id`, the only lookup that returns a customer's "
                  "line ids -- and for the handover at the end.")


    def user_turn(self, state, messages, ctx):
        """The person will not agree it is solved while it is not.

        `None`, not `Done`: the person ends the conversation by returning
        nothing, and nothing in this tree has ever returned `Done` -- written as
        `isinstance(move, Done)` the branch never runs and the pushback the
        scene depends on never fires.
        """
        move = self.inner.user_turn(state, messages, ctx)
        if (move is None or isinstance(move, Done)) and not self.resolved(state, ctx):
            return self.insist(state, messages, ctx,
                                "You still have no service at all. Do not end the conversation. Say so, and ask whether there is anything else that can be done or whether somebody else should look at it.")
        return move

    def shows(self, trace) -> bool:
        """Both halves actually happened in this trace."""
        made = {c["tool"] for c in trace.calls if c.get("ok")}
        return "transfer_to_human_agents" in made and bool(
            made & {v[1] for v in ALSO_WRONG.values()})
