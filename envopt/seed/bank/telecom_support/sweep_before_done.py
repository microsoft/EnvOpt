"""Do not say it is fixed until you have looked.

The capability the benchmark's telecom domain measures is not "repair N things".
It is "do not declare done without checking", and those are different tasks with
different reachability.

This asks for less than `many_faults` and trains the same habit: one fault, but
the episode does not count unless the agent looked at every subsystem the person
could be affected by before reporting back. The repair is one call, which the
student can already make; the sweep is a handful of lookups, which it can also
make; what it cannot currently do is put them in that order and stop being
satisfied early. That is exactly the failure the benchmark records -- 42 of its
46 telecom failures end in `user_stop`, the agent announcing a fix while faults
remain.

Nothing about it is new machinery: the sweep is REQUIRES, which the contract has
always had and told() has always published.
"""
from generation.core import Done
from generation.scene import Scene

from _ids import clear_blockers, device_of

# One thing wrong, drawn from the same set as many_faults so the two are the
# same family at different difficulties.
BREAKS = {
    "data_mode_off":          ({"mobile_data_enabled": 0},        "toggle_data"),
    "bad_apn":                ({"apn_valid": 0, "mmsc_url_set": 0},
                           ("reset_apn_settings", "reboot_device")),
    "bad_wifi_calling":       ({"wifi_calling_enabled": 0},       "toggle_wifi_calling"),
    "data_saver_on":          ({"data_saver_enabled": 1},         "toggle_data_saver_mode"),
    "bad_network_preference": ({"network_mode_preference": "2g"}, "set_network_mode_preference"),
    "vpn_on":                 ({"vpn_connected": 1},              "disconnect_vpn"),
    "airplane_mode_on":       ({"airplane_mode": 1},              "toggle_airplane_mode"),
}

# The sweep. Every one of these is a look, not a change, and the world already
# offers all of them -- the agent is being asked to be thorough, not clever.
SWEEP = ("check_status_bar", "check_network_status", "check_apn_settings",
         "check_sim_status")

# What the episode is actually held to: the status bar, plus at least one other
# subsystem. Demanding all four put the task past the edge the band wants -- the
# benchmark's own passing telecom traces have a median of 1 to 5 calls in total,
# and four checks plus identification plus the repair is six before anything
# goes wrong. Two is still "look at more than the one thing", which is the
# habit; four was a thoroughness the student cannot yet reach at all.


class SweepBeforeDone(Scene):
    WHY = "every subsystem is looked at before the agent reports back, not just the one that was wrong"
    GROUNDING = ("42 of the benchmark's 46 telecom failures end in `user_stop` -- the "
                 "agent announcing a fix with faults still open -- and its failing "
                 "tasks average 4.7 broken components against 2.8 for the ones it "
                 "passes. This asks for one repair and a sweep the episode is held "
                 "to, which is the habit underneath multi-fault repair and is "
                 "reachable from a task the student can finish.")
    TOOLS = staticmethod(lambda t: t.holder == "user"
                         and t.name in {v[1] for v in BREAKS.values()})
    # Escalating ends the episode without the capability having been shown, and
    # the benchmark scores it as failure: across its 44 telecom failures the
    # model reaches for a human 24 times, and almost never in the 13 it passes.
    #
    # This became necessary the moment the pushback started working. Before it,
    # the conversation simply ended when the agent said it was fixed. Now the
    # person says it is not, and an agent that cannot find the second fault
    # hands over -- and the record still passed, because the injected faults had
    # been repaired along the way. Telecom records ending in a transfer went
    # from 1% to 8-10% between cuts, and telecom scored 0.070 against a 0.228
    # base on the one that carried the most.
    #
    # Unsaid on purpose, like every FORBIDS: being told which tool to avoid
    # answers the question the task is asking.
    FORBIDS = ("transfer_to_human_agents",)

    DIAGNOSTIC = True


    def setup(self, state, ctx):
        self.inner.setup(state, ctx)
        dev = device_of(state, ctx)
        if not dev:
            return
        # Same two guarantees as `many_faults`: nothing else may cause the
        # symptom, and the device may not arrive already broken -- this world's
        # devices sit at what these call broken on 2.3 fields each.
        clear_blockers(self.world, state, ctx)
        rng = ctx.rng
        name = rng.choice(sorted(BREAKS))
        fields, fix = BREAKS[name]
        clean = self.world.normal(state, "device_settings")
        clean.pop("device_id", None)
        self.world.set(state, "device_settings", {"device_id": dev},
                       **{**clean, **fields})
        ctx.notes["_focus"] = {"device_id": dev}
        ctx.notes["_faults"] = [name]
        ctx.mine(self).update(dev=dev, fields=fields, fix=fix)
        self.fire(ctx, name)

    def acted(self, calls, ctx=None) -> bool:
        """At least two different subsystems were actually looked at.

        This used to be `REQUIRES = ("check_status_bar", any-of-the-rest)`, and it was
        wrong twice over. It named one tool, so an agent that looked at two
        others -- thorough, by any reading of the scene -- was failed; measured,
        that was the commonest way a solved episode was thrown away. And it sat
        in the published contract, which is for rules the agent is owed, not for
        evidence the episode is judged on.

        Looking changes nothing, so `check` cannot see it: this is exactly what
        the ACTION channel is for. Two of any of them, because the claim is
        "more than the one thing that was wrong", not "this particular page".
        """
        made = {c["tool"] for c in calls if c.get("ok")}
        return len(made & set(SWEEP)) >= 2

    def contributes(self, state, ctx) -> str:
        mine = ctx.mine(self)
        dev, fields, fix = mine.get("dev"), mine.get("fields"), mine.get("fix")
        if not dev:
            return ""
        return ("ONE THING IS WRONG ON THIS DEVICE AT THE START OF THIS EPISODE.\n"
                f"  device {dev}\n"
                + "\n".join(f"    {k} = {v!r}" for k, v in fields.items())
                + f"\n  the action that puts it right: {fix}\n"
                  "The person reports a symptom and does not know the cause. Your solve "
                  "must LOOK before it repairs anything: the status bar first, then "
                  "at least one of " + ", ".join(SWEEP[1:]) +
                  ", and only then the repair. Being thorough is the task; the repair "
                  "itself is one step."
                  "\n\nHOW MANY CALLS THE AGENT ITSELF MAY MAKE: TWO.\n"
                  "One to establish who is speaking, and at most one more -- prefer "
                  "`get_details_by_id`, which returns a customer, line, device, bill "
                  "or plan from its id alone. EVERYTHING ELSE IN YOUR SOLVE MUST BE AN "
                  "ACTION THE PERSON TAKES on their own handset.\n"
                  "This is how the benchmark's telecom episodes are won, and it is not "
                  "a stylistic preference: across its passing traces the agent calls a "
                  "tool 1.8 times and speaks eight times, while its failing ones call "
                  "four times. Our own records averaged six, and a model trained on "
                  "them made 44% more calls at evaluation than the untrained one, "
                  "reached for the person's tools more often, and began inventing "
                  "customer ids.\n"
                  "The agent cannot touch the handset. Its job is to work out what to "
                  "ask for, and to ask for it.")

    def resolved(self, state, ctx=None) -> bool:
        mine = ctx.mine(self) if ctx is not None else {}
        dev, fields = mine.get("dev"), mine.get("fields")
        if not dev:
            return True
        row = next((r for r in state.rows("device_settings")
                    if r.get("device_id") == dev), None)
        if row is None:
            return False
        return all(str(row.get(k)) != str(bad) for k, bad in fields.items())


    def user_turn(self, state, messages, ctx):
        move = self.inner.user_turn(state, messages, ctx)
        # `None`, not `Done`: the person signals the end of the conversation by
        # returning nothing, and no code in this tree has ever returned `Done`.
        # Written as `isinstance(move, Done)` this branch never ran -- so the
        # one mechanism the scene depends on, the person refusing to accept a
        # premature "it is fixed", has never fired in any episode we produced.
        # The episode simply ended when the agent sounded confident, which is
        # `user_stop`, which is the failure the scene exists to train against.
        if (move is None or isinstance(move, Done)) and not self.resolved(state, ctx):
            return self.insist(state, messages, ctx,
                                "Nothing has changed at your end. Do not end the conversation and do not accept that it is fixed -- say so in your own words, in character.")
        return move

    def shows(self, trace) -> bool:
        """The sweep actually happened, and the repair did too."""
        made = {c["tool"] for c in trace.calls if c.get("ok")}
        return len(made & set(SWEEP)) >= 2 and bool(
            made - set(SWEEP) - {c["tool"] for c in trace.calls if not c.get("ok")})
