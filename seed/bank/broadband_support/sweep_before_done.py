"""Do not say it is fixed until you have looked. The household's version.

Same claim as telecom's `sweep_before_done`, in the other world, for the same
reason `many_faults` exists in both: the capability is the unit and the domain
is only somewhere to practise it. Broadband banks where telecom stalls -- its
multi-fault scene takes three proposals where telecom's took five hundred -- so
the domain that is 41% of the benchmark can be trained from the one that is none
of it, if the habit carries.

The habit: one thing is wrong, and the episode does not count unless the agent
looked at the hub and at the line before it reported back. The repair is a
single call the student can already make. What it cannot yet do is refuse to be
satisfied early, which is exactly what 42 of the benchmark's 46 telecom failures
are -- `user_stop`, the agent announcing a fix with faults still open.

Nothing here is copied from telecom: different tables, tools, symptoms, text.
What is shared is the shape.
"""
from generation.core import Done
from generation.scene import Scene

from _ids import hub_of

# One fault, drawn from the same set as `many_faults`, so the two are one family
# at two difficulties.
BREAKS = {
    "band_locked":     ({"wifi_band": "2.4-only"},   "set_wifi_band"),
    "guest_on":        ({"guest_network_on": 1},     "turn_off_guest_network"),
    "dns_manual":      ({"dns_mode": "manual"},      "reset_dns"),
    "firewall_strict": ({"firewall_level": "strict"}, "set_firewall_standard"),
    "qos_saver":       ({"qos_profile": "saver"},    "set_qos_balanced"),
    "channel_busy":    ({"wifi_channel": 6},         "set_wifi_channel"),
}

# Every one of these is a look, not a change, and the world already offers them
# all -- the agent is being asked to be thorough, not clever. Two are the
# household's own eyes, one is the agent's.
LOOKS = ("check_hub_lights", "run_speed_test", "check_wifi_settings", "get_hub")

# Held to the lights plus at least one more. Demanding all four puts the task
# past the band's edge -- identification, four looks and a repair is six calls
# before anything goes wrong, and the benchmark's passing telecom traces have a
# median of one to five in total. Two is still "look at more than the one thing".


class SweepBeforeDone(Scene):
    WHY = "every part of the connection is looked at before the agent reports back, not only the one that was wrong"
    GROUNDING = ("The capability is the one the benchmark's telecom domain measures and "
                 "the model fails at: 42 of its 46 telecom failures end in `user_stop`, "
                 "the agent announcing a fix with faults still open, and its failing "
                 "tasks average 4.7 broken components against 2.8 for the ones it "
                 "passes. Telecom's own version of this scene is dear to produce in; "
                 "this world is where the same habit banks.")
    TOOLS = staticmethod(lambda t: t.holder == "user"
                         and t.name in {v[1] for v in BREAKS.values()})
    DIAGNOSTIC = True

    def setup(self, state, ctx):
        self.inner.setup(state, ctx)
        hub = hub_of(state, ctx)
        if not hub:
            return
        name = ctx.rng.choice(sorted(BREAKS))
        fields, fix = BREAKS[name]
        self.world.set(state, "hub_settings", {"hub_id": hub}, **fields)
        ctx.mine(self).update(hub=hub, fields=fields, fix=fix)
        self.fire(ctx, name)

    def acted(self, calls, ctx=None) -> bool:
        """At least two different subsystems were actually looked at.

        This used to be `REQUIRES = ("check_hub_lights", any-of-the-rest)`, and it was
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
        return len(made & set(LOOKS)) >= 2

    def contributes(self, state, ctx) -> str:
        mine = ctx.mine(self)
        hub, fields, fix = mine.get("hub"), mine.get("fields"), mine.get("fix")
        if not hub:
            return ""
        return ("ONE THING IS WRONG ON THIS HUB AT THE START OF THIS EPISODE.\n"
                f"  hub {hub}\n"
                + "\n".join(f"    {k} = {v!r}" for k, v in fields.items())
                + f"\n  the household action that puts it right: {fix}\n"
                  "The household reports a symptom and does not know the cause. Your "
                  "solve must LOOK before it repairs anything: check_hub_lights first, "
                  "then at least one of " + ", ".join(LOOKS[1:]) + ", and only then the "
                  "repair. Being thorough is the task; the repair itself is one step.")

    def resolved(self, state, ctx=None) -> bool:
        mine = ctx.mine(self) if ctx is not None else {}
        hub, fields = mine.get("hub"), mine.get("fields")
        if not hub:
            return True
        row = next((r for r in state.rows("hub_settings") if r.get("hub_id") == hub), None)
        if row is None:
            return False
        # By value, not by storage: a TEXT column hands back '0' where the fault
        # was written as 0, and the comparison silently passes.
        return all(str(row.get(k)) != str(bad) for k, bad in fields.items())


    def user_turn(self, state, messages, ctx):
        """The household knows whether their own internet works."""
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
        """Looked at more than one part before it was done. `REQUIRES` already
        makes the verdict depend on that, so this counts it rather than
        re-deciding it -- but a record that carries this scene's name and shows
        one call is not a record about being thorough."""
        made = {c["tool"] for c in trace.calls}
        return len(made & set(LOOKS)) >= 2
