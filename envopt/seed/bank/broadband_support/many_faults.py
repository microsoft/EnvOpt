"""Several things wrong at once, in a house instead of a handset.

The same claim as telecom's `many_faults`, and deliberately so. If a capability
is the unit worth training and a domain is only somewhere to practise it, then
this scene and that one are the same scene, and data from here should move the
benchmark's telecom score. That is the experiment. If it does not, then a
capability is not portable and the ceiling on how much data exists really is
the size of the benchmark's own database.

Nothing here is copied from telecom -- different tables, different tools,
different policy, different failure text. What is shared is the shape: the
fixes belong to the person, the symptom persists until every one of them is
made, and the household will not agree it is fixed while it is not.
"""
from generation.core import Done
from generation.scene import Scene

from _ids import hub_of

# What can be wrong, and which of the household's own actions puts it right.
# Weighted toward the settings that gate other settings, so an episode has an
# order to find rather than a list to run.
BREAKS = {
    "band_locked":       ({"wifi_band": "2.4-only"},        "set_wifi_band"),
    "guest_on":          ({"guest_network_on": 1},          "turn_off_guest_network"),
    "dns_manual":        ({"dns_mode": "manual"},           "reset_dns"),
    "firewall_strict":   ({"firewall_level": "strict"},     "set_firewall_standard"),
    "qos_saver":         ({"qos_profile": "saver"},         "set_qos_balanced"),
    "pairing_shut":      ({"pairing_open": 0},              "open_pairing"),
    "channel_busy":      ({"wifi_channel": 6},              "set_wifi_channel"),
    "firmware_stale":    ({"firmware_current": 0},
                      ("update_firmware", "restart_hub")),
}
HOW_MANY = (2, 2)

class ManyFaults(Scene):
    WHY = "more than one hub setting is put right in one episode"
    GROUNDING = ("The capability this trains is the one the benchmark's telecom "
                 "domain measures and the model fails at: its episodes end in "
                 "`user_stop` 42 times out of 46, the agent announcing a fix with "
                 "faults still open, and its failing tasks average 4.7 broken "
                 "components against 2.8 for the ones it passes. This world is a "
                 "second place to practise that, and whether practice here carries "
                 "over is the thing being tested.")
    # Anchored on a repair the household performs, never on a check and never on
    # anything the agent can do alone -- the asymmetry is the point.
    TOOLS = staticmethod(lambda t: t.holder == "user"
                         and t.name in {v[1] for v in BREAKS.values()})

    # The person reports a symptom and does not know the cause; the change is
    # not recoverable from the request, and should not be.
    DIAGNOSTIC = True


    def setup(self, state, ctx):
        self.inner.setup(state, ctx)
        hub = hub_of(state, ctx)
        if not hub:
            return
        rng = ctx.rng
        picked = rng.sample(sorted(BREAKS), rng.randint(*HOW_MANY))
        fields = {k: v for n in picked for k, v in BREAKS[n][0].items()}
        self.world.set(state, "hub_settings", {"hub_id": hub}, **fields)
        ctx.notes["_faults"] = picked
        ctx.mine(self).update(hub=hub, fields=fields,
                              fixes=[BREAKS[n][1] for n in picked])
        self.fire(ctx, ",".join(picked))

    def contributes(self, state, ctx) -> str:
        mine = ctx.mine(self)
        hub, fields, fixes = mine.get("hub"), mine.get("fields"), mine.get("fixes")
        if not hub:
            return ""
        return ("THIS EPISODE STARTS WITH SEVERAL THINGS WRONG ON THIS HUB.\n"
                f"  hub {hub}\n"
                + "\n".join(f"    {k} = {v!r}" for k, v in fields.items())
                + "\n  the household actions that put these right: "
                + ", ".join(sorted(set(fixes)))
                + "\nThe household notices one symptom and does not know the cause, so "
                  "the goal is the symptom and the solve is the repair.\n"
                  "Write `check` about the SYMPTOM ONLY -- the settings listed above "
                  "and nothing else. Whether every one of them was put right is "
                  "already tested elsewhere and does not belong in your check; a check "
                  "that also sweeps the rest of the row makes the task something other "
                  "than the one posed here.\n"
                  "Order matters in the solve: several of these actions refuse "
                  "until the household has looked at the relevant page or run a "
                  "speed test, and a firmware update only lands after a restart. "
                  "Put the checking first and anything that confirms the result "
                  "last -- the solve has to run.")

    def resolved(self, state, ctx=None) -> bool:
        mine = ctx.mine(self) if ctx is not None else {}
        hub, fields = mine.get("hub"), mine.get("fields")
        if not hub:
            return True
        row = next((r for r in state.rows("hub_settings") if r.get("hub_id") == hub), None)
        if row is None:
            return False
        # By value, not by storage: a column declared TEXT hands back '0' where
        # the fault was written as 0, and the comparison silently passes.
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
                                "Your internet is still doing the same thing. Do not end the conversation and do not accept that it is fixed -- say so in your own words, in character.")
        return move

    def shows(self, trace) -> bool:
        """Two or more separate things the household did actually worked."""
        return sum(1 for c in trace.calls if c["by"] == "user" and c.get("ok")) >= 2
