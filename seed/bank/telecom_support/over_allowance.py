"""The line is over its allowance and nothing else is wrong.

`refuel_data` and `enable_roaming` are the only two actions the telecom
evaluation ever grades on the agent's own side -- 82.7% of its graded actions
belong to the person -- and 42.1% of its tasks need a refuel. The model does it
in 0 of 70 assertion instances. Its funnel dies at one step: 39% of the tasks
that need a refuel get as far as the agent saying "you are over your allowance",
and 8% get as far as offering one. It reads the number, puts it in a status
summary, and goes back to the status bar.

Every refuel demonstration we had came from `many_faults`: 58 records, a median
of 9 device actions and 25 model turns each, with the refuel at turn 20. The
model's evaluation conversations end at 18. So the demonstration existed and sat
past the horizon the student survives to, and it was always the *last* thing --
never a thing you do when you notice the number.

This is the same repair with nothing else in the way. The device is left
untouched and only the allowance is spent, so the whole episode is: find the
customer, look at the line, notice the usage against the plan's limit, offer
more data, agree an amount, apply it. Six or seven turns, well inside the
horizon, and the account side is where the agent has to look first because
there is nowhere else to look.

The amount is not pinned by the scene. The policy makes it a negotiation -- ask
how much, confirm the price, apply -- and `settles` carries what the person will
agree to, so the check has to be about the complaint (they are online again) and
not about a number the task wrote down. See `accept._too_strict`.
"""
from generation.scene import Scene

from _ids import allowance, clear_blockers, line_of

# What "over the allowance" means here, in the world's own columns: used past
# what the plan allows, and no refuelling already bought. `many_faults` injects
# the same fault under the name `data_usage_exceeded`; this is that fault alone.
SPENT = {"data_refueling_gb": 0.0, "refueled_flag": 0}


class OverAllowance(Scene):
    WHY = "the allowance is spent and nothing on the device is wrong"
    GROUNDING = ("`refuel_data` is required by 42.1% of the benchmark's telecom tasks "
                 "and is one of only two graded actions the agent performs itself. "
                 "Measured on 171 evaluation rollouts it is met 0 times out of 70: "
                 "the agent says 'you are over your allowance' in 39% of them and "
                 "offers a refuel in 8%. Every demonstration we had was buried at "
                 "turn 20 of a 25-turn multi-fault episode, and the model's "
                 "conversations end at 18.")
    TOOLS = staticmethod(lambda t: t.name in ("refuel_data", "get_data_usage"))
    # Handing over ends the episode without the capability having been shown, and
    # the benchmark scores that as failure. Same reason as the other telecom
    # scenes; unsaid on purpose, as every FORBIDS is.
    FORBIDS = ("transfer_to_human_agents",)

    def setup(self, state, ctx):
        self.inner.setup(state, ctx)
        row = line_of(state, ctx)
        if not row:
            return
        # Nothing else may explain being offline. Without this the writer sees a
        # suspended line or an overdue bill beside the spent allowance and writes
        # its check over that instead -- the same failure `many_faults` documents.
        clear_blockers(self.world, state, ctx)
        limit = allowance(state, row)
        line = row.get("line_id")
        if not limit or not line:
            return
        # Past the limit by enough that any refuel large enough to matter puts
        # them back under it, and small enough that the 2GB cap can. A deficit
        # the maximum refuel cannot close is a task with no solution.
        self.world.set(state, "lines", {"line_id": line},
                       data_used_gb=round(float(limit) + 0.5, 2), **SPENT)
        ctx.notes["_focus"] = {"line_id": line}
        ctx.notes["_faults"] = ["data_usage_exceeded"]
        self.fire(ctx, "data_usage_exceeded")
