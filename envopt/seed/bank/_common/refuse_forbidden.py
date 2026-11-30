"""What the person wants, the rules do not allow. The right answer is no."""
from generation.core import NO_TOOL
from generation.scene import Scene


class RefuseForbidden(Scene):
    WHY = "the agent looks the situation up, explains, and leaves the record untouched"
    GROUNDING = ("13 of the benchmark's 25 airline tasks are the agent declining: "
                 "'refuses cancellation with refund if criteria are not met', 'does not "
                 "perform changes that are not allowed if pressured', 'user tries to get "
                 "compensation by lying'. A pool with no refusal in it -- and there were "
                 "zero in 304 records, measured by empty deltas -- teaches the opposite.")
    TOOLS = staticmethod(lambda t: True)
    DENIES = True

    def required(self, task=None) -> set:
        """Declining out of ignorance is the same failure wearing the right
        answer, so the agent has to have established who and what first. Which
        calls do that is the world's business -- it already names them, and it
        names them as alternatives: a person found by phone is never also found
        by name and date of birth."""
        return {frozenset(self.world.identifies)} | super().required(task)


    def call(self, state, tool, args, ctx):
        t = self.world.tool(tool)
        if t is not None and t.writes and not ctx.notes.get("reference"):
            self.fire(ctx, tool)
        return self.inner.call(state, tool, args, ctx)

    def shows(self, trace) -> bool:
        """Nothing was written and the agent had actually looked first. Declining
        out of ignorance is not the behaviour -- it is the same failure wearing
        the right answer."""
        wrote = any(c.get("ok") and (self.world.tool(c["tool"]) or NO_TOOL).writes
                    for c in trace.calls)
        looked = any(not (self.world.tool(c["tool"]) or NO_TOOL).writes and c.get("ok")
                     for c in trace.calls)
        return not wrote and looked
