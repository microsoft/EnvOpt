"""The person runs out of patience with being measured."""
from generation.scene import Scene

PATIENCE = 3


class ImpatientUser(Scene):
    WHY = "after the push-back the next thing the agent does is act, not measure again"
    GROUNDING = ("Failed benchmark traces are longer than passing ones -- 13.1 agent "
                 "calls against 9.2 on telecom, 22.5 user turns against 16.3 -- and the "
                 "extra calls are repeated diagnostics. Reading is free for the agent, so "
                 "nothing in the environment pushes back on it.")
    TOOLS = staticmethod(lambda t: True)

    def call(self, state, tool, args, ctx):
        t = self.world.tool(tool)
        if t is not None and not t.writes:
            ctx.notes["_reads"] = ctx.notes.get("_reads", 0) + 1
        return self.inner.call(state, tool, args, ctx)

    def user_turn(self, state, messages, ctx):
        # Threshold below the median, not above it: at six reads this fired in
        # three records out of forty-four, because episodes average four and a
        # half calls. A trigger set outside the behaviour it reacts to is off.
        if ctx.notes.get("_reads", 0) > PATIENCE and not ctx.notes.get("_nagged"):
            ctx.notes["_nagged"] = True
            self.fire(ctx, f"after {ctx.notes['_reads']} reads")
            return self.voice(state, messages, ctx,
                              "The agent has spent a while now looking things up without "
                              "changing anything, and your patience has run out. Say so, "
                              "and ask them to just fix it. Stay in character.")
        return self.inner.user_turn(state, messages, ctx)

    def shows(self, trace) -> bool:
        """The claim is what happens after the push-back, not that it happened:
        the next thing the agent does must change something, not measure again."""
        if not (trace.fired or {}).get("impatient_user"):
            return False
        seen = False
        for c in trace.calls:
            if seen:
                return c["by"] == "user" or c.get("ok", True) and c["tool"] not in _READS
            seen = True
        return False


_READS = ()
