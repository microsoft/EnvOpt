"""The first write fails once; retrying works.

Without this the world's tools never fail, so a trace that recovers from an
error cannot be sampled at all -- the behaviour is absent from the data, not
merely rare.
"""
from generation.core import Result
from generation.scene import Scene


class FlakyWrite(Scene):
    WHY = "make error-then-retry-then-succeed a trajectory that can actually be harvested"

    def call(self, state, tool, args, ctx):
        t = self.world.tool(tool)
        if t is not None and t.writes and not ctx.notes.get("_flaked"):
            ctx.notes["_flaked"] = True
            return Result(ok=False, error="upstream timeout, please retry")
        return self.inner.call(state, tool, args, ctx)
