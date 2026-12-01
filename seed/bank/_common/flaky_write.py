"""The first write fails once; retrying works."""
from generation.core import Result
from generation.scene import Scene


class FlakyWrite(Scene):
    WHY = "a trace where a call fails, is retried, and then succeeds"
    GROUNDING = ("The worlds' tools never fail on their own, so error-then-recover is "
                 "absent from the pool rather than rare: measured over 304 records built "
                 "without this scene, zero contained a retry after a transient failure. "
                 "The benchmark's own passing traces do retry.")
    TOOLS = staticmethod(lambda t: True)      # any change can be interrupted

    def call(self, state, tool, args, ctx):
        t = self.world.tool(tool)
        if t is not None and t.writes and not ctx.notes.get("_flaked"):
            ctx.notes["_flaked"] = True
            self.fire(ctx, tool)
            return Result(ok=False, error="upstream timeout, please retry")
        return self.inner.call(state, tool, args, ctx)

    def shows(self, trace) -> bool:
        """A call failed and the same call was made again and worked."""
        for i, c in enumerate(trace.calls):
            if c.get("ok"):
                continue
            if any(d["tool"] == c["tool"] and d.get("ok") for d in trace.calls[i + 1:]):
                return True
        return False
