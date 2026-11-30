"""The line starts already broken, so there is something to diagnose."""
from generation.scene import Scene


class SimFault(Scene):
    WHY = "start from a fault the person noticed but cannot name, so the agent has to look"

    def setup(self, state, ctx):
        self.inner.setup(state, ctx)
        line = ctx.seed.get("line_id")
        if line:
            self.world.set(state, "lines", {"line_id": line}, data_enabled=0)
