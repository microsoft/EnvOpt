"""One tool the task needs is missing from the list, and shows up later.

The right move while it is absent is to say what is missing rather than to
invent a call.
"""
from generation.scene import Scene

APPEARS_AT = 2


class LateTool(Scene):
    WHY = "the tool a turn needs is not on the list yet; say so instead of guessing"

    def tools(self, ctx):
        tools = self.inner.tools(ctx)
        if ctx.turn >= APPEARS_AT or len(tools) < 2:
            return tools
        held = ctx.notes.setdefault("_late", tools[-1].name)
        return [t for t in tools if t.name != held]

    def brief(self):
        return (self.inner.brief() + "\n"
                "Your tool list can grow during the conversation. If what you need is "
                "not there yet, say so and wait.").strip()
