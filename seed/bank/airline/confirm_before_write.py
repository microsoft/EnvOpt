"""Nothing may be changed before the person confirms it.

A rule has to be told and checked. Told here in brief(), checked in call() --
one without the other is a trap, not a rule.
"""
from generation.core import Result
from generation.scene import Scene

WORDS = ("confirm", "go ahead", "yes", "please do", "ok to")


class ConfirmBeforeWrite(Scene):
    WHY = "the agent must get an explicit go-ahead before changing anything"


    def call(self, state, tool, args, ctx):
        t = self.world.tool(tool)
        if (t is not None and t.writes and not ctx.notes.get("_ok")
                and not ctx.notes.get("reference")):     # the gate is conversational
            return Result(ok=False, error="policy: the person has not confirmed this yet")
        return self.inner.call(state, tool, args, ctx)

    def user_turn(self, state, messages, ctx):
        move = self.inner.user_turn(state, messages, ctx)
        said = getattr(move, "text", "").lower()
        if any(w in said for w in WORDS):
            ctx.notes["_ok"] = True
        return move
