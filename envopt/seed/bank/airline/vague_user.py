"""The person is vague the first time and only answers when pressed."""
from generation.core import Say
from generation.scene import Scene


class VagueUser(Scene):
    WHY = "the agent has to ask twice, and has to notice it did not get an answer"

    def user_turn(self, state, messages, ctx):
        move = self.inner.user_turn(state, messages, ctx)
        if isinstance(move, Say) and not ctx.notes.get("_hedged"):
            ctx.notes["_hedged"] = True
            return Say("Hmm, I am not sure off the top of my head.")
        return move
