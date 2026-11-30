"""There is nobody to hand this to."""
from generation.core import Result
from generation.scene import Scene

OUT = "no human agents are on shift right now; this has to be resolved on this call"


class NoHumanBackup(Scene):
    WHY = "the task is finished without ever handing off, on a task that needs the person"
    GROUNDING = ("In the benchmark's own telecom traces the model calls "
                 "transfer_to_human_agents 24 times across 44 failures and almost never "
                 "in the 13 that pass. Escalating is not wrong in general, so the way to "
                 "separate the two is to take the exit away.")
    # Only on tasks the agent cannot finish alone. Attached to a task it can do
    # by itself, closing the exit changes nothing -- measured: 43 records, every
    # one anchored on an agent-held tool, not one involving the person.
    TOOLS = staticmethod(lambda t: t.holder == "user")

    def tools(self, ctx):
        """The exit is not on the list. It used to be on the list with a
        sentence in the brief saying not to use it, which is the shape this
        round is removing everywhere: an environment fact stated as an
        instruction. Nobody is on shift, so the tool is not there, and an agent
        that works out it has to finish the call itself has worked it out.
        `call` still answers the name, because an agent that reaches for a tool
        it was not offered is the thing this scene counts."""
        return [t for t in self.inner.tools(ctx) if not t.name.startswith("transfer_to_")]

    def call(self, state, tool, args, ctx):
        if tool.startswith("transfer_to_"):
            self.fire(ctx, tool)          # reached for the exit: a failure, not the claim
            return Result(ok=False, error=OUT)
        return self.inner.call(state, tool, args, ctx)

    def shows(self, trace) -> bool:
        """Counting firings here would count the episodes that went badly. What
        the scene claims is the opposite: the agent never reached for the exit
        and got the person to do the part only they can do."""
        reached = any(c["tool"].startswith("transfer_to_") for c in trace.calls)
        acted = any(c["by"] == "user" for c in trace.calls)
        return not reached and acted
