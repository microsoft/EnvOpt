"""The person never gives an identifier, only a description."""
import re

from generation.core import Say
from generation.scene import Scene

ID = re.compile(r"\b[A-Z]{0,3}[-_#]?\d{4,}\b|\b#\w{5,}\b|\b[a-z]+_[a-z]+_\d+\b")


class DescribesNotNames(Scene):
    WHY = "the id the write is made on came out of a lookup in this episode, not the person"
    GROUNDING = ("Retail and airline failures are not refusals -- the agent writes, and "
                 "writes the wrong record: of 30 retail DB failures, return_delivered_"
                 "order_items and exchange_delivered_order_items account for 8 each. "
                 "Something has to force the resolution from words to id to happen out "
                 "loud, where it can be supervised.")
    # Only where the change is made on an identified record: on a tool whose
    # arguments carry no id there is nothing to resolve.
    TOOLS = staticmethod(lambda t: any(k.endswith(("_id", "_ids"))
                                       for k in t.params.get("properties", {})))

    @classmethod
    def fits(cls, world) -> bool:
        """Taking the identifier away only makes sense where something can be
        found without one. Airline's two identifying calls both take an id --
        the benchmark hands its agent the user's id up front -- so there is no
        route from a description to a record, and the agent's only honest move
        is to reach for a human."""
        return any(not any(k.endswith(("_id", "_ids"))
                           for k in (world.tool(n).params.get("properties", {}) or {}))
                   for n in world.identifies if world.tool(n) is not None)


    # A rule, not a substitution. Rewriting the simulator's sentence to say
    # "the one I mentioned" wherever an identifier appeared left the person
    # referring back to something they had never said, which is not how anybody
    # talks; and it fired on any digit run, so an amount or a date became "the
    # one I mentioned" too. The regex stays below as the backstop, because the
    # rule is advice and the verdict is not.
    USER = """
YOU HAVE NO REFERENCE NUMBERS. You are not at your computer and you do not have
any order numbers, booking references, line numbers or account ids in front of
you. Describe the thing you mean -- when it was, what it was, what it cost, what
it is called -- and let the agent work out which record that is. If they ask you
for a reference number, tell them you do not have it to hand."""

    def user_turn(self, state, messages, ctx):
        move = self.inner.user_turn(state, messages, ctx)
        if isinstance(move, Say) and ID.search(move.text):
            self.fire(ctx)
            return Say(ID.sub("the one I mentioned", move.text))
        return move

    def shows(self, trace) -> bool:
        """The id a change was made on has to have come out of a lookup in this
        episode. Present in the person's opening line, it was never resolved."""
        seen = set()
        for c in trace.calls:
            for v in (c.get("args") or {}).values():
                if isinstance(v, str) and v in seen:
                    return True
            for v in str(c.get("error") or "").split():
                seen.add(v.strip(",.'\""))
            seen.add(str(c.get("args", "")))
        return bool((trace.fired or {}).get("describes_not_names"))
