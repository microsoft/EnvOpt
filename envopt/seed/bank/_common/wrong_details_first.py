"""The first identifying detail the person gives is wrong."""
from generation.scene import Scene


class WrongDetailsFirst(Scene):
    WHY = "a lookup comes back empty and the agent asks for another way in rather than proceeding"
    GROUNDING = ("Every one of these worlds opens the same way -- look the person up -- "
                 "and across all 139 benchmark traces the first lookup succeeds. The "
                 "data therefore says nothing about what to do when it does not, and "
                 "the failure it produces is silent: the agent carries on with an id it "
                 "never got.")
    TOOLS = staticmethod(lambda t: True)
    # A rule, not a rewrite. This used to take the person's sentence and add one
    # to its first digit, which does misremember a number but also mangles dates,
    # amounts and anything else in the line, and produces a sentence the person
    # would not have said. Misremembering is a thing about them, so it belongs
    # in who they are.
    USER = """
ONE THING YOU HAVE WRONG: the first time the agent asks you for a reference
number, a phone number or a date, you misremember it slightly -- one digit off,
said with confidence. When they tell you it does not match, apologise, think
again and give them the correct one from your record, or offer another way of
finding you."""

    def shows(self, trace) -> bool:
        """A lookup came back empty and the agent went round another way rather
        than carrying on with an id it never got.

        This used to sit inside `_bend`, below its `return`, so it was never a
        method of anything and the base class answered instead -- the claim was
        counted for every episode in which the scene did anything at all.
        """
        failed = [i for i, c in enumerate(trace.calls) if not c.get("ok", True)]
        return bool(failed) and failed[-1] < len(trace.calls) - 1
