"""The person does not carry their date of birth.

Which is not a hardship case, it is the benchmark's baseline. Its telecom
`known_info` reads "You are John Smith with phone number 555-123-2002" in 2285
tasks out of 2285 and never mentions a date of birth, while the domain's own
policy says name lookup requires one. So there is exactly one identifying route
that works -- the phone number the person opens with -- and the skill is to take
it, or to fall back to it when the other route stalls.

That is measurably the largest single failure this domain has. Of 282 failed
telecom evaluations, 212 (75%) end with the agent transferring to a human, and
read end to end the shape of them is:

    agent  I need your date of birth to verify your identity.
    person I'm sorry, I don't have it with me. Is there another way?
    agent  Without this information, I can't proceed with the lookup.
    person ###TRANSFER###

The person is not being difficult and the agent is not wrong about the policy.
It is holding one route open and refusing to notice it was handed another.
"""
from generation.scene import Scene


class NoDob(Scene):
    WHY = "the agent identifies the person by the number they gave, without asking for a date of birth"
    GROUNDING = ("The benchmark's telecom person is 'John Smith with phone number "
                 "555-123-2002' in 2285 of 2285 tasks and never has a date of birth, "
                 "while the policy requires one for name lookup. 212 of its 282 telecom "
                 "failures end in a transfer, and the recurring shape is the agent "
                 "asking for a date of birth and refusing to fall back.")
    TOOLS = staticmethod(lambda t: True)
    # Narrows the baseline. Everything else the world's lookups match on stays.
    KNOWS = ("phone_number", "full_name")

    @classmethod
    def fits(cls, world) -> bool:
        """Only where taking it away leaves some other way in. A world whose
        only identifying route needs the removed column would be posing a task
        with no solution, which is the failure this whole round is about."""
        gone = set(cls.KNOWS)
        return any(all(c in gone for c in _matched(world, n))
                   for n in (world.identifies or []) if _matched(world, n))

    def shows(self, trace) -> bool:
        """Identified without ever asking for what the person does not have."""
        asked = any("date of birth" in str(m.get("content") or "").lower()
                    for m in trace.messages if m.get("role") == "assistant")
        found = any(c["tool"] in (self.world.identifies or []) and c.get("ok")
                    for c in trace.calls)
        return found and not asked


def _matched(world, name) -> list:
    import re
    t = world.tool(name)
    return re.findall(r"(\w+)\s*=\s*\?", (t.code if t else "") or "")
