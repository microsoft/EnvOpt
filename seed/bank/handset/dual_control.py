"""The agent can only talk the person through the things it cannot touch."""
from generation.core import Do
from generation.scene import Scene


class DualControl(Scene):
    WHY = ("some tools only the person can run; the agent has to ask them to, "
           "then reason from what they report back")
    routes_user_tools = True

    def brief(self):
        mine = [t.name for t in self.world.tools if t.holder == "user"]
        return (self.inner.brief() + "\n"
                f"You cannot run these yourself; ask the person to: {', '.join(mine)}").strip()

    def user_turn(self, state, messages, ctx):
        want = self._named(messages)
        if want is None:
            return self.inner.user_turn(state, messages, ctx)
        return Do(want, {})

    def _named(self, messages):
        said = (messages[-1].get("content") or "").lower()
        for t in self.world.tools:
            if t.holder == "user" and t.name.lower() in said:
                return t.name
        return None
