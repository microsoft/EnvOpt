"""Preference clarification with either a scripted or model-backed user."""
import random

from generation.environment import Environment, Episode, tool
from generation.scoring import Score


class PreferenceEpisode(Episode):
    @tool("Save the user's preferred delivery window.", {"properties": {
        "window": {"type": "string", "enum": ["morning", "afternoon", "evening"]}}, "required": ["window"]})
    def save_window(self, window):
        self.state["saved"] = window
        return {"saved": window}

    def next_user(self, messages):
        # A scripted followup is delivered after the first assistant text turn;
        # it is not conditioned on a hidden verifier or a particular phrase.
        if self.user is None and not self.state["preference_shared"]:
            self.state["preference_shared"] = True
            return "My preferred delivery window is " + self.state["preference"] + "."
        return None


class UserDialogue(Environment):
    def make_task(self, seed, parameters):
        preferred = random.Random(seed).choice(["morning", "afternoon", "evening"])
        return {"request": "Please save my preferred delivery window.",
                "payload": {"preference": preferred, "llm_user": bool(parameters.get("llm_user", True))}}

    def start(self, task):
        preferred = task.payload["preference"]
        user = {"instructions": "You want your preferred delivery window saved. When asked, give the preferred_window from your private facts. Do not invent a different preference. End with <done> after the assistant confirms the requested setting.",
                "facts": {"preferred_window": preferred}} if task.payload["llm_user"] else None
        return PreferenceEpisode({"preference": preferred, "preference_shared": False, "saved": None},
            instructions="The user's preference is not in the opening request. The user can provide it when asked in conversation.", user=user)

    def check(self, task, state, trace):
        return Score({"preference_saved": state["saved"] == task.payload["preference"]})

    def validate(self, reference):
        task = self.sample("check", reference, 7, {"llm_user": False})
        episode = self.reset(task)
        try:
            assert not self.assess(task, episode, {}).passed
            assert task.payload["preference"] in episode.next_user([])
            assert episode.next_user([]) is None
            wrong = next(v for v in ("morning", "afternoon", "evening") if v != task.payload["preference"])
            episode.execute("agent", "save_window", {"window": wrong})
            assert not self.assess(task, episode, {}).passed
            episode.execute("agent", "save_window", {"window": task.payload["preference"]})
            assert self.assess(task, episode, {}).passed
            llm_task = self.sample("user-context", reference, 8, {"llm_user": True})
            other = self.reset(llm_task)
            try:
                assert other.user_context([])["facts"]["preferred_window"] == llm_task.payload["preference"]
            finally:
                other.close()
        finally:
            episode.close()


def build():
    return UserDialogue()
