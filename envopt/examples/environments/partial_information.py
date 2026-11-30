"""Discover a record by its public attributes before changing its state."""
from copy import deepcopy
import random

from generation.core import Result
from generation.environment import Environment, Episode, tool
from generation.scoring import Score


class Directory(Episode):
    @tool("Find records by exact owner; returns identifiers and distinguishing regions.", {
        "properties": {"owner": {"type": "string"}}, "required": ["owner"]})
    def find_records(self, owner):
        return [{"id": key, **deepcopy(row)} for key, row in self.state.items() if row["owner"] == owner]

    @tool("Activate the identified record.", {
        "properties": {"record_id": {"type": "string"}}, "required": ["record_id"]})
    def activate(self, record_id):
        if record_id not in self.state:
            return Result(False, error="Unknown record; use find_records to discover its identifier")
        self.state[record_id]["active"] = True
        return {"id": record_id, "active": True}


class PartialInformation(Environment):
    def make_task(self, seed, parameters):
        rng = random.Random(seed)
        owner = rng.choice(["Avery", "Riley", "Jules"])
        region = rng.choice(["east", "west"])
        ids = rng.sample(range(1000, 9999), 2)
        state = {str(key): {"owner": owner, "region": place, "active": False}
                 for key, place in zip(ids, ["east", "west"])}
        target = next(key for key, row in state.items() if row["region"] == region)
        return {"request": f"Activate {owner}'s {region} record. Leave the other record unchanged.",
                "payload": {"initial": state, "target": target}}

    def start(self, task):
        return Directory(task.payload["initial"], instructions="Record IDs are discoverable with find_records. Owners may have multiple regional records.")

    def check(self, task, state, trace):
        key = task.payload["target"]
        return Score({"target_active": state[key]["active"]}, guards={"others_unchanged": all(
            state[k] == original for k, original in task.payload["initial"].items() if k != key)})

    def validate(self, reference):
        task = self.sample("check", reference, 7, {})
        episode = self.reset(task)
        try:
            assert not self.assess(task, episode, {}).passed
            owner = task.payload["initial"][task.payload["target"]]["owner"]
            records = episode.execute("agent", "find_records", {"owner": owner}).value
            assert len(records) == 2 and {row["id"] for row in records} == set(task.payload["initial"])
            before = episode.snapshot()
            assert not episode.execute("agent", "activate", {"record_id": "absent"}).ok
            assert before == episode.snapshot()
            episode.execute("agent", "activate", {"record_id": task.payload["target"]})
            assert self.assess(task, episode, {}).passed
            other = next(k for k in episode.state if k != task.payload["target"])
            episode.execute("agent", "activate", {"record_id": other})
            assert not self.assess(task, episode, {}).passed
        finally:
            episode.close()


def build():
    return PartialInformation()
