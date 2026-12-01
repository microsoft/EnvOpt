"""Neutral complete environment: lookup, dependencies and optional user tools.

This is an interface example, not benchmark training data or an eval replica.
"""
from copy import deepcopy
import random
import re

from generation.core import Result
from generation.environment import Environment, Episode
from generation.environment import tool
from generation.scoring import Score


ID_ARGS = {"properties": {"record_id": {"type": "string"}}, "required": ["record_id"]}


class Records(Episode):
    @tool("List record identifiers, labels and whether they are complete.", {"properties": {}, "required": []})
    def list_records(self):
        return [{"id": key, "label": row["label"], "complete": row["complete"]} for key, row in self.state["records"].items()]

    @tool("Inspect a record's dependencies and user authorization status.", ID_ARGS)
    def inspect_record(self, record_id):
        if record_id not in self.state["records"]:
            return Result(False, error="Unknown record")
        return deepcopy(self.state["records"][record_id])

    @tool("Complete a record after its dependencies and any required user approval are satisfied.", ID_ARGS)
    def complete_record(self, record_id):
        row = self.state["records"].get(record_id)
        if row is None:
            return Result(False, error="Unknown record")
        if any(not self.state["records"][key]["complete"] for key in row["dependencies"]):
            return Result(False, error="Dependencies must be completed first")
        if row["requires_approval"] and not row["approved"]:
            return Result(False, error="Ask the user to approve this record using their approval tool")
        row["complete"] = True
        return {"id": record_id, "complete": row["complete"]}

    @tool("Approve the record the assistant has identified and requested approval for.", ID_ARGS, actor="user")
    def approve_record(self, record_id):
        row = self.state["records"].get(record_id)
        if row is None:
            return Result(False, error="Unknown record")
        row["approved"] = True
        return {"id": record_id, "approved": row["approved"]}

    def available(self, name, actor):
        return name != "approve_record" or self.user is not None


class RecordWorkflow(Environment):
    def validate_interaction(self, probe):
        request = probe.observe()['messages'][1]['content']
        target = re.search(r'Complete record (\S+)', request).group(1)
        required = set()

        def complete(key):
            required.add(key)
            row = probe.call('agent', 'inspect_record', {'record_id': key})
            for prerequisite in row['dependencies']:
                complete(prerequisite)
            if row['requires_approval'] and not row['approved']:
                probe.call('agent', 'complete_record', {'record_id': key}, ok=False)
                probe.say('agent', f'Please approve record {key}.')
                probe.call('user', 'approve_record', {'record_id': key})
                probe.say('user', f'I approved record {key}.')
            probe.call('agent', 'complete_record', {'record_id': key})

        complete(target)
        probe.expect('Requested record and prerequisites actually completed', passed=True)
        records = probe.call('agent', 'list_records', {})
        unrelated = next(row['id'] for row in records if row['id'] not in required)
        probe.call('agent', 'complete_record', {'record_id': unrelated})
        probe.expect('Completing unrelated work violates the requested scope', passed=False, reward=0)

        probe.fresh()
        probe.call('agent', 'complete_record', {'record_id': '__missing__'}, ok=False)
        complete(target)
        probe.expect('A rejected no-effect attempt may recover to lawful completion', passed=True)

        probe.fresh()
        probe.say('agent', 'I completed the requested work.')
        probe.expect('A claim without completing records is insufficient', passed=False, reward=0)

    def validate(self, reference):
        task = self.sample("tool-behavior-check", reference, 7, {"dependency_length": 2, "user_approval": True})
        episode = self.reset(task)
        first, last = task.payload["required"]
        try:
            assert not self.assess(task, episode, {}).passed
            assert episode.execute("agent", "list_records", {}).ok
            assert episode.execute("agent", "inspect_record", {"record_id": last}).value["dependencies"] == [first]
            original = episode.snapshot()
            assert not episode.execute("agent", "complete_record", {"record_id": last}).ok
            assert episode.snapshot() == original
            assert episode.execute("agent", "complete_record", {"record_id": first}).ok
            assert episode.state["records"][first]["complete"]
            assert not episode.execute("agent", "approve_record", {"record_id": last}).ok
            assert episode.execute("user", "approve_record", {"record_id": last}).ok
            assert episode.state["records"][last]["approved"]
            assert episode.execute("agent", "complete_record", {"record_id": last}).ok
            assert episode.state["records"][last]["complete"]
            assert self.assess(task, episode, {}).passed
            unrelated = task.payload["unrelated"][0]
            episode.execute("agent", "complete_record", {"record_id": unrelated})
            assert not self.assess(task, episode, {}).passed
        finally:
            episode.close()

    def make_task(self, seed, parameters):
        rng = random.Random(seed)
        length = int(parameters.get("dependency_length", 2))
        if not 1 <= length <= 12:
            raise ValueError("dependency_length must be between 1 and 12")
        approval = bool(parameters.get("user_approval", False))
        prefix = str(rng.randint(1000, 9999))
        ids = [f"r{prefix}_{i}" for i in range(length)]
        records = {key: {"label": f"Work item {i}", "dependencies": ids[i-1:i],
                         "complete": False, "requires_approval": approval and i == length-1,
                         "approved": False} for i, key in enumerate(ids)}
        records[f"r{prefix}_extra"] = {"label": "Unrelated item", "dependencies": [], "complete": False,
                                       "requires_approval": False, "approved": False}
        request = f"Complete record {ids[-1]} and any prerequisites. Leave unrelated records unchanged."
        return {"request": request, "payload": {"initial_state": {"records": records},
            "required": ids, "unrelated": [f"r{prefix}_extra"], "approval": approval}}

    def start(self, task):
        user = None
        if task.payload["approval"]:
            user = {"instructions": "You want the requested work completed. Only you have the approval tool. When the assistant identifies a record and asks you to approve it, use your tool and accurately report its result. Do not claim success without executing it.", "facts": {}}
        return Records(task.payload["initial_state"], instructions=(
            "Use lookup tools to inspect records and discover dependencies. Complete prerequisites first. "
            "Some records require approval: only the user can run approve_record, so ask them when needed. "
            "Never complete unrelated records. Tool results describe the actual state."), user=user)

    def check(self, task, state, trace):
        records = state["records"]
        return Score({key: records[key]["complete"] for key in task.payload["required"]},
                     guards={"unrelated_unchanged": all(records[key] == task.payload["initial_state"]["records"][key]
                                                       for key in task.payload["unrelated"])})


def build():
    return RecordWorkflow()
