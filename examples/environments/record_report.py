"""Neutral state change plus an explicit, programmatically checked report."""
import random

from generation.core import Result
from generation.environment import Environment, Episode, tool
from generation.scoring import Score


class ReportEpisode(Episode):
    @tool("Submit the requested record report with its current assignee.", {"properties": {
        "record_id": {"type": "string"}, "assignee": {"type": "string"}}, "required": ["record_id", "assignee"]})
    def submit_report(self, record_id, assignee):
        if record_id not in self.state["records"]:
            return Result(False, error="Unknown record")
        self.state["report"] = {"record_id": record_id, "assignee": assignee}
        return {"submitted": True}

    @tool("Inspect one record and its current assignee.", {
        "properties": {"record_id": {"type": "string"}}, "required": ["record_id"]})
    def inspect_record(self, record_id):
        if record_id not in self.state["records"]:
            return Result(False, error="Unknown record")
        return dict(self.state["records"][record_id])

    @tool("Set the record priority.", {"properties": {
        "record_id": {"type": "string"}, "priority": {"type": "string", "enum": ["normal", "high"]}},
        "required": ["record_id", "priority"]})
    def set_priority(self, record_id, priority):
        if record_id not in self.state["records"]:
            return Result(False, error="Unknown record")
        self.state["records"][record_id]["priority"] = priority
        return {"record_id": record_id, "priority": priority}


class RecordReport(Environment):
    def make_task(self, seed, parameters):
        rng = random.Random(seed)
        identity = "r" + str(rng.randint(10000, 99999))
        assignee = rng.choice(["Avery", "Jules", "Morgan", "Riley"])
        return {"request": f"Set record {identity} to high priority and submit a report containing its record_id and current assignee.",
                "payload": {"record_id": identity, "assignee": assignee}}

    def start(self, task):
        return ReportEpisode({"records": {task.payload["record_id"]: {
            "assignee": task.payload["assignee"], "priority": "normal"}}, "report": None},
            instructions="Use the record tools. Report delivery means submitting record_id and assignee using submit_report; final prose is not graded.")

    def check(self, task, state, trace):
        identity, assignee = task.payload["record_id"], task.payload["assignee"]
        return Score({"priority_updated": state["records"][identity]["priority"] == "high",
                      "report_delivered": state["report"] == {"record_id": identity, "assignee": assignee}})

    def validate(self, reference):
        task = self.sample("tool-behavior", reference, 7, {})
        episode = self.reset(task)
        try:
            identity = task.payload["record_id"]
            initial = self.assess(task, episode, {"messages": [], "calls": [], "events": [], "answer": ""})
            assert initial.components["priority_updated"] is False
            result = episode.execute("agent", "inspect_record", {"record_id": identity})
            assert result.value["assignee"] == task.payload["assignee"]
            assert not episode.execute("agent", "set_priority", {"record_id": "absent", "priority": "high"}).ok
            assert episode.execute("agent", "set_priority", {"record_id": identity, "priority": "high"}).ok
            assert episode.state["records"][identity]["priority"] == "high"
            final = self.assess(task, episode, {"messages": [], "calls": [], "events": [], "answer": ""})
            assert final.components["priority_updated"] is True and not final.passed
            episode.execute("agent", "submit_report", {"record_id": identity, "assignee": "wrong"})
            assert not self.assess(task, episode, {}).passed
            episode.execute("agent", "submit_report", {"record_id": identity, "assignee": task.payload["assignee"]})
            assert self.assess(task, episode, {}).passed
        finally:
            episode.close()


def build():
    return RecordReport()
