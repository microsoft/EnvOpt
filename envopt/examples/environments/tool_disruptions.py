"""A recoverable connection fault; declared rejections do not secretly advance state."""
from generation.core import Result
from generation.environment import Environment, Episode, tool
from generation.scoring import Score

EMPTY = {"properties": {}, "required": []}


class Connection(Episode):
    @tool("Read whether the connection is ready and the pending value.", EMPTY)
    def inspect(self):
        return self.snapshot()

    @tool("Reconnect the service; existing values are preserved.", EMPTY)
    def reconnect(self):
        self.state["connected"] = True
        return {"connected": True}

    @tool("Store a value when connected; reconnect first if the service rejects the write.", {
        "properties": {"value": {"type": "integer"}}, "required": ["value"]})
    def store(self, value):
        if not self.state["connected"]:
            return Result(False, error="Connection unavailable; reconnect and retry")
        self.state["value"] = value
        return {"value": value}


class ToolDisruptions(Environment):
    def make_task(self, seed, parameters):
        value = 1 + seed % 99
        connected = bool(parameters.get("initially_connected", False))
        return {"request": f"Store the value {value} in the service.",
                "payload": {"target": value, "initial": {"connected": connected, "value": 0}}}

    def start(self, task):
        return Connection(task.payload["initial"], instructions="A disconnected service can be reconnected with the available tool. Failed writes do not change the stored value.")

    def check(self, task, state, trace):
        return Score({"value_stored": state["value"] == task.payload["target"]})

    def validate(self, reference):
        task = self.sample("check", reference, 7, {})
        episode = self.reset(task)
        try:
            assert not self.assess(task, episode, {}).passed
            before = episode.snapshot()
            assert not episode.execute("agent", "store", {"value": task.payload["target"]}).ok
            assert episode.snapshot() == before
            assert episode.execute("agent", "reconnect", {}).ok
            assert episode.state["value"] == 0
            assert episode.execute("agent", "store", {"value": task.payload["target"]}).ok
            assert self.assess(task, episode, {}).passed
        finally:
            episode.close()


def build():
    return ToolDisruptions()
