"""Types. Everything the framework passes around lives here."""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any, Callable, Union


@dataclass(frozen=True)
class Tool:
    name:   str
    params: dict                      # {"properties": {...}, "required": [...]}
    code:   str                       # def run(conn, **args) -> dict
    desc:   str  = ""
    holder: str  = "agent"            # "agent" | "user"
    writes: bool = False

    def argument_schema(self) -> dict:
        """Fixed tool signatures reject undeclared arguments by default."""
        return {"type": "object", "additionalProperties": False, **self.params}

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.desc,
                             "parameters": self.argument_schema()}}


@dataclass
class Result:
    ok:    bool
    value: Any = None
    error: str | None = None

    def render(self) -> str:
        import json
        return json.dumps(self.value, ensure_ascii=False, default=str) if self.ok \
            else f"Error: {self.error}"


@dataclass(frozen=True)
class Say:
    text: str


@dataclass(frozen=True)
class Do:
    tool: str
    args: dict


@dataclass(frozen=True)
class Done:
    text: str = ''


Move = Union[Say, Do, Done]

TRACE_CONTRACT = 'trace is {"messages": [agent-visible OpenAI-style messages], "calls": [{"tool": "actual_tool_name", "args": {}, "ok": true, "error": null, "by": "agent or user", "result": "actual return value, which may be an object"}], "answer": "last assistant answer"}. The complete-environment (v3) loop additionally supplies ordered events: {"kind":"message", "actor":"agent or user", "message":{...}, "visible_to_agent":bool} and {"kind":"tool", ...the actual call record}. Use these actual v3 events when relative message/action chronology matters; do not invent a fallback that erases ordering. Tool names are in calls[i]["tool"], NOT name or tool_name. ok means execution succeeded, not that the requested business condition holds; inspect that call\'s result. Execution evidence includes user tool results for verification, but those private results are NOT inserted into agent messages. Do not align calls to messages by list index or infer that the agent knew private results before the user reported them. Trace evidence is the actual executed episode, not the reference.'


@dataclass
class Task:
    id:    str
    goal:  str                        # what the person wants, in words
    seed:  dict                       # the record this is about: who the person is
    check: Callable | None = None     # bound verifier; never generated per v2 Task
    solve: Any = None                 # reference: [(tool, args)] or prose. either is fine
    change: str = ""                  # the write-tool this task was anchored on
    focus: dict = field(default_factory=dict)   # the one record of theirs this is about
    delta: list = field(default_factory=list)   # the cells the reference moved; filled by accept
    source: str = ""                  # `check` as written, so a task can be read back
    nonce: str = ""                   # the episode's draw; see Ctx.nonce
    ease:  int = 0                    # how far this task was stepped down; see Scene.setup
    settles: str = ""                 # what the person accepts as done, and what they will agree to
    parameters: dict = field(default_factory=dict)  # explicit, run-local Scene difficulty settings
    data: dict | None = None          # concrete goal data; None identifies a historical v1 Task
    initial_state_hash: str = ""      # framework-owned replay check, not a model-written requirement

    def bind(self, scene):
        """Resolve this Task's verifier from its recorded, immutable Scene revision."""
        from copy import deepcopy
        from dataclasses import replace
        if self.data is None:
            return self
        def check(state, trace):
            from generation.propose import state_fingerprint
            from generation.scoring import as_score
            before = state_fingerprint(scene.world, state)
            result = scene.check(deepcopy(self.data), state.rows, trace)
            if before != state_fingerprint(scene.world, state):
                raise ValueError("Scene.check mutated the environment")
            return as_score(result)
        check.accepts_trace = True
        return replace(self, check=check)

    @property
    def executable_solve(self) -> list | None:
        return self.solve if isinstance(self.solve, list) else None

    def written(self) -> dict:
        """Everything needed to rebuild this task later. A task that cannot be
        written down cannot be revisited, and the tasks worth revisiting are the
        ones no rollout solved."""
        result = {"id": self.id, "goal": self.goal, "seed": self.seed,
                "source": self.source, "solve": self.solve,
                "change": self.change, "focus": self.focus, "nonce": self.nonce,
                "ease": self.ease, "settles": self.settles, "parameters": self.parameters}
        if self.data is not None:
            result.pop("source")
            result.pop("solve")
            result.update(data=self.data, verifier="scene.check", initial_state_hash=self.initial_state_hash)
        return result

    @classmethod
    def read(cls, d: dict, check=None) -> "Task":
        return cls(id=d["id"], goal=d["goal"], seed=d["seed"], check=check,
                   solve=d.get("solve"), change=d.get("change", ""),
                   focus=d.get("focus") or {}, source=d.get("source", ""),
                   nonce=d.get("nonce", ""), ease=int(d.get("ease") or 0),
                   settles=d.get("settles", ""), parameters=dict(d.get("parameters") or {}),
                   data=d.get("data"), initial_state_hash=d.get("initial_state_hash", ""))

    def evaluate(self, state, messages=None, calls=None, grading=None):
        """Score once; strict completion and training reward share this result."""
        from generation.scoring import as_score
        messages, calls = messages or [], calls or []
        if self.data is not None:
            from copy import deepcopy
            messages, calls = deepcopy(messages), deepcopy(calls)
        answer = next((str(m.get("content") or "") for m in reversed(messages)
                       if m.get("role") == "assistant" and not m.get("tool_calls")), "")
        evidence = {"messages": messages, "calls": calls, "answer": answer,
                    "grading": grading if grading is not None else []}
        if getattr(self.check, "accepts_trace", False):
            return as_score(self.check(state, evidence))
        return as_score(self.check(state))

    def satisfied(self, state, messages=None, calls=None, grading=None) -> bool:
        return self.evaluate(state, messages, calls, grading).passed


NO_TOOL = Tool(name="", params={}, code="", desc="", holder="agent", writes=False)


def call_record(tool: str, args: dict, ok: bool, error=None,
                by: str = "agent", *, result=None) -> dict:
    """One entry of `Trace.calls`, built in one place.

    Two sides of the framework produce this list -- a rollout, and acceptance
    walking the reference -- and nothing said they had to agree, so they did not:
    acceptance was emitting `{"tool": name}` alone. Any verdict channel that
    reads a field a rollout always sets then reads None from a reference, which
    is how a scene came to reject every task it posed.

    The shape is a contract between whoever makes the calls and whoever judges
    them. Contracts belong somewhere both sides import.
    """
    return {"tool": tool, "args": deepcopy(args), "ok": bool(ok), "error": error,
            "by": by, "result": deepcopy(result)}


@dataclass
class Trace:
    messages: list[dict]              # already in training format
    calls:    list[dict]              # execution evidence; user results are not agent messages
    passed:   bool
    world:    str = ""                # "telecom@3"
    scene:    str = ""                # "dual_control+flaky_write"
    task_id:  str = ""
    seed_id:  str = ""
    error:    str | None = None       # this rollout broke, e.g. the endpoint refused
    tools:    list = field(default_factory=list)   # the schemas the agent was shown
    meta:     dict = field(default_factory=dict)   # stamped by produce, for the record
    fired:    dict = field(default_factory=dict)   # which scenes actually did something
    reward:   float | None = None     # None only for historical traces without fractional scoring

    def key(self) -> tuple:
        """Call sequence, for de-duplicating within one task."""
        import json
        return tuple((c["tool"], json.dumps(c["args"], sort_keys=True, default=str))
                     for c in self.calls)


@dataclass
class Ctx:
    """One episode's context. Everything a scene may keep for the length of an
    episode lives here, not on the scene: a scene object is shared across the k
    concurrent rollouts of a task, so state kept on `self` is a race between
    them, and a scene that recorded what it broke on itself had eight rollouts
    reading each other's faults.

    `nonce` makes an episode reproducible. A scene may draw -- which faults to
    inject, which detail to get wrong -- and the draw has to come out the same
    way when the task is written, when the reference is walked, and in every
    rollout, or the three are simply not looking at the same world. They were
    not: the writer solved for one set of faults, acceptance injected another,
    and the reference then flipped working settings into broken ones."""

    seed:  dict
    turn:  int = 0
    notes: dict = field(default_factory=dict)
    nonce: str = ""

    @classmethod
    def for_task(cls, task):
        from copy import deepcopy
        ctx = cls(seed=task.seed, nonce=task.nonce)
        ctx.notes.update(goal=task.goal, settles=task.settles, focus=task.focus,
                         ease=task.ease, change=task.change, parameters=dict(task.parameters),
                         task_data=deepcopy(task.data))
        return ctx

    @property
    def rng(self):
        """This episode's stream. Same nonce, same draws."""
        import random as _r
        return _r.Random(self.nonce or 0)

    def mine(self, owner) -> dict:
        """A scene's own corner of the notes, keyed by its class."""
        return self.notes.setdefault("_scene", {}).setdefault(type(owner).__name__, {})


@dataclass
class Row:
    """One line of the ledger. Keyed by scene *and* anchor, because a scene that
    breaks one tool while the rest keep working looks healthy in aggregate --
    which is exactly how a scene that made three tools impossible went unnoticed
    while its overall output read as fifteen good records."""

    scene:    str
    anchor:   str = ""
    ordered:  int = 0
    proposed: int = 0
    accepted: int = 0
    dead:     int = 0
    learn:    int = 0
    mastered: int = 0
    won:      int = 0                 # winning traces from tasks that passed filter 1
    banked:   int = 0
    rejected: dict = field(default_factory=dict)   # why proposals did not become tasks
    errors:   int = 0                              # rollouts that broke rather than failed

    @property
    def retention(self) -> float:
        return self.banked / self.won if self.won else 0.0
