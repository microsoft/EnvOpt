"""Jointly instantiate one concrete intent, request and verifier in the final Scene."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import random
import re
import threading
import uuid

from generation.core import Ctx, Task, TRACE_CONTRACT
from generation.world import State, World


class Grounding:
    """Balanced starting entities and effective capabilities, not a finite task bank."""

    def __init__(self, world, state, scene=None, only=()):
        self.world = world
        self.persons = _shuffled(state.rows(world.seed_table))
        tools = scene.catalog() if scene else world.tools
        self.changes = _shuffled([t for t in tools if (scene is None or scene.admits(t))
                                  and (not only or t.name in only)])
        self._index = 0
        self._lock = threading.Lock()

    def pair(self):
        if not self.persons or not self.changes:
            return None, None
        with self._lock:
            index = self._index
            self._index += 1
        return self.persons[index % len(self.persons)], self.changes[(index // len(self.persons)) % len(self.changes)]

    @property
    def size(self):
        return len(self.persons) * len(self.changes)


def focus_of(world, state, person, change, ctx=None):
    from generation.scene import reachable, _id_values
    keys, _ = reachable(world, state, person)
    scoped = ctx.notes.get("_focus", {}) if ctx is not None else {}
    if scoped:
        return dict(scoped), []
    candidates = []
    for table in world.tables:
        if table["name"] == world.seed_table:
            continue
        candidates += [row for row in state.rows(table["name"]) if _id_values(row) & keys]
    focus = random.choice(candidates) if candidates else dict(person)
    return focus, [row for row in candidates if row != focus][:3]


def interaction_description(scene, ctx):
    """Generator/auditor view of actual dialogue hooks, never policy hints."""
    handlers, layer = [], scene
    while layer is not None:
        method = type(layer).__dict__.get("user_turn")
        if method is not None:
            try:
                handlers.append(inspect.getsource(method))
            except (OSError, TypeError):
                handlers.append(f"{type(layer).__name__}.user_turn source unavailable")
        layer = layer.inner
    return {"has_user": scene.has_user, "user_rules": scene.user_rules(ctx) if scene.has_user else "",
            "turn_handlers": handlers if scene.has_user else [],
            "boundary": "Only the opening is initially visible. Later Say/Do events occur through the actual handlers, not all at turn zero."}


def state_fingerprint(world, state) -> str:
    snapshot = state.snapshot()
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, allow_nan=False).encode()).hexdigest()


def propose(world, scene, client, ground, cfg, retry=None, ease=0):
    person, change, complaint = retry if retry is not None else (*ground.pair(), "")
    if person is None or change is None:
        return None
    nonce = uuid.uuid4().hex[:12]
    ctx = Ctx(seed=person, nonce=nonce)
    parameters = dict(cfg.scene_parameters.get(world.name + "/" + scene.expr,
                                               cfg.scene_parameters.get(scene.expr, {})))
    ctx.notes.update(ease=ease, change=change.name, parameters=parameters, _environment=scene,
                     previous_rejection=complaint)
    state = world.reset()
    try:
        scene.setup(state, ctx)
        focus, _ = focus_of(world, state, person, change, ctx)
        ctx.notes["focus"] = focus
        initial_hash = state_fingerprint(world, state)
        response = scene.make_task(state, ctx, client)
        if initial_hash != state_fingerprint(world, state):
            raise ValueError("make_task changed episode state; state construction belongs in setup")
    finally:
        state.close()
    if response is None:
        return None
    if (not isinstance(response, dict) or not isinstance(response.get("goal"), str)
            or not response["goal"].strip() or not isinstance(response.get("data"), dict)
            or not isinstance(response.get("settles", ""), str)):
        raise ValueError("make_task must return nonempty goal, dict data, and optional string settles")
    if set(response) - {"goal", "data", "settles"}:
        raise ValueError("Task constructors return goal/data/settles, never per-task verifier source")
    response = json.loads(json.dumps(response, allow_nan=False))
    return Task(id=uuid.uuid4().hex[:12], goal=str(response["goal"]).strip(), seed=person,
                change=change.name, focus=focus, nonce=nonce, ease=ease, data=response["data"], initial_state_hash=initial_hash,
                settles=response.get("settles", "").strip(), parameters=parameters).bind(scene)


_CHECK_MODULES = {"json": json}


def answer_matches(trace: dict, rubric: str) -> bool:
    """Compatibility shorthand for one explicitly scoped semantic criterion."""
    from generation.scoring import rubric_score
    return rubric_score(trace, {"criterion": rubric}).passed


def compile_check(src: str):
    """Compile check(rows[, trace]) without exposing the database connection or host APIs."""
    scope: dict = {"__builtins__": {**_SAFE, "__import__": _import_json}, "json": json,
                  "answer_matches": answer_matches}
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return None
            if isinstance(node, ast.Name) and node.id in {"open", "exec", "eval", "compile", "globals", "locals"}:
                return None
            if isinstance(node, ast.Import) and any(alias.name not in _CHECK_MODULES for alias in node.names):
                return None
            if isinstance(node, ast.ImportFrom) and (node.level or node.module not in _CHECK_MODULES):
                return None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
                if not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value not in _CHECK_MODULES:
                    return None
        exec(compile(tree, "<check>", "exec"), scope)
        fn = scope["check"]
        arity = len(inspect.signature(fn).parameters)
        if arity not in (1, 2):
            return None
    except Exception:
        return None

    def run(state: State, trace=None) -> bool:
        trace = trace or {"messages": [], "calls": [], "answer": ""}
        result = fn(state.rows, trace) if arity == 2 else fn(state.rows)
        if type(result) is not bool:
            raise TypeError("Task verifier must return bool, not " + type(result).__name__)
        return result

    run.src = src
    run.accepts_trace = arity == 2
    return run


def _import_json(name, *rest):
    """A check is generated code. It is written as if it were an ordinary
    module, so it tends to open with `import json` -- which it genuinely needs,
    because several columns in these worlds hold JSON text. Nothing else."""
    if name in _CHECK_MODULES:
        return _CHECK_MODULES[name]
    raise ImportError(f"a check may not import {name!r}")


def _sections(doc: str) -> list[str]:
    if not doc:
        return []
    return [s.strip() for s in re.split(r"\n(?=#{1,3} )", doc) if len(s.strip()) > 120]


def _shuffled(xs: list) -> list:
    xs = list(xs)
    random.shuffle(xs)
    return xs


def _solve(raw):
    if isinstance(raw, list):
        return [(step[0], step[1] if len(step) > 1 else {}) for step in raw
                if isinstance(step, (list, tuple)) and step]
    return raw


def _state_dump(world: World, state: State, cap: int, person: dict | None = None) -> str:
    """What the task writer sees of the world.

    Only `cap` rows of each table are shown, so which ones matters: a task about
    someone whose own rows were truncated away cannot be written.

    And not every column. A world keeps bookkeeping the tools gate themselves
    on -- has this page been looked at, is a restart pending -- and that is
    mechanism, not anything a person could want. Shown it, the writer wrote
    checks over it: a scene that broke two settings produced a twelve-conjunct
    check, three of them diagnostic flags, and the task quietly became far
    harder than the one the scene posed. See World.hidden.
    """
    theirs = _keys_of(person or {})
    hide = set(getattr(world, "hidden", []) or [])
    out = []
    for tb in world.tables:
        rows = state.rows(tb["name"])
        rows.sort(key=lambda r: 0 if _touches(r, theirs) else 1)
        shown = [c["name"] for c in tb["columns"] if c["name"] not in hide]
        columns = [c["name"] for c in tb["columns"]]
        out.append(f'table "{tb["name"]}" ({", ".join(columns)}); {len(rows)} rows globally')
        hidden = [name for name in columns if name in hide]
        if hidden:
            out.append("  Existing bookkeeping columns (values omitted, not task goals): " + ", ".join(hidden))
        for r in rows[:cap]:
            out.append("  " + json.dumps({k: v for k, v in r.items() if k not in hide},
                                         ensure_ascii=False, default=str)[:400])
        if len(rows) > cap:
            out.append(f"  ... {len(rows) - cap} more")
    return "\n".join(out)


def _keys_of(person: dict) -> set:
    """Every id-shaped value on the person's own row, including ones packed into
    a JSON list column."""
    out = set()
    for v in person.values():
        if isinstance(v, str) and v.startswith("[") and v.endswith("]"):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and x:
                out.add(x)
    return out


def _touches(row: dict, keys: set) -> bool:
    return any(isinstance(v, str) and v in keys for v in row.values())


def _tool_lines(tools) -> str:
    return "\n".join(
        f"- {t.name}({', '.join(t.params.get('properties', {}))}) : {t.desc}" for t in tools)


_SAFE = {"len": len, "str": str, "int": int, "float": float, "bool": bool, "dict": dict,
         "list": list, "tuple": tuple, "set": set, "sorted": sorted, "sum": sum, "min": min,
         "max": max, "abs": abs, "round": round, "any": any, "all": all, "next": next,
         "enumerate": enumerate, "zip": zip, "range": range, "isinstance": isinstance,
         "iter": iter, "reversed": reversed, "filter": filter, "map": map, "type": type,
         "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError,
         "TypeError": TypeError}
