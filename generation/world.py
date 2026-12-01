"""The world: state, tools, and a few database primitives scenes use to change it.

A world is a SQLite database plus a set of tools. A tool body is
`def run(conn, **args)` executed in a restricted namespace -- world files can be
generated, so they are not trusted by default.
"""
from __future__ import annotations

import ast
import base64
import json
import datetime
import sqlite3
import inspect
import jsonschema
from pathlib import Path

import re
from urllib.parse import parse_qsl, urlsplit

from generation.core import Result, Tool

_FORBIDDEN = {"__import__", "eval", "exec", "compile", "open", "input", "globals",
              "locals", "vars", "getattr", "setattr", "delattr", "exit", "quit"}


def _store(v):
    """Nested values are kept as JSON text, the way the tools that read them expect."""
    return json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v


def _verify(code: str) -> None:
    """A tool body may only query its own database. It runs in the same process
    as the data writer, so without this there is no boundary at all."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("tool body may not import")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN:
            raise ValueError(f"tool body may not use {node.id!r}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"tool body may not touch {node.attr!r}")


def _probe_args(world: "World", state: "State", tool: Tool) -> dict | None:
    """Arguments that will make this tool run, taken from the world's own rows.

    A parameter named after a column takes a real value of that column. A
    parameter not named after one takes the seed table's key, which is what a
    call like "by id" is almost always reached with first -- telecom's
    `get_details_by_id(id)` is the only call that returns a customer's line ids,
    and a probe that only matched column names would report every lookup as
    unable to reach a line and none as able to.

    Anything still unfilled goes by shape: a number gets 1, anything else an
    empty string. Multi-parameter writes are why this is not restricted to one
    argument -- `refuel_data(line_id, gb)` is the single repair in this world
    that takes a free amount, and it is exactly the one whose written columns
    nobody knew.
    """
    props = (tool.params.get("properties") or {}) if isinstance(tool.params, dict) else {}
    if not props:
        return None
    args: dict = {}
    for name, spec in props.items():
        kind = (spec or {}).get("type") if isinstance(spec, dict) else None
        val = None if kind in ("number", "integer") else _a_value_for(world, state, name)
        if val is None:
            val = 1 if kind in ("number", "integer") else ""
        args[name] = val
    return args


def _a_value_for(world: "World", state: "State", column: str):
    """A real value of this column from the world, or the seed key when the name
    is not a column at all."""
    for tb in world.tables:
        have = [c["name"] if isinstance(c, dict) else c for c in tb["columns"]]
        if column not in have:
            continue
        for row in state.rows(tb["name"]):
            val = row.get(column)
            if isinstance(val, (str, int)) and str(val).strip():
                return val
    for row in state.rows(world.seed_table):
        val = row.get(world.seed_key)
        if isinstance(val, (str, int)) and str(val).strip():
            return val
    return None


class State:
    """The live database for one episode."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row

    def rows(self, table: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(f'SELECT * FROM "{table}"')]

    def snapshot(self) -> dict:
        """Include actual Scene-created tables, not only the foundation schema."""
        names = [row[0] for row in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {name: self.rows(name) for name in names}

    def close(self) -> None:
        self.conn.close()


class World:
    def __init__(self, name: str, version: int, tables: list[dict], tools: list[Tool],
                 rules: list[str] | None = None, seed_table: str | None = None):
        self.name, self.version = name, version
        self.tables = tables                       # [{"name", "columns", "rows"}]
        self.tools = tools
        self.rules = rules or []                   # business rules told to the agent
        self.seed_table = seed_table or tables[0]["name"]   # who the person is
        self.policy = ""                                    # the domain's own document
        self.frame = "{instructions}\n\nRules:\n{policy}"
        self.instructions = (
            "You are a support agent. Use the tools you are given to do what the "
            "person asks. Call tools when you need information or need to change "
            "something; speak to the person when you need something only they can "
            "tell you, or when you are reporting back. Do not invent tool names.")
        self._anchors = None                                # world may name its own
        self.identifies: list[str] = []     # tools that establish who is asking
        self.hidden: list[str] = []
        self.personas: list[str] = []
        for t in tools:
            _verify(t.code)

    @classmethod
    def load(cls, path: str | Path) -> "World":
        d = json.loads(Path(path).read_text())
        tools = [Tool(name=t["name"], params=t.get("params", {}), code=t["code"],
                      desc=t.get("desc", t.get("description", "")),
                      holder=t.get("holder", "agent"), writes=bool(t.get("writes")))
                 for t in d["tools"]]
        w = cls(d["name"], int(d.get("version", 1)), d["tables"], tools,
                d.get("rules"), d.get("seed_table"))
        w._anchors = d.get("anchors")
        w.identifies = d.get("identifies") or []
        w.hidden = d.get("hidden") or []
        w.frame = d.get("frame") or w.frame
        w.instructions = d.get("instructions") or w.instructions
        doc = Path(path).with_suffix(".policy.md")
        if doc.is_file():
            w.policy = doc.read_text()
        who = Path(path).with_suffix(".personas.json")
        if who.is_file():
            w.personas = json.loads(who.read_text())
        return w

    def framed(self, rules: str) -> str:
        """The rules, in the shape this environment presents them."""
        return self.frame.format(instructions=self.instructions, policy=rules)

    def tool(self, name: str) -> Tool | None:
        return next((t for t in self.tools if t.name == name), None)

    def writes_tables(self, tool: Tool) -> list[str]:
        """Which tables a tool changes, read off its body. A task needs a verifiable
        change, so this is what says where one is even possible."""
        hits = re.findall(r"UPDATE\s+[\"']?(\w+)|INSERT\s+INTO\s+[\"']?(\w+)", tool.code, re.I)
        return sorted({a or b for a, b in hits})

    def hazards(self, tool: Tool) -> list[str]:
        """The ways a tool refuses, read off its own error branches.

        A tool that will not run unless the world is already in some state is
        the single largest reason a written reference does not execute -- the
        proposer writes a plausible call sequence against a world that cannot
        accept it. The conditions are not hidden anywhere: they are the strings
        the tool returns when it declines. Handing those to whoever writes the
        task turns a guess into a constraint."""
        seen, out = set(), []
        for m in re.finditer(r"""["'](?:Error:\s*)?([^"']{12,200}?)["']""", tool.code):
            text = m.group(1).strip()
            if not _REFUSAL.search(text) or text in seen:
                continue
            seen.add(text)
            out.append(text)
        return out

    def reveals(self, state: "State") -> dict[str, list[str]]:
        """Per read-only tool, which identifiers actually come back out of it.

        The companion to `hazards`, for the same reason and against the same
        failure. `hazards` exists because the proposer guesses at what a tool
        refuses; this exists because it guesses at what a tool returns, and the
        guess is wrong in the one place it matters most. Measured on a live run,
        24 of 25 ungrounded references were the identical mistake: the writer
        called `get_customer_by_phone` and then used a line id, because a tool
        that hands back a customer obviously hands back their lines. It does
        not -- all three of telecom's customer lookups `pop('line_ids')`, and
        the only call that returns them is `get_details_by_id` given a customer
        id, which nothing about its name suggests.

        That is not something to instruct around. It is a fact about the world,
        the world can be asked, and asking costs one call per read tool per run.
        Retail and airline answer that their user lookup does return the child
        ids, which is why their references were grounded by luck.
        """
        out: dict[str, list[str]] = {}
        cols = {c["name"] if isinstance(c, dict) else c
                for tb in self.tables for c in tb["columns"]}
        ids = sorted(c for c in cols if c.endswith(("_id", "_ids")))
        for tool in self.tools:
            if tool.writes or tool.holder != "agent":
                continue
            args = _probe_args(self, state, tool)
            if args is None:
                continue
            try:
                got = self.call(state, tool.name, args)
            except Exception:
                continue
            if not getattr(got, "ok", False):
                continue
            text = json.dumps(getattr(got, "value", None), default=str)
            here = [c for c in ids if f'"{c}"' in text]
            if here:
                out[tool.name] = here
        return out

    def mutates(self, state: "State") -> dict[str, list[str]]:
        """Per write tool, which columns it actually changes.

        The third of the same family as `hazards` (what a tool refuses) and
        `reveals` (what a lookup hands back): a fact about the world that
        everything downstream was guessing at.

        It exists because of one line I wrote. A scene declared a fault as
        `data_used_gb = over the limit`, repaired by `refuel_data` -- and
        `refuel_data` does not touch `data_used_gb`, it raises
        `data_refueling_gb`. The declaration contradicted itself, nothing
        checked it, the writer produced a check it could not satisfy, and the
        whole fault type -- 42% of the telecom tasks the evaluation runs --
        vanished from the corpus without a single error message. Ninety-one
        records were produced before anyone noticed.

        A tool that will not run in the state it is probed from reports nothing
        rather than an empty answer: `resume_line` needs a suspended line and
        `toggle_airplane_mode` needs the status bar looked at first, and
        "changes no columns" is the wrong thing to say about either.
        """
        out: dict[str, list[str]] = {}
        for tool in self.tools:
            if not tool.writes:
                continue
            args = _probe_args(self, state, tool)
            if args is None:
                continue
            before = {t["name"]: {str(r[t["columns"][0]["name"]]): dict(r)
                                  for r in state.rows(t["name"])} for t in self.tables}
            try:
                got = self.call(state, tool.name, args)
            except Exception:
                continue
            if not getattr(got, "ok", False):
                continue                  # refused here; says nothing about what it writes
            cols = set()
            for t in self.tables:
                key = t["columns"][0]["name"]
                for row in state.rows(t["name"]):
                    was = before[t["name"]].get(str(row.get(key)))
                    if was:
                        cols |= {c for c, v in row.items() if was.get(c) != v}
            gates = {c for c in cols if c.endswith(("_pending", "_checked"))}
            out[tool.name] = sorted(cols - gates) if cols - gates else []
        return out

    _COSMETIC: dict = {}

    def cosmetic(self) -> set:
        """Tools that write, but change nothing anyone asked for.

        Telecom's eleven diagnostics are all flagged `writes` because each sets
        a `..._checked` column the repair tools gate themselves on --
        `reseat_sim_card` refuses until `check_sim_status` has run. Treated as
        repairs they distort two things at once: acceptance's `check_too_loose`
        asks a check to notice their removal (it cannot; the final state is the
        same), and `solve_too_long` counts them against a reference whose whole
        point is to look at everything before acting. Nine of ten proposals from
        each of the two scenes built on looking-first died on one or the other.

        Not simply "writes no ordinary column": `mutates` answers that for a
        genuine repair too, whenever the repair is probe-dependent.
        `reset_apn_settings` writes `apn_reset_pending` and nothing else until a
        reboot lands it, so by columns alone it is indistinguishable from
        `check_sim_status` -- and calling it cosmetic would let a check ignore a
        real repair, which is the opposite mistake and a silent one. So it is
        the conjunction with `anchors`, which the world already computes and
        which already excludes tools that only record having looked.

        Probed once per world, off a fresh state, and cached: `mutates` runs
        every write tool, which is far too expensive to repeat per proposal.
        """
        if self.name not in World._COSMETIC:
            state = self.reset()
            try:
                real = {t.name for t in self.anchors}
                World._COSMETIC[self.name] = {n for n, cols in self.mutates(state).items()
                                              if not cols and n not in real}
            finally:
                state.close()
        return World._COSMETIC[self.name]

    @property
    def anchors(self) -> list[Tool]:
        """The write tools a task can be *about*.

        Not every write is something a person wants. Two kinds are not: a tool
        that records having looked at something (it writes, but the world is no
        different in any way anyone asked for), and the handoff to a human (a
        way of not doing the task). Both are recognisable by the naming these
        worlds already use; a world that names things differently can say so
        with an `anchors` list of its own.
        """
        if self._anchors is not None:
            named = set(self._anchors)
            return [t for t in self.tools if t.name in named]
        return [t for t in self.tools
                if t.writes and self.writes_tables(t)
                and not t.name.startswith(_NOT_A_GOAL)]

    @property
    def tag(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def seed_key(self) -> str:
        """The column that identifies a seed row. First column by convention."""
        tb = next(t for t in self.tables if t["name"] == self.seed_table)
        return tb["columns"][0]["name"]

    def reset(self) -> State:
        conn = sqlite3.connect(":memory:")
        for tb in self.tables:
            cols = ", ".join(f'"{c["name"]}" {c.get("type", "TEXT")}' for c in tb["columns"])
            conn.execute(f'CREATE TABLE "{tb["name"]}" ({cols})')
            names = [c["name"] for c in tb["columns"]]
            for row in tb.get("rows", []):
                conn.execute(f'INSERT INTO "{tb["name"]}" VALUES ({",".join("?" * len(names))})',
                             [_store(row.get(n)) for n in names])
        conn.commit()
        return State(conn)

    def call(self, state: State, name: str | Tool, args: dict) -> Result:
        tool = name if isinstance(name, Tool) else self.tool(name)
        if tool is None:
            return Result(ok=False, error=f"Tool '{name}' not found")
        try:
            jsonschema.validate(args, tool.argument_schema())
        except jsonschema.ValidationError as exc:
            return Result(ok=False, error="Invalid tool arguments: " + exc.message)
        missing = [p for p in tool.params.get("required", []) if p not in args]
        if missing:
            return Result(ok=False, error=f"missing argument(s): {', '.join(missing)}")
        scope: dict = {"__builtins__": _SAFE, "json": json, "datetime": datetime,
                       "base64": base64, "urlsplit": urlsplit, "parse_qsl": parse_qsl}
        state.conn.execute("SAVEPOINT envopt_tool")
        try:
            _verify(tool.code)
            exec(compile(tool.code, f"<{tool.name}>", "exec"), scope)
            try:
                inspect.signature(scope["run"]).bind(state.conn, **args)
            except TypeError as exc:
                raise ValueError("Tool schema/implementation mismatch: " + str(exc)) from exc
            out = scope["run"](state.conn, **args)
            if isinstance(out, dict) and "error" in out:
                state.conn.execute("ROLLBACK TO envopt_tool")
                state.conn.execute("RELEASE envopt_tool")
                return Result(ok=False, error=str(out["error"]))
            state.conn.execute("RELEASE envopt_tool")
            state.conn.commit()
        except Exception as exc:
            state.conn.execute("ROLLBACK TO envopt_tool")
            state.conn.execute("RELEASE envopt_tool")
            raise RuntimeError(f"environment_defect: {tool.name}: {type(exc).__name__}: {exc}") from exc
        return Result(ok=True, value=out)

    def normal(self, state: "State", table: str, spread: int = 6) -> dict:
        """What an untroubled row of this table looks like, read off the data.

        A scene that poses a situation has to be able to say the situation is
        the *only* thing wrong with the record it anchors on, and the way that
        was done was a hand-written list of healthy values per scene. Enumeration
        does not hold. Measured on telecom's 31 devices, the list had three
        different kinds of hole: `sim_status` is a fault on nine of them and no
        scene modelled it, `network_mode_preference` was being reset to '5g'
        which does not occur in the data at all (the healthy value is
        '4g_5g_preferred'), and `wifi_calling_enabled` was treated as broken when
        off although off is what 25 of 31 devices are. The proposer sees the whole
        row, writes a check over whatever looks wrong, and the reference cannot
        repair what the scene never injected -- 27 of 30 proposals in one run.

        The modal value is the right definition because it is the world's own:
        whatever most records have is what normal means here, and it keeps
        meaning that when the world is edited or replaced. Columns with many
        distinct values are identifiers or measurements, not conditions, and are
        left alone.
        """
        rows = state.rows(table)
        out: dict = {}
        if not rows:
            return out
        from collections import Counter
        for col in (t["columns"] for t in self.tables if t["name"] == table):
            for c in col:
                name = c["name"] if isinstance(c, dict) else c
                vals = Counter(str(r.get(name)) for r in rows)
                if len(vals) > spread or len(vals) < 2:
                    continue
                common, _ = vals.most_common(1)[0]
                raw = next(r[name] for r in rows if str(r.get(name)) == common)
                out[name] = raw
        return out

    def get(self, state: State, table: str, **where) -> dict | None:
        rows = self.find(state, table, **where)
        return rows[0] if rows else None

    def find(self, state: State, table: str, **where) -> list[dict]:
        if not where:
            return state.rows(table)
        cond = " AND ".join(f'"{k}" = ?' for k in where)
        cur = state.conn.execute(f'SELECT * FROM "{table}" WHERE {cond}', tuple(where.values()))
        return [dict(r) for r in cur]

    def set(self, state: State, table: str, where: dict, **fields) -> None:
        sets = ", ".join(f'"{k}" = ?' for k in fields)
        cond = " AND ".join(f'"{k}" = ?' for k in where)
        state.conn.execute(f'UPDATE "{table}" SET {sets} WHERE {cond}',
                           tuple(fields.values()) + tuple(where.values()))
        state.conn.commit()

    def add(self, state: State, table: str, row: dict) -> None:
        cols = ", ".join(f'"{k}"' for k in row)
        state.conn.execute(f'INSERT INTO "{table}" ({cols}) VALUES ({",".join("?" * len(row))})',
                           tuple(row.values()))
        state.conn.commit()

    def drop(self, state: State, table: str, **where) -> None:
        cond = " AND ".join(f'"{k}" = ?' for k in where)
        state.conn.execute(f'DELETE FROM "{table}" WHERE {cond}', tuple(where.values()))
        state.conn.commit()

    def replay(self, state: State, actions: list) -> list[Result]:
        """Reach a starting position through real tool calls, so it is always reachable."""
        return [self.call(state, name, args) for name, args in actions]

    def snapshot(self, state: State) -> str:
        return "\n".join(state.conn.iterdump())

    def restore(self, blob: str) -> State:
        conn = sqlite3.connect(":memory:")
        conn.executescript(blob)
        conn.commit()
        return State(conn)


_SAFE = {"len": len, "str": str, "int": int, "float": float, "bool": bool, "dict": dict,
         "list": list, "tuple": tuple, "set": set, "sorted": sorted, "sum": sum, "min": min,
         "max": max, "abs": abs, "round": round, "any": any, "all": all, "enumerate": enumerate,
         "zip": zip, "range": range, "isinstance": isinstance, "print": print,
         "next": next, "iter": iter, "reversed": reversed, "filter": filter,
         "map": map, "type": type, "getattr": getattr, "hasattr": hasattr,
         "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError,
         "TypeError": TypeError}


_REFUSAL = re.compile(r"\b(not |cannot|can't|must |already |no such|nothing |only |"
                      r"invalid|missing|first\?|requires?|unable)", re.I)

_NOT_A_GOAL = ("check_", "run_", "get_", "find_", "list_", "transfer_to_", "calculate")


def load_all(root: str | Path) -> dict[str, World]:
    return {p.stem: World.load(p) for p in sorted(Path(root).glob("*.json"))}
