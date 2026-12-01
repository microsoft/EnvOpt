"""Many runs -> one training file.

Production is run as several processes because scenes are independent; what
comes back is one `sft.jsonl` per process. Packing them is not concatenation:
the same task can be sampled several times, a task that k rollouts all solved
the same way contributes one trajectory of information rather than k, and a
single scene that happened to be cheap can otherwise take over the file.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ESCALATION_IS_THE_POINT = "beyond_repair"


def load(root: str | Path) -> list[dict]:
    return [json.loads(line)
            for p in sorted(Path(root).glob("**/sft.jsonl"))
            for line in p.read_text().splitlines() if line.strip()]


def identifiers(worlds: str | Path) -> dict[str, set]:
    """Per world, the tools its own policy says must be used before anything
    else. Declared in the world file, because it is a fact about the domain and
    not about any one batch."""
    out = {}
    for p in sorted(Path(worlds).glob("*.json")):
        d = json.loads(p.read_text())
        if not isinstance(d, dict):
            continue                    # sidecars such as *.personas.json
        if d.get("identifies"):
            out[d["name"]] = set(d["identifies"])
    return out


def shape(rec: dict) -> tuple:
    """Two records with the same task and the same call sequence teach the same
    thing twice."""
    calls = []
    for m in rec["messages"]:
        for c in m.get("tool_calls") or []:
            f = c.get("function") or c
            calls.append((f.get("name"), f.get("arguments")))
    return (rec["task_id"], tuple(calls))


def happened(rec: dict) -> bool:
    """Did the scenes this record is named after actually do anything?

    `Scene.shows` answers that per layer and production has been writing the
    answer into every record's meta since it was added. Nothing read it. That
    is not a small oversight: eight of the fifteen multi-fault records in the
    v2 cut said `many_faults: False` -- the scene's name on a record where the
    scene never happened -- and they went into training carrying a one-call
    episode as an example of multi-fault repair.

    Recording a check and not enforcing it is the same as not having it, and
    it costs more, because the number sitting in the file reads like something
    was verified.
    """
    shows = rec.get("meta", {}).get("shows")
    return not shows or any(shows.values())


def sound(rec: dict, ident: dict[str, set] | None = None) -> bool:
    """A record that would teach something false.

    Three ways that happens. Two are structural: a tool result with no call to
    answer to, and a call to something that is not a tool at all.

    A call to a tool the agent does not have is a third thing, and not unsound.
    In these worlds a good half of the actions belong to the person -- the brief
    describes them so the agent knows what to ask for, and the agent reaches for
    one directly, and the world says `Error: Tool X is not one of yours`. The
    agent then asks instead. That is the environment teaching its own shape, it
    is what the benchmark's own agent does, and the trace is worth more for
    containing it.

    Measured before this was allowed: 30 of 41 telecom records that had passed
    the difficulty band were thrown away here, 82 out-of-list calls between them,
    every single one answered by the world's refusal and none of them orphaned.
    Three quarters of the domain's usable data, dropped for being realistic.

    What stays rejected is a call the world never answered at all, and a result
    with nothing to answer.

    The third check is a rule the final-state check cannot see. Retail's policy
    says to authenticate "even when the user already provides the user id",
    telecom's says to identify the customer first; a trace that skipped it can
    still leave the database in the right state, and the checker will pass it
    while the benchmark's own assertions would not. It teaches skipping.
    """
    names = {t["function"]["name"] for t in rec.get("tools", [])}
    answers = {m["tool_call_id"]: str(m.get("content") or "")
               for m in rec["messages"] if m["role"] == "tool"}
    made, called = set(), set()
    for m in rec["messages"]:
        for c in m.get("tool_calls") or []:
            made.add(c["id"])
            name = (c.get("function") or c)["name"]
            called.add(name)
            if name not in names and not answers.get(c["id"], "").startswith("Error"):
                return False          # not the agent's, and the world did not refuse it
    if not set(answers) <= made:
        return False
    must = (ident or {}).get(rec.get("meta", {}).get("world", "").split("@")[0])
    return not must or bool(called & must)


def trim(rec: dict) -> dict:
    """Training supervises what the assistant says, so a trailing turn nobody
    answered is weight on nothing."""
    msgs = rec["messages"]
    while msgs and msgs[-1]["role"] != "assistant":
        msgs = msgs[:-1]
    return {**rec, "messages": msgs}


def pack(records: list[dict], per_task: int = 1, per_scene: int = 0,
         lo: float = 0.0, hi: float = 1.0, ident: dict | None = None) -> list[dict]:
    """One record per task: keep only tasks whose measured pass rate is in the
    band, then the single best trace of each.

    `per_task` defaults to 1 because k rollouts of one task are k answers to the
    same question, and the second one adds a rewording of a goal the model has
    already been shown rather than a new one. De-duplicating by call sequence is
    not enough to make them distinct -- measured on the previous cut, 26 of 225
    pairs had identical call sequences and differed only in an argument.

    Which one survives is therefore a real choice, and it is the shortest --
    measured in tool calls and user turns, not messages, because a tool result
    is the environment answering a call that has already been counted. Every
    candidate already passed the check, so length is the difference between
    solving it and circling it; in the benchmark's own traces the passing ones
    average 9.2 calls against 13.1 for the failures.

    The band is applied here rather than during production on purpose. A task's
    rate is measured once and travels with every trace it produced, so widening
    or narrowing it afterwards costs nothing, while a task discarded during
    production has to be paid for again.

    It does not apply to a record that did not come from sampling at all. The
    band is a statement about the student's measured rate, and a rescued or
    guided task's rate is zero by construction -- that is the reason the record
    exists. Filtering those by the same number throws away exactly the slice
    collected because the band could not reach it, which is what happened: a
    cut of 392 packed to 55 because every guided record was scored against a
    band it was built to sit outside.
    """
    seen, by_task = set(), defaultdict(list)
    banded = [r for r in records if lo <= r["meta"].get("pass_rate", 0) <= hi
              and not r["meta"].get("by")]
    records = [trim(r) for r in records
               if (r["meta"].get("by")
                   or lo <= r["meta"].get("pass_rate", 0) <= hi)
               and sound(r, ident) and happened(r) and looks_sampled(r, banded)]
    records = [r for r in records if len(r["messages"]) >= 3 and not escalates(r)]
    for r in sorted(records, key=lambda r: (agent_calls(r), sum(user_turns(r)))):
        s = shape(r)
        if s in seen:
            continue
        seen.add(s)
        by_task[r["task_id"]].append(r)

    out = [r for rs in by_task.values() for r in rs[:per_task]]
    if per_scene:
        kept, n = [], Counter()
        for r in out:
            sc = r["meta"].get("scene", "?")
            if n[sc] < per_scene:
                kept.append(r)
                n[sc] += 1
        out = kept
    return out


def escalates(rec: dict) -> bool:
    """The agent handed the episode to a human when it should not have.

    The blanket version of this rule was built on a misreading. It said the
    benchmark scores reaching for a human as failure -- "24 times across its 44
    telecom failures, almost never in the 13 it passes" -- which was one run of
    57 simulations read the wrong way round. Counted over 4104 telecom
    simulations across 25 versions: the agent transfers in 40-69% of the
    episodes it *passes*, and the untrained model does it in 55% of its own,
    because 61% of the benchmark's service tasks lock the SIM with a PIN and 33%
    suspend a line whose contract has ended, and its policy directs an
    escalation for both.

    What is true is the narrower claim. In a task built here, everything wrong
    is inside the agent's reach -- acceptance proved it by walking a reference
    that repaired all of it -- so a transfer means the student gave up, and the
    record teaches giving up. That is still never data.

    `beyond_repair` is the exception, and it is the reason the rule needed a
    scope rather than a repeal: it poses a fault no tool in the world can touch,
    and its verdict is satisfied only by an episode that repairs the rest and
    then hands over. Dropping those records deletes the half of the judgement
    the corpus is missing.
    """
    if ESCALATION_IS_THE_POINT in str(rec.get("meta", {}).get("scene", "")):
        return False
    for m in rec["messages"]:
        for c in m.get("tool_calls") or []:
            if "human" in (c.get("function") or c)["name"]:
                return True
    return False


def looks_sampled(rec: dict, banded: list[dict]) -> bool:
    """A record that skipped the band has to look like one that did not.

    The band filters difficulty, and it also does something nobody designed it
    to do: it only ever accepts trajectories the student walked unaided, so the
    distribution is right for free. That protection is invisible until a channel
    goes around it. Two did -- a stronger actor replaying, and the reference
    dubbed into a conversation -- and the only gate they were given was "does it
    pass the verdict", which said nothing about shape. Guided telecom data cost
    0.081, over three runs, each with one more defect fixed.

    So anything carrying `meta.by` is measured against the records that did come
    through the band, on axes that are observable without reading the benchmark:
    how many calls the agent made, and how much of the conversation was the
    person. Outside the middle 90% of both, it is dropped.

    A hinted rollout is the student's own and should sit inside this comfortably.
    That is the point of checking rather than assuming.
    """
    if not rec["meta"].get("by") or len(banded) < 20:
        return True
    def span(f):
        xs = sorted(f(r) for r in banded)
        return xs[len(xs) // 20], xs[-max(1, len(xs) // 20)]
    lo_c, hi_c = span(agent_calls)
    lo_u, hi_u = span(lambda r: sum(user_turns(r)))
    return (lo_c <= agent_calls(rec) <= hi_c
            and lo_u <= sum(user_turns(rec)) <= hi_u)


def agent_calls(rec: dict) -> int:
    return sum(len(m.get("tool_calls") or []) for m in rec["messages"])


def user_turns(rec: dict) -> tuple[int, int]:
    """(user turns, user calls) -- times the person spoke, and times they ran
    one of their own tools. The opening request is the first user turn.

    The calls are read from `meta`, not counted in the transcript: what the
    person does on their own device is not in the record any more. tau2 shows
    the agent only the messages the person wrote *without* a tool call, so the
    record is written that way too, and `person_steps` already holds the count.
    """
    turns = sum(1 for m in rec["messages"] if m["role"] == "user")
    return turns, int(rec.get("meta", {}).get("person_steps") or 0)


def span(xs: list[int]) -> str:
    xs = sorted(xs)
    return f"min {xs[0]} med {xs[len(xs) // 2]} max {xs[-1]}"


def actuation(records: list[dict]) -> str:
    """How often each declared mechanism actually fired.

    Three defects in one day had the same shape, and none of them was visible in
    any score: a pushback branch written against a value nothing ever returns
    (0%), a `shows` predicate true of every conversation (100%), and a difficulty
    controller whose trigger could not be reached at the rate the data arrives
    (0%). Each was a correct mechanism with an unreachable or unavoidable
    condition, and each survived for as long as it did because nobody asked how
    often it ran.

    `Scene.fire` has been writing this into every record from the day it was
    added. Reading it back is one pass. Anything at 0% is not implemented;
    anything at 100% is not a check.
    """
    fired = defaultdict(lambda: [0, 0])
    for r in records:
        for name, ok in (r.get("meta", {}).get("shows") or {}).items():
            fired[name][0] += 1 if ok else 0
            fired[name][1] += 1
    out = [f"{'mechanism':<30}{'fired':>7}{'of':>7}{'rate':>7}"]
    for name, (ok, tot) in sorted(fired.items(), key=lambda x: -x[1][1]):
        rate = ok / max(tot, 1)
        flag = ""
        if tot >= 20 and rate < 0.02:
            flag = "  <- never fires: not implemented"
        elif tot >= 20 and rate > 0.98:
            flag = "  <- always fires: not a check"
        out.append(f"{name:<30}{ok:>7}{tot:>7}{rate:>6.0%}{flag}")
    return "\n".join(out)


def report(records: list[dict]) -> str:
    if not records:
        return "nothing to report"
    lines = [f"{len(records)} records"]
    for field in ("world", "scene", "change"):
        c = Counter(r["meta"].get(field, "?") for r in records)
        lines.append(f"\nby {field} ({len(c)} distinct)")
        for k, v in c.most_common(24):
            lines.append(f"  {v:5}  {k}")
    rates = [r["meta"].get("pass_rate", 0) for r in records]
    lines.append(f"\nagent tool calls  {span([agent_calls(r) for r in records])}")
    lines.append(f"user turns        {span([user_turns(r)[0] for r in records])}")
    lines.append(f"user calls        {span([user_turns(r)[1] for r in records])}"
                 f"   (a tool only the person can run)")
    band = Counter(f"{int(r * 10) / 10:.1f}" for r in rates)
    lines.append("pass rate of the task each trace came from: "
                 + ", ".join(f"{k}:{v}" for k, v in sorted(band.items())))
    lines.append(f"distinct tasks: {len({r['task_id'] for r in records})}")
    return "\n".join(lines)
