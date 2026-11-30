"""A hint written for this task, not for the scene it belongs to.

A scene can say in the abstract what is hard about it -- "more than one thing
is wrong here, do not stop at the first" -- and that sentence is the same for
every task the scene produces. Measured, it is not enough: the student reached
6 calls and 2 device-side actions on a multi-fault task and then transferred to
a human, having checked one subsystem of four. It was not short of ability. It
was short of knowing where to look and how many places.

So the hint is written per task, by a capable model that can see what the
generic sentence cannot: the specific symptom, which subsystems bear on it,
which actions refuse until something else has happened.

Two rules, and the second is the one that makes this trainable at all.

**It may not give the answer.** Not the record, not the argument, not the call
sequence. Those have to be found by calling tools, because finding them is the
skill; a hint that can be copied out teaches copying. SPADE, which generates
hints from game source and scores environments by R(hint) - R(no hint), states
the same rule for a different reason -- a leakable hint makes every environment
look valuable and trains the generator to build ones that are unsolvable
without the leak.

This rule is carried by the prompt alone. A substring filter over tool names,
`focus` values and tokens like `"call "` used to sit after it, and measured on
24 real briefings it dropped two, both wrongly: one for the English word
"active", which is also a `line_state` value, and one for "call", which in a
telecom domain is the subject matter rather than a leak. It was rejecting most
reliably in the domain that most needs the channel.

**It is stripped before the record is written.** `rollout` rebuilds the brief
without it, which it can do exactly because `told` is a pure function. So the
hint is scaffolding for reaching the trajectory, and the trajectory is written
down as though nobody had helped. That is only honest if the first rule holds:
strip a hint that gave the answer, and the reasoning left behind presupposes
something the context no longer contains.

What this is not: the reference. The base model still chooses every call, still
gropes, still backtracks. A hint changes what it knows going in, not what it
does -- which is why a hinted rollout is still a rollout, and the reference
replay this module replaced was not.
"""
from __future__ import annotations

import re

WRITE = """A support agent is about to be given the task below. Write it a
briefing: what to watch out for, in one short paragraph.

WHAT THIS SITUATION IS FOR -- the kind of episode it is meant to produce:
{why}

WHAT THE PERSON OPENS WITH:
{goal}

WHAT COUNTS AS DONE, in the verdict's own words. Only you see this, and the
agent never will:
{check}

A ROUTE THAT WORKS, for calibration. These are the calls a correct episode
makes, in order. They tell you which things are wrong -- a repair names its
fault -- and how far the agent has to get. Some of them are there only to
unlock a later one, and some settings are turned off rather than on; work that
out from the tool descriptions below. Never name a call, never say how many
there are:
{route}

WHAT THE AGENT CAN DO:
{tools}
{person_tools}
WHAT SOME OF THOSE REFUSE, IN THE WORLD'S OWN WORDS:
{hazards}

RULES FOR THE BRIEFING:

1. Say what to be careful of. Which kinds of thing are worth checking before
   concluding, what order things have to happen in, what a plausible-looking
   stopping point might be hiding. Be specific to THIS situation, not generic
   advice about being thorough.
   Name the SYMPTOM in the person's own terms wherever the fault has one -- "the
   month's data allowance is spent", "the line is suspended", "the handset is in
   flight mode". That is not the answer; it is what a competent agent would have
   worked out from one lookup, and it is what an abstract briefing leaves the
   agent guessing at. Written without it, one briefing for a spent allowance
   told the agent to look for an unpaid bill, because the request mentioned
   being willing to pay and nothing else in the briefing said otherwise.

2. GIVE NOTHING AWAY THAT HAS TO BE FOUND BY LOOKING. Not a record, not an id,
   not a number, not a tool name, not an order of calls. The agent has to reach
   all of that itself, and a briefing it can follow without looking is worse
   than no briefing.

   What is NOT giving it away: the kind of thing that is wrong, in the words the
   person would use. "The month's data allowance is spent." "The line is
   suspended." "The handset is in flight mode." That is what a competent agent
   works out from one lookup, and withholding it is what leaves a briefing
   saying only "do not stop at the first explanation" -- true of every task this
   scene ever poses, and therefore no help on any of them. Say which things are
   wrong; never say which record they are wrong on or what to call to fix them.

3. DO NOT QUOTE THE REQUEST BACK. The agent is about to be given it in full.
   A briefing that repeats it has spent its only paragraph saying nothing.

Three or four sentences. No lists, no tool names, no ids. Write it as one
paragraph addressed to the agent."""


def write(scene, task, world, client, cfg=None) -> str:
    """One hint for one task. Empty string if it cannot be written -- a rollout
    without a hint is the ordinary case, not a failure."""
    agent_tools = [t for t in world.tools if t.holder != "user"]
    person_tools = [t for t in world.tools if t.holder == "user"]
    seen, hazards = set(), []
    for t in world.tools:
        if not t.writes:
            continue
        for h in world.hazards(t):
            if h not in seen:
                seen.add(h)
                hazards.append(h)
    try:
        said = client.chat([{"role": "user", "content": WRITE.format(
            why=scene.WHY or getattr(scene, "expr", "") or "an ordinary request",
            goal=task.goal,
            tools="\n".join(f"- {t.name}: {t.desc}" for t in agent_tools[:40]),
            person_tools=("\nTHINGS ONLY THE PERSON CAN DO, IF THE AGENT ASKS:\n"
                          + "\n".join(f"- {t.name}: {t.desc}" for t in person_tools[:40])
                          + "\n") if person_tools else "",
            hazards="\n".join(f"- {h}" for h in hazards[:40]) or "(nothing recorded)",
            check=(task.source or "(not recorded)").strip()[:1200],
            route=", ".join(n for n, _ in (task.executable_solve or [])) or "(none recorded)",
        )}]).content
    except Exception:
        return ""
    note = (said or "").strip()
    if not note:
        return ""
    if bad := leaks(note, task, world):
        return ""
    return note


_STOP = frozenset("a an and are as at be been but by can do does for from get had has have "
                  "he her his i if in is it its me my not of on or our out she so that the "
                  "their them then there they this to up us was we were what when which who "
                  "will with would you your".split())


def leaks(note: str, task, world) -> str:
    """What this briefing gives away that the agent was supposed to find.

    Three things, and each one was a real briefing:

    * a tool name -- "call refuel_data" is the answer, not a warning
    * an identifier or an amount off the reference. An id is found by looking;
      an amount is the writer's own choice.
    * the request, quoted back. One briefing spent its only paragraph repeating
      the person's own sentence, which the agent is about to be handed in full.

    Not every argument, though. `grant_app_permission(app_name="Messaging")`
    passes an ordinary English word, and "check the messaging app's permissions"
    is a description of the symptom rather than a leak -- the same line drawn in
    `_too_strict` between an amount nobody named and a condition the person is
    complaining about. So: numbers, and strings that name a record.

    Empty string when it is clean.
    """
    low = note.lower()
    for t in world.tools:
        if re.search(rf"(?<![\w]){re.escape(t.name.lower())}(?![\w])", low):
            return f"names the tool `{t.name}`"
    for name, args in (task.executable_solve or []):
        props = ((world.tool(name) or NO_TOOL).params.get("properties") or {})
        for k, v in (args or {}).items():
            spec = (props.get(k) or {}) if isinstance(props.get(k), dict) else {}
            numeric = isinstance(v, (int, float)) and not isinstance(v, bool)
            if not (numeric or k.endswith(("_id", "_ids")) or spec.get("type") in ("number", "integer")):
                continue
            v = str(v).strip()
            if len(v) < 3:
                continue
            if re.search(rf"(?<![\w.]){re.escape(v.lower())}(?![\w.])", low):
                return f"gives away {v!r} from the reference"
    goal = [w for w in re.findall(r"[a-z']+", (task.goal or "").lower()) if w not in _STOP]
    said = re.findall(r"[a-z']+", low)
    for i in range(len(goal) - 5):
        if all(w in said for w in goal[i:i + 6]):
            return "quotes the request back: " + " ".join(goal[i:i + 6])
    return ""
