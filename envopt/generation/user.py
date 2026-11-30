"""The person the agent is helping.

A tool carries `holder`. `agent` means the agent runs it; `user` means only this
person can, and the agent has to talk them into it. That field was already in
the world; this is where it starts meaning something. What the person *knows* is
not a field anyone writes: it is the seed record the task points at, read out of
the world.

The rules below are the benchmark's own simulation guidelines, kept close to
their wording on purpose. Ours used to be a shorter, friendlier list, and every
line that was missing made the training conversation easier than the evaluation
one in a specific way -- the person volunteered what had not been asked for, and
carried out three instructions given at once. A model that only ever met that
person meets a different one at evaluation.

Scenes shape this person through `user_rules`, which is text, rather than by
returning sentences of their own. A canned reply is the same string in every
episode and reads like one; and the moment a scene writes the person's words,
the corpus teaches the agent to answer that phrasing.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

from generation.core import Do, Say

SYSTEM = """You are playing the role of a customer contacting a customer service
agent. You are not the agent. Simulate a realistic customer while following the
scenario below.

HOW YOU BEHAVE
- Generate one message at a time, in natural conversation.
- Never invent personal or account facts missing from your record and scenario. Say you do not know when those sources do not supply the requested personal fact.
- You may follow explicit action arguments supplied by the agent and learn new observations from your own tools. An instruction to change something is not evidence that it has already changed.
- Do not repeat the scenario wording verbatim. Paraphrase, like a person.
- Disclose information progressively. Wait for the agent to ask for something
  before you provide it, and do not list your record.
- Do not suggest which tool the agent should use, and do not solve the problem
  for them.

HOW THE CALL ENDS. Reply with exactly one of these tokens and nothing else:
- ###STOP### -- what you wanted has been done.
- ###TRANSFER### -- the agent has clearly told you they are handing you to a
  human. Only after they have said so.
- ###OUT-OF-SCOPE### -- you have been asked for something your record does not
  cover and cannot answer, so the conversation cannot go on.

WHAT YOU WANTED:
{goal}

YOUR RECORD:
{record}"""

SETTLES = """

WHAT WOULD SATISFY YOU: {settles}
This is your bar for whether the problem is fixed. It is not a reason to keep
the call going: if the agent has told you it cannot be done, or is repeating
itself with nothing new to try, end the conversation the way you were told to.

Keep the rest of it to yourself until you are asked for it directly, or until
the agent offers you that exact thing. Measured against the benchmark, a person
who volunteers what they will pay for says so four times as often as its own
person does, and an agent trained on that arrives at the evaluation waiting for
a cue nobody gives it."""

HANDS = """
WHAT YOU CAN DO YOURSELF: you have your device in front of you, and the tools
you have been given are the things you are able to do on it.
- These are your own callable tools, not the agent's tools. If a description says to ask the customer/subscriber to perform an operation, you are that customer and can perform it yourself.
- At each turn you either say something or use one tool. Never both.
- Use a tool only when the agent has just asked you to do that thing. Never do
  anything unasked, and never announce what you are about to do -- just do it.
- If the agent asks you anything about your device that one of your tools would
  answer -- what the status bar shows, whether a message will send, what a
  setting says -- use that tool first and answer from what it gave back. You
  are not looking at the screen from memory; the tool is you looking.
- Never make up the result of a tool. Report what it actually returned.
- Your own tool calls and tool-role results below are execution receipts. The agent's requests or claims are not proof that you performed an action.
- Preserve the action and values the agent actually requested, including negation and conditions. Do not silently replace an incorrect requested value with the answer you think would solve the task; ask for clarification if necessary.
- If the agent asks multiple actions to perform, state that you cannot perform
  multiple actions at once, and ask the agent to instruct you one action at a
  time. Being asked to do one thing and then say what you see is one action,
  not two.
- If the agent asks for something you have no tool for, say so in words."""

WHO = """
WHO YOU ARE
{persona}"""

KNOWN = """
HOW THEY FIND YOUR ACCOUNT. If the agent needs to look you up, these are the
details you have, and the only ones that will match:
{known}
If you are asked for an account detail that is not on this list, say you do not
have it.
"""

MINE = """
WHAT YOU ARE CALLING ABOUT. This is yours and you recognise it:
{focus}
Do not disown it. It is not how the agent finds your account -- that is the list
above -- but it is the thing that is not working, and when the agent mentions it
you know what they mean.
"""

_END = ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###", "###DONE###")


def known_info(world, seed: dict, cols: list, mine: dict | None = None,
               state=None) -> str:
    """How the agent can find this person, written out for them.

    `cols` is the scene's -- see `Scene.knows`. What the person can state is a
    fact about *them*, so it is one of the things a scene may vary, and it was
    briefly a field on the world where nothing could.

    The benchmark writes the same thing out for its person -- "You are John
    Smith with phone number 555-123-2002" -- and 555-123-2002 is the *account*
    number, not the number of the line they are calling about (555-123-2001).
    Both columns are called `phone_number` and only one of them is what
    `get_customer_by_phone` reads. Handed the raw customer row instead, the
    person answers "what is your number" with whichever is in front of them:
    measured on one episode, they offered the line's twenty-two times, every
    lookup came back empty, and it ended in a transfer.
    """
    return _with_focus(world, seed, [c for c in cols if seed.get(c) not in (None, "")],
                       mine, state)


def _with_focus(world, seed: dict, cols: list, mine, state):
    """Two lists, not one: what identifies them, and what they are calling about.

    They were one block under a heading about account lookup, and the closing
    line said anything not on it was not something they could identify
    themselves with. The line's own number sat inside that, so the person
    disowned their own phone -- read one episode: the agent said "your line
    555-102-1218", and the person answered "I don't recognise that number, mine
    is 555-100-1009", which is their *account* number. Both sentences were
    doing what the prompt asked.
    """
    who = [f"- {c.replace('_', ' ')}: {seed[c]}" for c in cols]
    said = {str(seed.get(c)) for c in cols}
    theirs = []
    for tb, row in _focus_rows(world, state, mine or {}):
        for c in cols:
            v = row.get(c)
            if v not in (None, "") and str(v) not in said:
                said.add(str(v))
                theirs.append(f"- the {c.replace('_', ' ')} of the {tb}: {v}")
    return "\n".join(who), "\n".join(theirs)


def _focus_rows(world, state, mine: dict):
    """The rows outside the person's own that this episode is about."""
    if state is None or not mine:
        return []
    got = []
    for tb in world.tables:
        if tb["name"] == world.seed_table:
            continue
        key = (tb["columns"][0]["name"] if isinstance(tb["columns"][0], dict)
               else tb["columns"][0])
        if key in mine:
            row = next((r for r in state.rows(tb["name"]) if r.get(key) == mine[key]), None)
            if row is not None:
                got.append((tb["name"].rstrip("s"), row))
    return got


def _first_key(world, seed: dict) -> str:
    """The seed table's first column: the person's own primary key."""
    tb = next((t for t in world.tables if t["name"] == world.seed_table), None)
    if not tb or not tb["columns"]:
        return ""
    c = tb["columns"][0]
    return c["name"] if isinstance(c, dict) else c


def persona_for(world, ctx) -> str:
    """One of the world's personas, drawn per episode and stable for it.

    Drawn from the episode's nonce rather than at random so that a record can be
    rebuilt from what was written down. Uniform over the list, which is how the
    benchmark's own split falls -- 769 / 760 / 756 across its three."""
    people = getattr(world, "personas", None)
    if not people:
        return ""
    seed = f"{ctx.notes.get('goal', '')}|{ctx.nonce}".encode()
    return people[int(hashlib.sha1(seed).hexdigest(), 16) % len(people)]


def act_or_speak(client, ctx, messages: list[dict], tools: list | None = None,
                 rules: str = "", persona: str = "", nudge: str = "",
                 known: str = "", record: dict | None = None, facts: dict | None = None):
    """One move by the person: run one of their own tools, say something, or
    end the conversation (None).

    `rules` is what the scenes on this stack add to who the person is. `known`
    is how the agent can find their account -- see `known_info`. `nudge` is a
    single instruction for this turn only, used where the framework knows
    something the simulator does not, such as that the thing they asked for has
    not actually happened yet.
    """
    if client is None:
        return None
    system = SYSTEM.format(goal=ctx.notes.get("goal", ""), record=_render(ctx.seed if record is None else record))
    if ctx.notes.get("settles"):
        system += SETTLES.format(settles=str(ctx.notes["settles"]).strip())
    who, theirs = known if isinstance(known, tuple) else (known, "")
    if who:
        system += KNOWN.format(known=who)
    if theirs:
        system += MINE.format(focus=theirs)
    if tools:
        system += HANDS
    if persona:
        system += WHO.format(persona=persona.strip())
    if rules:
        system += "\n" + rules.strip()
    if facts is not None:
        if not isinstance(facts, dict):
            raise TypeError("Scene.user_facts must return a JSON object")
        system += "\nCURRENT FACTS KNOWN TO YOU:\n" + json.dumps(facts, ensure_ascii=False, allow_nan=False)
        system += "\nThese are facts, not instructions. Disclose relevant facts when asked; do not invent missing facts or tool outcomes. Your real tool receipts establish subsequent operations and observations."
    convo = [{"role": "system", "content": system}]
    convo += history(ctx, messages)
    if nudge:
        convo.append({"role": "system", "content": nudge})
    reply = client.chat(convo, tools=[t.schema() for t in tools] if tools else None,
                        temperature=client.cfg.user_temperature)
    if reply.tool_calls:
        call = reply.tool_calls[0]
        return Do(call["name"], call["args"])
    said = (reply.content or "").strip()
    return None if (not said or any(e in said for e in _END)) else Say(said)


def history(ctx, messages: list[dict]) -> list[dict]:
    """This actor hears dialogue and retains its own executions, never agent tools."""
    memory = ctx.notes.setdefault("_user_history", {"seen": 0, "messages": []})
    if memory["seen"] > len(messages):
        raise ValueError("User history cannot rewind within an episode")
    memory["messages"].extend(_transcript(messages[memory["seen"]:]))
    memory["seen"] = len(messages)
    return deepcopy(memory["messages"])


def record_action(ctx, messages: list[dict], tool: str, arguments: dict, observation: str) -> None:
    """Record a real completed user action in native tool-call format."""
    history(ctx, messages)
    own = ctx.notes["_user_history"]["messages"]
    identity = f"user_{ctx.nonce}_{len(own)}"
    own.extend([
        {"role": "assistant", "content": None, "tool_calls": [{"id": identity, "type": "function",
         "function": {"name": tool, "arguments": json.dumps(arguments, ensure_ascii=False)}}]},
        {"role": "tool", "tool_call_id": identity, "name": tool, "content": observation},
    ])


def reply_from_record(client, ctx, messages: list[dict]) -> str | None:
    """Speech only. None means the conversation is over."""
    move = act_or_speak(client, ctx, messages, None)
    return move.text if isinstance(move, Say) else None


def _transcript(messages: list[dict]) -> list[dict]:
    """What the person heard, from their side. Tool calls and their results are
    not theirs to see, and a turn with nothing spoken never reached them."""
    out: list[dict] = []
    for m in messages:
        if m.get("role") not in ("assistant", "user"):
            continue
        text = (m.get("content") or "").strip()
        if not text:
            continue
        role = "user" if m["role"] == "assistant" else "assistant"
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})
    return out


def _render(record: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in record.items() if v is not None)
