"""The final adapter for environment state, tools, observations and interaction.

A Scene instantiates concrete goal data and provides the reusable Task verifier.
Historical process hooks remain for old tasks; new tasks have one explicit
bool/Score verdict, not an extra implicit success condition per wrapper.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import threading
from pathlib import Path

from dataclasses import replace

from generation.core import Ctx, Do, Move, Result, Say, Tool
from generation.scoring import Score
from generation.world import State, World


_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_OPENING_FLOOR = 25


class Scene:
    """Every method forwards to the inner scene. Override nothing and the
    behaviour is identical to the inner one.

    A scene also makes three claims, and the pipeline holds it to all three.
    Without them a scene is an intention: it says in prose what it trains, gets
    bolted onto whatever task happens to be drawn, and nothing ever checks that
    the data came out any different. That is not hypothetical -- one scene built
    to force device-side work produced forty-three records, every one of them
    anchored on a tool the agent could run alone.

    `GROUNDING` says what outside evidence justifies the scene at all: a task
    type the benchmark has, a failure mode somebody measured, a line of the
    domain's policy. A scene without one does not load.

    `TOOLS` says which tasks it may be attached to. The anchor is drawn from
    tools this returns true for, so a scene for a capability cannot end up
    riding a task that never needs it.

    `FORBIDS` says which calls must not appear. Acceptance is otherwise entirely
    about final state, and a demand that lives in the route rather than the
    destination -- do not do the thing policy forbids -- is invisible to it.

    Together they make refusal a task the framework can express at all. Half of
    the benchmark's airline tasks are the agent declining something: the right
    outcome leaves the database exactly as it was, so a final-state verdict
    cannot tell it from doing nothing. As a conjunction it can -- the domain's
    own identifying lookup has not happened at the start either, so the verdict
    is false before the episode and true only if the agent looked and then
    declined.
    """

    WHY = ""            # what the data should look like. one countable sentence
    GROUNDING = ""      # the outside evidence. required: no grounding, no load
    TOOLS = None        # Tool -> bool. which anchors this scene may be built on
    FORBIDS: tuple = ()    # calls that must not
    INSISTS: tuple = ()
    DENIES = False         # the task is to decline the change, not to make it
    DIAGNOSTIC = False     # the person states a symptom; the cause is to be found
    name = ""

    def __init__(self, inner: "Scene"):
        self.inner = inner
        self.world: World = inner.world

    def setup(self, state: State, ctx: Ctx) -> None:
        """Once, at the start of an episode."""
        self.inner.setup(state, ctx)

    def catalog(self, ctx: Ctx = None) -> list[Tool]:
        """All capabilities this Scene can provide, before current visibility filtering."""
        return self.inner.catalog(ctx) if self.inner is not None else list(self.world.tools)

    def tool(self, name: str, ctx: Ctx = None) -> Tool | None:
        return next((tool for tool in self.catalog(ctx) if tool.name == name), None)

    def available(self, tool: Tool, ctx: Ctx) -> bool:
        """A Scene may restrict a capability using actual episode state."""
        return self.inner.available(tool, ctx) if self.inner is not None else True

    def _visible(self, ctx: Ctx, actor: str) -> list[Tool]:
        catalog = self.catalog(ctx)
        if self.inner is None:
            return [t for t in catalog if t.holder == actor and self.available(t, ctx)]
        previous = {t.name: t for t in self.inner.catalog(ctx)}
        offered = self.inner.tools(ctx) if actor == "agent" else self.inner.user_tools(ctx)
        names = {t.name for t in offered}
        return [t for t in catalog if t.holder == actor and self.available(t, ctx)
                and (t.name in names or t.name not in previous or previous[t.name].holder != actor)]

    def tools(self, ctx: Ctx) -> list[Tool]:
        """Which tools the agent can see this turn."""
        return self._visible(ctx, "agent")

    def user_tools(self, ctx: Ctx) -> list[Tool]:
        return self._visible(ctx, "user")

    def execute(self, state: State, name: str, args: dict, ctx: Ctx, *, actor="agent") -> Result:
        """The single actor-facing entry point used by checks and real policy rollouts."""
        import jsonschema
        ctx.notes["_environment"] = self
        ctx.notes["_by"] = actor
        offered = self.tools(ctx) if actor == "agent" else self.user_tools(ctx)
        if name not in {t.name for t in offered}:
            return Result(ok=False, error=f"Tool '{name}' is not available to {actor} in this state.")
        capability = next(t for t in offered if t.name == name)
        try:
            jsonschema.validate(args, capability.argument_schema())
        except jsonschema.ValidationError as exc:
            return Result(ok=False, error="Invalid tool arguments: " + exc.message)
        return self.call(state, name, args, ctx)

    def call(self, state: State, tool: str, args: dict, ctx: Ctx) -> Result:
        """Wrap, reject, rewrite, or delegate an actual call. No reference privilege is granted by the current validity protocol."""
        return self.inner.call(state, tool, args, ctx)

    def user_turn(self, state: State, messages: list[dict], ctx: Ctx) -> Move | None:
        """None or Done ends the episode; Say replies and Do runs a user action."""
        return self.inner.user_turn(state, messages, ctx)

    def observe(self, tool: str, result: Result, ctx: Ctx, *, actor: str) -> str:
        """Actor-facing output. Hide fields explicitly in an adapter, never by value type."""
        if self.inner is not None:
            return self.inner.observe(tool, result, ctx, actor=actor)
        return result.render()

    def make_task(self, state: State, ctx: Ctx, client) -> dict:
        """Return goal, optional settles, and concrete data; do not change episode state.

        The Scene owns this reusable constructor and its paired check. `client`
        may select or synthesize goal data; it must never generate verifier code.
        """
        if self.inner is not None:
            return self.inner.make_task(state, ctx, client)
        raise NotImplementedError("A business Scene must implement make_task and check")

    def check(self, data: dict, rows, trace: dict) -> bool | Score:
        """One Task verifier: bool or generation.scoring.Score, from goal data."""
        if self.inner is not None:
            return self.inner.check(data, rows, trace)
        raise NotImplementedError("A business Scene must implement make_task and check")

    def validation_cases(self, task):
        """Local environment/reward contrasts, not scripted conversational solvers.

        Return Case(name, expected, exercise); exercise receives an Episode
        fixture. These white-box checks do NOT prove agent-side solvability.
        """
        if self.inner is not None:
            return self.inner.validation_cases(task)
        raise NotImplementedError("A business Scene must provide concrete behavioral validation cases")

    def describe(self, ctx: Ctx) -> dict:
        """Generator-only description of the final adapter, not just base tool bodies."""
        import inspect
        sources, layer = {}, self
        while layer is not None:
            cls = type(layer)
            try:
                sources[cls.__module__] = inspect.getsource(inspect.getmodule(cls))
            except (OSError, TypeError):
                sources[cls.__module__] = "Source unavailable; consult the Scene's declared contract."
            layer = layer.inner
        return {"public_rules": self.brief(),
                "capabilities": [{"schema": t.schema(), "holder": t.holder,
                                  "base_implementation": t.code} for t in self.catalog(ctx)],
                "agent_tools": [t.name for t in self.tools(ctx)],
                "user_tools": [t.name for t in self.user_tools(ctx)],
                "user_rules": self.user_rules(ctx) if self.has_user else "",
                "scene_implementations": sources,
                "dispatch": "All calls enter final Scene.execute. Adapters can replace base implementations; base code alone does not describe effective behavior."}

    def user_rules(self, ctx: Ctx = None) -> str:
        """What this scene adds to who the person is. Text, joined down the stack.

        The channel a scene changes the person through. It used to be
        `user_turn` returning a sentence the scene had written, and that has two
        costs that only show up in the corpus: the same string appears in every
        episode the scene produced -- one scene's pushback line occurs in 167
        records verbatim -- and the person stops being a simulation of anybody.
        A rule goes into the simulator's own prompt, so the words come out
        different every time and stay in character with the persona.

        Override for the person's disposition. Keep `user_turn` for the cases
        where the framework knows something the simulator cannot: what is
        actually true of the database, and whether a tool really ran.
        """
        mine = (type(self).__dict__.get("USER") or "").strip()
        rest = self.inner.user_rules(ctx) if self.inner is not None else ""
        return "\n".join(x for x in (rest, mine) if x)

    def user_facts(self, state: State, ctx: Ctx) -> dict:
        """Explicit current facts legitimately known to this user, never all state.

        Use for personal preferences or directly observable facts. Hidden
        diagnoses stay behind the user's real tools. Rules describe behavior;
        this hook supplies facts from the constructed episode/goal data.
        """
        return self.inner.user_facts(state, ctx) if self.inner is not None else {}

    def knows(self, ctx: Ctx = None) -> list:
        """Which of their own columns the person can state out loud.

        A perturbation of the person, so it belongs to a scene and not to the
        world: "this one cannot remember their date of birth" and "this one has
        no reference numbers to hand" are situations to pose, and a field on
        `World` would freeze them out of the search space entirely.

        Narrows down the stack. A layer may take something away -- that is the
        interesting direction, and `describes_not_names` is the same idea
        applied to record identifiers -- but may not hand the person a
        credential the baseline did not give them.

        The baseline is `InteractiveScene.knows`, which is the domain's own
        answer; what it must not be is a guess. Derived from the identifying
        tools it produced a date of birth for telecom, because the name lookup
        queries `date_of_birth` and the policy says it is required. The
        benchmark's telecom person does not have one -- 2285 tasks out of 2285
        say only "You are John Smith with phone number 555-123-2002" -- and the
        difference is not cosmetic: 75% of the benchmark's telecom failures end
        in a transfer, and the shape of them is the agent asking for a date of
        birth, the person not having one, and the agent refusing to fall back to
        the phone number it already had. A corpus whose person always has a date
        of birth teaches the agent to ask for it.
        """
        mine = type(self).__dict__.get("KNOWS")
        rest = self.inner.knows(ctx) if self.inner is not None else []
        if mine is None:
            return rest
        return [c for c in rest if c in set(mine)] or list(mine)

    def voice(self, state: State, messages: list[dict], ctx: Ctx,
              nudge: str = "") -> Move | None:
        """The person speaks, with one extra instruction for this turn.

        For the cases where the framework knows something the simulator cannot:
        what is actually true of the database, how many times the agent has
        measured instead of acting, whether a refusal has just been given. The
        trigger is ours; the words are theirs. A scene that returns a sentence
        it wrote itself puts the same string into every episode it produces --
        one of them appeared verbatim in 167 records -- and takes the person out
        of character with whichever persona was drawn.

        The same door as an ordinary turn, deliberately. Written as its own path
        it showed the person their tools with the identifiers still in the
        signature and did not repair what came back, so a nudged turn was the
        one place where the simulator could still invent a device id -- and it
        did, on the first episode after the ordinary path was fixed.
        """
        from generation.user import act_or_speak, known_info, persona_for
        hands = self._handless(state, ctx) \
            if getattr(self, "routes_user_tools", False) else None
        move = act_or_speak(
            self.client, ctx, messages, hands,
            rules=self.user_rules(ctx), persona=persona_for(self.world, ctx),
            known=known_info(self.world, ctx.seed, self.knows(ctx),
                             self._own_ids(state, ctx) if hands is not None else None,
                             state),
            record={key: ctx.seed[key] for key in self.knows(ctx) if key in ctx.seed},
            nudge=nudge, facts=self.user_facts(state, ctx))
        return self._fill(state, move, ctx) if hands is not None else move

    def insist(self, state: State, messages: list[dict], ctx: Ctx,
               why: str = "") -> Move | None:
        """Let the conversation end only when what the person asked for is true.

        Five scenes had copied the same eight lines, each with its own small
        constant -- two pushbacks here, three there -- and that constant is the
        whole shape of the episode. Measured on 293 of our own dead telecom
        episodes, 250 ended *before* the turn budget ran out: not a timeout, the
        person accepting a fix that had not happened because they had run out of
        objections. The corpus then teaches that saying "it is fixed" three
        times ends the conversation.

        The benchmark's person does not work that way. Its `task_instructions`
        carry a criterion -- "you will consider the issue resolved only when the
        speed test returns excellent" -- and it holds out for that. Its passing
        telecom episodes run a median of 27 turns against our 22, and its
        failures run longer still.

        So the bound here is the same one the benchmark uses: the person stops
        objecting when the thing is done, and the *turn budget* is what
        guarantees the episode ends.
        """
        ctx.mine(self)["pushed"] = ctx.mine(self).setdefault("pushed", 0) + 1
        self.fire(ctx, "still-broken")
        if ctx.notes.get("_handed_off"):
            return None
        move = self.voice(state, messages, ctx,
                          why or "What you asked about is not actually fixed yet. Do not "
                                 "end the conversation. Tell the agent, in your own words "
                                 "and in character, that it is still wrong.")
        return move if move is not None else Say("That has not sorted it, I am afraid.")

    def brief(self) -> str:
        """What the agent is told: the world's rules plus whatever this scene adds."""
        return self.inner.brief()

    def told(self, task=None, hint: bool = False) -> str:
        """Public instructions for this effective Scene. Pure in Scene/Task; hidden requirements are not automatically made public and must never be used as scoring traps."""
        return self.brief().strip()


    def material(self, state: State, ctx: Ctx) -> str:
        """What this scene contributes to the brief the task is written from.

        A scene that changes the world is the only thing that knows it changed
        it. The task writer is shown the state and the drawn record; if a scene
        has broken four device settings, the writer either has to rediscover
        that from a wall of rows or -- what actually happened -- write a task
        about one of them and leave the other three as scenery. Fifteen records
        came out of a scene built to train multi-fault repair and their median
        was three tool calls, because nothing ever asked for more.

        So the scene says what it did. This is grounding that does not come from
        the world's own tables, which is the thing a single drawn row cannot
        supply: the row says who is asking, the scene says what is the matter.
        """
        rest = self.inner.material(state, ctx) if self.inner is not None else ""
        return "\n".join(x for x in (rest, self.contributes(state, ctx)) if x)

    def contributes(self, state: State, ctx: Ctx) -> str:
        """This layer's own material. Override; default is nothing."""
        return ""

    def resolved(self, state: State, ctx: Ctx = None) -> bool:
        """Optional progress predicate for interactive adapters; not automatically scored. Put requested outcome conditions in material and the Task verifier. Existing explicit acted/spoken hooks are checked by verdict."""
        return self.inner.resolved(state, ctx) if self.inner is not None else True

    def opening(self, task, ctx: Ctx = None) -> str:
        """The first thing the person says: the first sentence of what they want.

        Not the whole request. A goal is written as a complete specification --
        every record, every requirement, every constraint, in one paragraph --
        and handing that over verbatim turns a conversation into an instruction
        to follow. The agent never has to ask anything, so no record here
        teaches asking, and at evaluation time the person does not open that
        way. The simulator is already told to "disclose information
        progressively, wait for the agent to ask"; this is the same rule applied
        to the one turn the simulator does not write.

        It is not a stylistic preference and the cost of getting it wrong is
        measurable. A scene that needs the person's consent to spend money has
        the task writer put their position in the goal, so 35 of our 37 refuel
        tasks opened with "I am willing to pay for extra data" -- and the corpus
        then teaches "refuel when the person offers to pay". The benchmark's
        person opens with "my mobile data is not working properly" and mentions
        paying only when asked: 128 of its 1120 such tasks say anything about it
        up front. Trained on the first and evaluated on the second, the model
        called `refuel_data` once across 72 tasks that required it.

        The person still knows all of it -- `user.SYSTEM` carries the whole goal
        -- and answers truthfully when asked. Only the opening line is shorter.

        A one-sentence goal is left alone: truncating it makes the task
        underspecified rather than conversational, and there is then nothing to
        ask for and nothing to find.
        """
        whole = task.goal
        if not self.has_user:
            return whole
        parts = [p.strip() for p in _SENTENCE.split(whole.strip()) if p.strip()]
        if len(parts) < 2:
            return whole
        head = parts[0]
        if len(head) < _OPENING_FLOOR:
            head = " ".join(parts[:2])
            if len(parts) < 3:
                return whole
        if ctx is not None:
            ctx.notes["_withheld"] = whole[len(head):].strip()
        return head

    def acted(self, calls: list, ctx: Ctx = None) -> bool:
        """What this scene demands of what was *done*, as opposed to said or left.

        The third channel, and it exists because the benchmark scores on three
        bases and we had two. Its telecom tasks are graded on `ENV_ASSERTION`
        plus `ACTION`: the world must end right, *and* particular actions must
        have occurred -- `grant_app_permission` in 27 of its tasks,
        `toggle_airplane_mode` in 26, and in 193 of 257 cases the actor is the
        person rather than the agent. Final state cannot express that. Two
        toggles return a setting to where it started, and an action performed by
        the agent is not the same episode as one the agent talked the person
        into.

        Why not `REQUIRES`. That channel is published: `told` writes it into the
        brief, deliberately, because a contract enforced and not stated is a
        trap -- a capable agent once declined on policy alone and was failed for
        skipping a lookup nobody had asked it to make. But an ACTION-style
        demand names the repair, and naming the repair to a diagnostic scene
        hands over the answer. The benchmark does not tell its agent either.
        So the two cannot share a channel: `REQUIRES` is the contract the agent
        is owed, and this is evidence the episode is judged on.

        Unsaid, per-episode, and the scene's own: it knows what it broke.
        """
        return self.inner.acted(calls, ctx) if self.inner is not None else True

    def spoken(self, said: str, ctx: Ctx = None) -> bool:

        """Compatibility hook for publicly required communication constraints. Prefer a Task trace verifier for task-specific answers."""
        if ctx is not None and ctx.notes.get("reference"):
            return True
        return self.inner.spoken(said, ctx) if self.inner is not None else True

    def __getattr__(self, name):
        """Flags a layer declares are visible from outside the stack. Without this
        a scene composed on top of another hides what the inner one promised."""
        if name.startswith("__") or "inner" not in self.__dict__ or self.inner is None:
            raise AttributeError(name)
        return getattr(self.inner, name)

    def fire(self, ctx: Ctx, what: str = "") -> None:
        """Record that this layer actually did something this episode.

        A scene whose trigger never fires still produces records, and they carry
        its name while reading exactly like the baseline -- one scene managed
        three firings in forty-four records and nothing said so. What did not
        happen should not be counted as output."""
        ctx.notes.setdefault("_fired", {})[type(self).name or type(self).__name__] = what or True

    def admits(self, tool: Tool) -> bool:
        """Every layer must agree a task may be built on this tool. Composition
        narrows: `a+b` is the intersection of what each would allow, which is the
        only reading under which stacking two scenes cannot smuggle a task past
        either one."""
        mine = getattr(type(self), "TOOLS", None)
        if mine is not None and not mine(tool):
            return False
        return self.inner.admits(tool) if self.inner is not None else True

    @classmethod
    def fits(cls, world: World) -> bool:
        """Can this scene run in this world at all?

        `TOOLS` narrows which anchor a task may be built on; this asks the prior
        question. A scene that scrubs identifiers out of what the person says
        needs the world to offer some way of finding a record without one, and
        airline has none -- its two identifying calls both take an id, because
        the benchmark hands its agent the user's id up front. Composed there
        anyway, the scene posed thirteen tasks that a capable agent answered by
        reaching for a human, because there was nothing else it could do.

        Without this the failure is invisible: it arrives as tasks that die, and
        tasks that die are supposed to mean the student is not good enough.
        """
        return True

    def required(self, task=None) -> set:
        """The one demand that is not about the world's final state.

        Only a scene that declines has it, and only because its correct outcome
        leaves the database exactly as it was: refusing-after-checking and
        never-starting are the same final state, and the sole difference visible
        anywhere is that a lookup occurred. That is observability of success,
        not house style, which is what keeps it off every other scene.

        Unpublished, since every one of these worlds' policies already tells the
        agent to establish who it is talking to -- see `told`. A disjunction,
        not a conjunction: "establish who you are talking to" is satisfied by a
        lookup by phone *or* by name *or* by id, and demanding all three is
        unsatisfiable by construction, since a person found one way is never
        also found the others. Two worlds' refusal tasks were unpassable for
        exactly that reason and it read as the tasks being hard.
        """
        mine = set()
        if type(self).__dict__.get("DENIES") and self.world.identifies:
            mine.add(frozenset(self.world.identifies))
        return mine | (self.inner.required(task) if self.inner is not None else set())

    def forbidden(self, task=None) -> set:
        """A scene that denies forbids the very change the task is anchored on --
        which is knowable only once there is a task, hence the argument."""
        mine = set(type(self).__dict__.get("FORBIDS", ()) or ())
        if type(self).__dict__.get("DENIES") and task is not None and task.change:
            mine.add(task.change)
        return mine | (self.inner.forbidden(task) if self.inner is not None else set())

    def diagnostic(self) -> bool:
        """Is the cause the agent's to find rather than the person's to state?

        Acceptance otherwise requires that an independent reader, shown the
        request and the starting state, predicts the change the reference made.
        That is the right test for a request that names its own answer -- cancel
        this order, change that seat -- and the wrong one for a task whose whole
        premise is that the person does not know what is wrong. "It has been
        slow since Tuesday" implies nothing about a QoS profile, and it should
        not: if it did, there would be no diagnosis to train.

        This is not a relaxation. A scene that declares it also constrains the
        final state itself, through `check`, and that is a stricter guarantee
        than recovery -- the fault and the requirement both come from the scene,
        so the link between the request and the world is not the generator's to
        invent.
        """
        return bool(type(self).__dict__.get("DIAGNOSTIC")) or \
            (self.inner.diagnostic() if self.inner is not None else False)

    def denies(self) -> bool:
        return bool(type(self).__dict__.get("DENIES")) or \
            (self.inner.denies() if self.inner is not None else False)

    def verdict(self, task, state, calls, ctx=None, said: str = "") -> bool:
        """Judge the Task against final state and actual interaction, plus explicit public Scene process constraints. The optional resolved progress hook is not a second implicit task verifier. Exceptions remain visible as environment/verifier failures."""
        if task.data is not None:
            return task.bind(self).satisfied(state, ctx.notes.get("_messages", []) if ctx else [],
                                            calls, ctx.notes.setdefault("_grading", []) if ctx else None)
        made = {c["tool"] for c in calls}
        if unmet(self.required(task), made) or (self.forbidden(task) & made):
            return False
        if not self.acted(calls, ctx) or not self.spoken(said, ctx):
            return False
        return task.satisfied(state, ctx.notes.get("_messages", []) if ctx else [], calls,
                              ctx.notes.setdefault("_grading", []) if ctx else None)

    def evaluate(self, task, state, calls, ctx=None, said: str = ""):
        """Preserve legacy verdicts; new Tasks expose named fractional scores."""
        from generation.scoring import as_score
        if task.data is None:
            return as_score(self.verdict(task, state, calls, ctx, said))
        return task.bind(self).evaluate(state, ctx.notes.get("_messages", []) if ctx else [],
                                      calls, ctx.notes.setdefault("_grading", []) if ctx else None)

    def shows(self, trace) -> bool:
        """Does this finished record exhibit what the scene claims?

        Not the same question as whether the scene did something. A scene that
        blocks the escape hatch fires precisely when the agent reached for it --
        so counting firings counts the failures, and the episodes that went well
        look like the scene was absent. The claim in `WHY` is about the record;
        this is where it becomes countable.

        Default: the layer intervened at all. Override wherever the claim is
        about the outcome rather than the intervention."""
        return bool((trace.fired or {}).get(type(self).name or type(self).__name__))

    def shown(self, trace) -> dict:
        """Every layer's verdict on the finished record."""
        out = self.inner.shown(trace) if self.inner is not None else {}
        out[type(self).name or type(self).__name__] = self.shows(trace)
        return out

    def claims(self) -> list[dict]:
        """What every layer says it is for. Read by the ledger and the pilot."""
        me = [{"scene": type(self).name or type(self).__name__,
               "why": type(self).__dict__.get("WHY", ""),
               "grounding": type(self).__dict__.get("GROUNDING", "")}]
        return (self.inner.claims() if self.inner is not None else []) + me


class SoloScene(Scene):
    """No user: the agent acts directly. Sits on the world itself."""

    name = "solo"
    has_user = False

    def __init__(self, world: World, client=None):
        self.world = world
        self.client = client
        self.inner = None

    def setup(self, state, ctx):
        return None

    def admits(self, tool):
        return True

    def required(self, task=None):
        """What the world itself insists on, before any scene adds to it.

        Nothing, now, and the correction is worth stating because it stood for
        weeks. Every one of these domains' policies opens by saying to establish
        who you are speaking to, so `world.identifies` was made a demand of every
        episode in every scene. But a policy sentence is not a scoring rule, and
        the benchmark's own criteria say so plainly:

            telecom   reward_basis ENV_ASSERTION + ACTION, and of the 257
                      actions it checks, *zero* are identification
            retail    reward_basis DB + NL_ASSERTION -- ACTION is listed in the
                      criteria but is not in the basis, so it is not scored
            airline   reward_basis DB + COMMUNICATE -- same

        No domain scores identification. We did, on every episode, and it was
        the single commonest reason a correct episode was thrown away: of 190
        telecom rollouts that solved the task, 101 failed the verdict on this.
        One of them coached the person through the whole repair in two calls --
        the exact shape the benchmark's passing traces have -- and was failed
        for not having looked the customer up first.

        The rule was also never made consequential. Device tools belong to the
        person and the scene supplies the device id, so an agent can complete
        every repair without knowing who it is talking to. A demand the
        environment does not enforce and the target does not score is not a
        contract; it is a trap that measures compliance instead of capability.

        Where identification *is* load-bearing, it is not as style but as
        evidence: on a refusal task the right outcome leaves the database
        untouched, so declining-after-looking and doing-nothing are the same
        final state. That is a property of refusal, not of the world, so it now
        lives on the scenes that decline -- see `Scene.required` and DENIES.
        """
        return set()

    def forbidden(self, task=None):
        return set()

    def denies(self):
        return False

    def diagnostic(self):
        return False

    def claims(self):
        return []

    def hint(self):
        return ""

    def material(self, state, ctx):
        return ""

    def resolved(self, state, ctx=None):
        return True


    def shows(self, trace):
        return True

    def shown(self, trace):
        return {}

    def tools(self, ctx):
        return self._visible(ctx, "agent")

    def call(self, state, tool, args, ctx):
        environment = ctx.notes.get("_environment", self)
        capability = environment.tool(tool, ctx)
        if capability is None:
            return Result(ok=False, error=f"Tool '{tool}' does not exist in this Scene.")
        actor = ctx.notes.get("_by", capability.holder)
        offered = environment.tools(ctx) if actor == "agent" else environment.user_tools(ctx)
        if tool not in {t.name for t in offered}:
            return Result(ok=False, error=f"Tool '{tool}' is not available to {actor}.")
        r = self.world.call(state, capability, args)
        if r.ok and tool.startswith("transfer_to_"):
            ctx.notes["_handed_off"] = True
        return r

    def user_turn(self, state, messages, ctx):
        return None

    def brief(self):
        """What the agent is told before it starts.

        The domain's own policy document goes in whole. This is the one place
        where the shape of the data matters more than its size: a trace trained
        on a paraphrased brief teaches the model to follow a paraphrase, and the
        benchmark hands the agent this exact document."""
        return "\n\n".join(x for x in (self.world.policy, "\n".join(self.world.rules)) if x)


class InteractiveScene(SoloScene):
    """With a user: answers truthfully from the seed record, volunteers nothing,
    and does on their own device exactly what the agent asks them to.

    Whether that last part exists at all is the world's business, not a scene's:
    a world with no `holder: user` tool has a person who can only talk."""

    name = "interactive"
    has_user = True
    routes_user_tools = True

    def _theirs(self, ctx=None) -> list[Tool]:
        environment = ctx.notes.get("_environment", self) if ctx is not None else self
        return environment.user_tools(ctx)

    def knows(self, ctx: Ctx = None) -> list:
        """The baseline: the columns this world's identifying tools match on.

        Read off what they compare (`WHERE x = ?`), not their parameter list and
        not their body at large. The parameter list disagrees -- telecom's name
        lookup takes a `dob` and queries `date_of_birth` -- and the body at
        large names every column the tool pops or returns, which handed the
        person their line ids and saved payment methods as credentials.

        Minus their own primary key, wherever anything else identifies them:
        the benchmark never gives its telecom person a customer id, because
        handing one over skips the lookup the policy's first line asks for.
        Airline keeps its `user_id` -- there it is the only thing that finds
        anybody, and the benchmark gives its agent that id up front too.
        """
        seed = (ctx.seed if ctx is not None else None) or {}
        cols: list = []
        for name in getattr(self.world, "identifies", ()) or ():
            environment = ctx.notes.get("_environment", self) if ctx is not None else self
            tool = environment.tool(name, ctx)
            if tool is None:
                continue
            for c in re.findall(r"(\w+)\s*=\s*\?", tool.code or ""):
                if c not in cols and (not seed or seed.get(c) not in (None, "")):
                    cols.append(c)
        tb = next((t for t in self.world.tables if t["name"] == self.world.seed_table), None)
        if tb and tb["columns"]:
            first = tb["columns"][0]
            key = first["name"] if isinstance(first, dict) else first
            if key in cols and len(cols) > 1:
                cols.remove(key)
        return cols

    def _handless(self, state: State, ctx: Ctx) -> list[Tool]:
        """The person's tools with the identifiers taken out of the signature.

        The benchmark's are declared this way -- `check_sim_status(self)`,
        `reseat_sim_card(self)`, no arguments at all -- because a person has one
        phone and it is theirs. Ours carry a `device_id` the person has no way
        of knowing, so the simulator supplied a plausible-looking one, and the
        world answered about a stranger's handset.

        The identifier is not removed from the call, only from what the person
        is shown: `user_turn` fills it from the episode. What they are asked to
        decide is whether to do the thing, which is the only decision they
        actually have.
        """
        mine = self._own_ids(state, ctx)
        out = []
        for t in self._theirs(ctx):
            props = t.params.get("properties") or {}
            hide = {k for k in props if k.endswith(("_id", "_ids")) and k in mine}
            if not hide:
                out.append(t)
                continue
            kept = {k: v for k, v in props.items() if k not in hide}
            out.append(replace(t, params={
                **t.params, "properties": kept,
                "required": [k for k in (t.params.get("required") or []) if k not in hide]}))
        return out

    def _own_ids(self, state: State, ctx: Ctx) -> dict:
        """The identifiers of the record this conversation is about.

        A person does not know their device id; they know which of their things
        they are talking about, because the agent has been talking about it. So
        the task's focus record wins, and reachability only fills what the focus
        does not say. Without the focus a customer with two handsets could never
        do anything on either -- neither id is unique to them, so nothing was
        filled in and the simulator guessed, every time.
        """
        theirs, found = reachable(self.world, state, ctx.seed)
        ids = {c: next(iter(v)) for c, v in found.items() if len(v) == 1}
        ids.update({c: sorted(v)[0] for c, v in found.items()
                    if c.endswith(("_id", "_ids")) and c not in ids})
        focus = ctx.notes.get("focus") or {}
        ids.update({k: v for k, v in focus.items() if isinstance(v, (str, int)) and v != ""})
        for k, v in list(focus.items()):
            if not k.endswith("_id"):
                continue
            for tb in self.world.tables:
                hits = [r for r in state.rows(tb["name"]) if r.get(k) == v]
                if len(hits) != 1:
                    continue
                ids.update({c: x for c, x in hits[0].items()
                            if c.endswith("_id") and isinstance(x, (str, int)) and x != ""
                            and x in theirs})
        return ids

    def call(self, state, tool, args, ctx):
        """A person can only touch their own things.

        Their tools take an id, they do not know their ids, and when the
        framework cannot supply one -- a customer with three lines has three
        device ids, so nothing is unique and nothing gets filled -- the
        simulator writes down a plausible one and the world answers it. Read one
        episode: the person ran `check_sim_status` on a device belonging to
        somebody else, it came back PIN-locked, the agent correctly escalated a
        SIM lock that was not in this task at all, and the episode was scored as
        a failure to repair. Five of this world's thirty-one devices are
        PIN-locked, so roughly one guess in six lands on one.

        Measured over every customer, the framework has no device id to supply
        in ten cases out of thirty-two. The rest of the time the fill already
        overrides whatever was guessed, so this only ever fires where the guess
        was the only thing there.
        """
        if ctx.notes.get("_by") == "user":
            theirs, _ = reachable(self.world, state, ctx.seed)
            stray = [v for k, v in (args or {}).items()
                     if k.endswith(("_id", "_ids")) and v not in theirs]
            if stray:
                return Result(ok=False, error=(
                    f"There is no {stray[0]} here -- that is not one of mine. Ask me "
                    "which of my own things you mean and I will tell you."))
        return super().call(state, tool, args, ctx)

    def _fill(self, state: State, move, ctx: Ctx):
        """Whatever the person meant, done to one of their own records."""
        if not isinstance(move, Do):
            return move
        tool = ctx.notes.get("_environment", self).tool(move.tool, ctx)
        mine = self._own_ids(state, ctx)
        wanted = (tool.params.get("properties", {}) if tool else {})
        return Do(move.tool, {**move.args, **{k: mine[k] for k in wanted
                                           if k in mine and k.endswith(("_id", "_ids"))}})

    def user_turn(self, state, messages, ctx):
        if ctx.notes.get("_handed_off"):
            return None
        environment = ctx.notes.get("_environment", self)
        return environment.voice(state, messages, ctx)

    def brief(self):
        mine = self._theirs()
        base = super().brief()
        if not mine:
            return base
        return (base + "\n\nTHINGS ONLY THE PERSON CAN DO. You cannot run these. Ask them "
                "in plain words, wait, and read back what they report:\n"
                + "\n".join(f"- {t.name}: {t.desc}" for t in mine)).strip()


def unmet(need: set, made: set) -> set:
    """Which of a scene's demands this episode did not meet.

    A demand is a call name, or a set of names of which any one satisfies it.
    """
    return {n for n in need
            if not (n & made if isinstance(n, frozenset) else n in made)}


def spell(need: set) -> list[str]:
    """The demands, written the way they are meant to be read."""
    out = []
    for n in sorted(need, key=lambda x: sorted(x)[0] if isinstance(x, frozenset) else x):
        out.append(" or ".join(sorted(n)) if isinstance(n, frozenset) else n)
    return out


def reachable(world: World, state: State, seed: dict) -> tuple[set, dict[str, set]]:
    """Everything that belongs to one person: their ids, and every column value
    found along the way.

    A person does not know their device id -- they know they have a phone -- and
    a task about their handset has to name a row two hops away from them.
    Reachability follows *owning* references only: a column whose values are
    unique within its table points at one row belonging to this one, while a
    column that repeats (a plan id, a product id) points at something shared,
    and following a shared one walks straight out into everybody else's records.
    """
    own = _owning(world, state)
    keys = _id_values(seed, own.get(world.seed_table, set())) | {seed.get(world.seed_key)}
    keys.discard(None)
    found: dict[str, set] = {}
    for _ in range(3):                       # person -> line -> device
        grew = False
        for tb in world.tables:
            cols = own.get(tb["name"], set())
            for row in state.rows(tb["name"]):
                ids = _id_values(row, cols)
                if not (ids & keys):
                    continue
                for col, val in row.items():
                    if isinstance(val, (str, int)) and val not in (None, ""):
                        found.setdefault(col, set()).add(val)
                if ids - keys:
                    keys |= ids
                    grew = True
        if not grew:
            break
    return keys, found


def _owning(world: World, state: State) -> dict[str, set]:
    """Per table, the id columns whose values do not repeat. Those are the ones
    that point at a row belonging to this row; the repeating ones point at
    something everybody shares."""
    out = {}
    for tb in world.tables:
        rows = state.rows(tb["name"])
        cols = set()
        for c in tb["columns"]:
            name = c["name"]
            if not name.endswith(("_id", "_ids")):
                continue
            vals = [r.get(name) for r in rows if r.get(name) not in (None, "")]
            if name.endswith("_ids") or len(set(vals)) == len(vals):
                cols.add(name)
        out[tb["name"]] = cols
    return out


def _id_values(row: dict, cols: set | None = None) -> set:
    """Every id this row carries, including ones packed into a JSON list column
    such as `line_ids`."""
    out = set()
    for col, val in row.items():
        if not col.endswith(("_id", "_ids")) or (cols is not None and col not in cols):
            continue
        if isinstance(val, str) and val.startswith("["):
            try:
                val = json.loads(val)
            except json.JSONDecodeError:
                pass
        for x in (val if isinstance(val, list) else [val]):
            if isinstance(x, (str, int)) and x not in (None, ""):
                out.add(x)
    return out


_BANKS: dict = {}
_BANK_LOCK = threading.Lock()


def load_bank(root: str | Path, world: str) -> dict[str, type]:
    """One scene per file under bank/<world>/, plus bank/_common/.

    Loaded once per world and behind a lock. Reading a bank moves `sys.path`
    and drops cached helpers, which is process-global state; called from the
    worker threads that walk tasks, two worlds tore each other's imports apart
    and the walks came back as silent failures. Nothing here is expensive
    enough to be worth doing twice anyway.

    A scene that only assumes "there is a world with tools" belongs to every
    world, and copying it per directory would mean fixing bugs three times. A
    world's own directory wins on a name collision, so a domain can still
    specialise one.
    """
    key = (str(root), world)
    with _BANK_LOCK:
        if key in _BANKS:
            return _BANKS[key]
        bank = _read_bank(root, world)
        _BANKS[key] = bank
        return bank


def _read_bank(root: str | Path, world: str) -> dict[str, type]:
    bank: dict[str, type] = {}
    for d in (Path(root) / "_common", Path(root) / world):
        if not d.is_dir():
            continue
        sys.path.insert(0, str(d))
        for helper in d.glob("_*.py"):
            sys.modules.pop(helper.stem, None)
        for path in sorted(d.glob("*.py")):
            if path.stem.startswith("_"):
                continue
            spec = importlib.util.spec_from_file_location(f"bank_{d.name}_{path.stem}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for obj in vars(mod).values():
                if isinstance(obj, type) and issubclass(obj, Scene) \
                        and obj.__module__ == mod.__name__:
                    if not (obj.__dict__.get("GROUNDING") or "").strip():
                        raise ValueError(
                            f"{path}: scene {obj.__name__} has no GROUNDING. Name the "
                            f"benchmark task type, the measured failure mode or the "
                            f"line of policy this exists for -- a scene nobody can "
                            f"trace back to evidence is one nobody can argue with "
                            f"either, and three of them survived a whole round that "
                            f"way.")
                    obj.name = path.stem
                    bank[path.stem] = obj
        if sys.path and sys.path[0] == str(d):
            sys.path.pop(0)
    return bank


def build(world: World, expr: str, bank: dict, client=None) -> Scene:
    """"dual_control+flaky_write" -> FlakyWrite(DualControl(base)). Left to right
    is inner to outer, and composition does not commute: a+b and b+a are two
    different scenes that keep separate books."""
    parts = [p for p in expr.split("+") if p]
    base_name = parts[0] if parts and parts[0] in ("solo", "interactive") else "interactive"
    layers = [p for p in parts if p not in ("solo", "interactive")]
    scene: Scene = (SoloScene if base_name == "solo" else InteractiveScene)(world, client)
    for n in layers:
        if n not in bank:
            raise KeyError(f"no scene {n!r} in bank for world {world.name!r}")
        if not bank[n].fits(world):
            raise Misfit(f"{n!r} cannot run in world {world.name!r}")
        scene = bank[n](scene)
    insists, forbids = {}, {}
    walk = scene
    while walk is not None:
        cls = type(walk)
        for c in cls.__dict__.get("INSISTS", ()) or ():
            insists.setdefault(c, cls.name or cls.__name__)
        for c in cls.__dict__.get("FORBIDS", ()) or ():
            forbids.setdefault(c, cls.name or cls.__name__)
        walk = getattr(walk, "inner", None)
    if clash := set(insists) & set(forbids):
        c = sorted(clash)[0]
        raise Misfit(f"{expr!r} cannot produce anything: {insists[c]!r} needs {c!r} "
                     f"and {forbids[c]!r} forbids it")
    scene.expr = expr
    return scene


def selfcheck(world: World, scene: Scene, rounds: int = 3) -> list[str]:
    """Check effective interfaces and reproducible reset, without fault-specific rules."""
    import jsonschema
    from generation.world import _verify
    bad = []
    for index in range(rounds):
        snapshots = []
        for _ in range(2):
            state = world.reset()
            try:
                people = state.rows(world.seed_table)
                if not people:
                    return ["Seed table is empty"]
                ctx = Ctx(seed=people[index % len(people)], nonce=f"selfcheck-{index}")
                ctx.notes.update(parameters={}, _environment=scene)
                scene.setup(state, ctx)
                catalog = scene.catalog(ctx)
                names = [tool.name for tool in catalog]
                if len(set(names)) != len(names):
                    return ["Duplicate effective tool names"]
                for tool in catalog:
                    _verify(tool.code)
                    compile(tool.code, "<effective-tool>", "exec")
                    jsonschema.Draft202012Validator.check_schema({"type": "object", **tool.params})
                    if tool.holder not in ("agent", "user"):
                        return [f"Invalid holder for {tool.name}"]
                for actor, offered in (("agent", scene.tools(ctx)), ("user", scene.user_tools(ctx))):
                    if any(tool.name not in names or tool.holder != actor for tool in offered):
                        return [f"Effective catalog/visibility mismatch for {actor}"]
                snapshots.append(json.dumps({table["name"]: state.rows(table["name"]) for table in world.tables}, sort_keys=True))
            except Exception as error:
                bad.append(f"environment_defect: {type(error).__name__}: {error}")
                break
            finally:
                state.close()
        if len(snapshots) == 2 and snapshots[0] != snapshots[1]:
            bad.append("Same seed/nonce produces different initial states")
    return bad


class Misfit(ValueError):    """A scene composed onto a world it structurally cannot work in. Raised at
    build time, where it is one line, rather than discovered as a column of
    dead tasks."""
