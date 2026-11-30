"""The deliverable is an answer, not a change.

Every scene before this one is scored on the world: which rows moved, which
calls happened. A large part of what these domains actually ask for is scored
on neither. "What is my fee going to be", "which of my orders has not shipped",
"how much of the allowance have I used" -- the correct episode ends with the
database untouched and the whole result sitting in the agent's last message.

Against a state-only verdict those tasks cannot be posed at all: the right
outcome and doing nothing are the same row. So they were never produced, never
trained, and the domain that is mostly this shape is the one our data has never
moved. This scene is that axis, and `Scene.spoken` is where it is judged.

The demand is a value, not a rubric. The scene names one fact and asks whether
the agent stated it; how well it was phrased is not something to guess at, and
guessing would make the verdict an opinion instead of a test.
"""
from generation.scene import Scene

# A value has to be worth asking for and worth matching on. Flags and tiny
# integers are neither -- "1" appears in half the rendered rows in these worlds,
# so an agent that never looked would pass by accident.
def _worth(v) -> bool:
    if isinstance(v, (dict, list)):     # a json column is a structure, not an answer
        return False
    s = str(v).strip()
    # Long free text is not an answer either, and one of these worlds keeps a
    # `summary` column holding the benchmark's own description of the task --
    # asking an agent to recite that is not a lookup, it is a leak.
    if len(s) < 4 or len(s) > 40 or s[:1] in "{[" or s.lower() in {"none", "null"}:
        return False
    return not (s.isdigit() and len(s) < 4)


def _norm(s: str) -> str:
    """Match on the value, not on its punctuation. A price rendered 127.5 in the
    table and written $127.50 in a sentence is the same answer, and an episode
    that fails on the dollar sign is testing formatting."""
    return "".join(c for c in str(s).lower() if c.isalnum())


def _cols(t) -> set:
    return {c["name"] if isinstance(c, dict) else c for c in (t.get("columns") or [])}


class MustReport(Scene):
    WHY = "the episode's deliverable is a fact the agent had to look up and then state"
    GROUNDING = ("The benchmark scores its three domains on different things: telecom on "
                 "environment assertions and actions, retail on the database plus natural-"
                 "language assertions, and airline entirely on what the agent communicated. "
                 "Our verdict has only ever read the database, which is closest to telecom "
                 "and has no counterpart at all for airline -- the domain that has stayed "
                 "inside the noise band through every cut we have trained. A task whose "
                 "answer is spoken cannot even be expressed without this.")
    # Rides any task rather than replacing it. A task is anchored on a tool that
    # writes -- that is what makes a final-state verdict possible at all -- so a
    # scene that demanded a read-only anchor would have no anchors to take, in any
    # of these worlds. Riding is also the truer shape: the benchmark's episodes
    # are a person who wants something done *and* wants to be told something, and
    # what was missing from our data was never the doing.
    TOOLS = None

    @classmethod
    def fits(cls, world) -> bool:
        """Needs a table other than the seed table that references the seed key --
        that is what makes the answer a lookup rather than a re-reading of what
        identification already returned."""
        return any(t["name"] != world.seed_table and world.seed_key in _cols(t)
                   for t in world.tables)

    def _pick(self, state, ctx):
        """One fact about this person, in a table their id points into.

        Findable by construction: the row is reached from the seed key, and
        establishing who is asking is already in `REQUIRES` for every world here.
        So a route that satisfies the rest of the verdict has this value in front
        of it. What the agent has to do is notice it was asked for and say it.
        """
        key = self.world.seed_key
        who = (ctx.seed or {}).get(key)
        if not who:
            return None
        rng = ctx.rng                   # one stream: `ctx.rng` hands back a fresh one
        for tb in sorted(t["name"] for t in self.world.tables
                         if t["name"] != self.world.seed_table and key in _cols(t)):
            rows = [r for r in state.rows(tb) if str(r.get(key)) == str(who)]
            if not rows:
                continue
            row = rows[rng.randrange(len(rows))]
            # An answer already spelled out by the identifier is not an answer.
            # `payment_methods.type` is 'credit_card' on a row whose id reads
            # credit_card_1021, so an agent that quoted the id back would pass a
            # question it never looked up -- and it did, on the first trial.
            ids = _norm(" ".join(str(v) for c, v in row.items()
                                 if c == key or c.endswith("_id")))
            cols = sorted(c for c, v in row.items()
                          if c != key and c not in (self.world.hidden or [])
                          and not c.endswith("_id") and _worth(v)
                          and _norm(v) not in ids)
            if cols:
                c = cols[rng.randrange(len(cols))]
                return {"table": tb, "column": c, "value": str(row[c]), "row": who}
        return None

    def setup(self, state, ctx):
        self.inner.setup(state, ctx)
        got = self._pick(state, ctx)
        if got:
            ctx.mine(self).update(got)
            self.fire(ctx, f"{got['table']}.{got['column']}")

    def contributes(self, state, ctx) -> str:
        """Names the question, never the answer.

        The task writer is shown which fact the person wants; if it were shown
        the value, the value would land in the goal and the agent would read the
        answer out of its own brief. That is the whole difference between a task
        about looking something up and a task about copying.
        """
        mine = ctx.mine(self)
        if not mine.get("column"):
            return ""
        return ("THIS PERSON ALSO WANTS TO BE TOLD SOMETHING, NOT ONLY HAVE SOMETHING DONE.\n"
                f"  they want to know: {mine['column'].replace('_', ' ')} "
                f"(from {mine['table']}, for their own record)\n"
                "Add that question to the goal in the person's own words, as a SECOND "
                "thing they want. It does not replace the task: the goal must still ask "
                "for the change your solve makes, and the solve must still change the "
                "world -- a task that is only a question has nothing for `check` to test "
                "and is rejected. Do NOT put the answer anywhere -- not in the goal and "
                "not in the check. Whether it was answered is tested separately, on what "
                "the agent said; your `check` covers only what the world was asked to do.")


    def spoken(self, said: str, ctx=None) -> bool:
        if ctx is None or ctx.notes.get("reference"):
            return True
        mine = ctx.mine(self)
        val = mine.get("value")
        if not val:
            return True
        # If the value ended up in the request itself the scene tested nothing,
        # so it must not be the reason an otherwise good episode is thrown away.
        # It also must not be counted as one: `shows` reads this back, and pack
        # drops the record. A signal that is recorded and not enforced reads, in
        # the training file, exactly like one that was.
        if _norm(val) in _norm(ctx.notes.get("goal") or ""):
            self.fire(ctx, "void")
            return True
        if _norm(val) not in _norm(said):
            return False
        self.fire(ctx, "answered")
        return self.inner.spoken(said, ctx) if self.inner is not None else True

    def user_turn(self, state, messages, ctx):
        """The person asks again if they were never told.

        Without this the scene is a trap rather than a situation: a real person
        who asked a question and got a summary of actions repeats the question,
        and an agent that then answers has done the task. Silently failing the
        episode instead trains nothing and just narrows the band.
        """
        move = self.inner.user_turn(state, messages, ctx)
        mine = ctx.mine(self)
        said = "\n".join(str(m.get("content") or "") for m in messages
                         if m.get("role") == "assistant")
        if mine.get("value") and not self.spoken(said, ctx) and not mine.get("asked"):
            mine["asked"] = True
            self.fire(ctx, "asked-again")
            return self.voice(state, messages, ctx,
                              "The agent has not actually told you the "
                              f"{mine['column'].replace('_', ' ')} you asked about. "
                              "Do not end the conversation. Ask them for it again, in "
                              "your own words and in character.")
        return move

    def shows(self, trace) -> bool:
        """A fact the agent had to look up, and then actually stated.

        Both halves are load-bearing. An episode where the answer was already in
        the request tested nothing and is marked `void` at verdict time; an
        episode with no successful call is about guessing. Neither is data about
        answering, and `pack` drops records whose scene says it did not happen.
        """
        return (trace.fired or {}).get("must_report") == "answered" \
            and any(c.get("ok") for c in trace.calls)
