"""One episode. The agent and the user take turns on the same state."""
from __future__ import annotations

from generation.core import Ctx, Do, Done, Say, Trace, call_record
from generation.scene import Scene
from generation.world import State

def _system(world, brief: str) -> str:
    """The episode's opening message, in the shape this environment presents.

    Not a constant here any more. What an agent is handed is a fact about the
    environment it works in, and a trace written in one shape and evaluated in
    another asks a small model to transfer across a surface it never saw."""
    return world.framed(brief)


REPORT = """You just did this on your device, and the agent did not see it:

{ran}

Tell the agent what happened, in your own words, grounded on what came back
above. Never anything it does not say."""

USER_RUNS = 4


def _as_seen(r) -> str:
    """Historical helper: preserve numeric, boolean and nested tool observations."""
    return r.render()


def rollout(scene: Scene, task, client, cfg, hint: str | bool = False, *, capture_state: bool = False) -> Trace:
    """`hint` gives the agent the scene's own account of what is hard here.

    `True` uses the scene's own sentence, which is the same for every task it
    produces. A string is a briefing written for this task in particular --
    see hint.py, and prefer it: the generic sentence was measured at 1 in 17 on
    multi-fault tasks, where the student was reaching six calls and then giving
    up, short of knowing where to look rather than short of ability.

    Either way what it adds is procedural -- never a value and never a call
    sequence -- so the record and the argument still have to be found by calling
    tools, and a trace produced under it contains the same discovery work as one
    produced without. The base model still chooses every call.

    Written down, the episode carries the un-hinted brief: `told` is a pure
    function of the scene and the task, so the brief the agent would have seen
    is rebuilt rather than edited out. Training on the hinted text would teach
    the model to expect a hint it will never get.
    """
    state: State = scene.world.reset()
    ctx = Ctx.for_task(task)
    ctx.notes["_environment"] = scene
    scene.setup(state, ctx)
    initial = state.snapshot() if capture_state else None
    if task.data is not None:
        from generation.propose import state_fingerprint
        if task.initial_state_hash != state_fingerprint(scene.world, state):
            state.close()
            raise ValueError("Environment reset differs from the Task's constructed initial state")

    brief = scene.told(task, hint=hint)
    if isinstance(hint, str) and hint.strip():
        brief = (brief + "\n\n" + hint.strip()).strip()
    messages = [{"role": "system", "content": _system(scene.world, brief)},
                {"role": "user", "content": scene.opening(task, ctx)}]
    ctx.notes["_messages"] = messages
    calls: list[dict] = []
    seen: dict = {}                     # every schema offered, in the order first offered

    error = None
    for turn in range(cfg.max_turns):
        ctx.turn = turn
        phase = "environment"
        try:
            schemas = [t.schema() for t in scene.tools(ctx)]
            for s in schemas:
                seen.setdefault(s["function"]["name"], s)
            phase = "provider"
            reply = client.chat(messages, tools=schemas)
            if reply is None and getattr(client, "contract_policy", False):
                ctx.notes["_contract_stopped"] = True
                break
            phase = "environment"

            if reply.tool_calls:
                messages.append(reply.raw)
                ctx.notes["_by"] = "agent"
                for c in reply.tool_calls:
                    r = scene.execute(state, c["name"], c["args"], ctx, actor="agent")
                    messages.append({"role": "tool", "tool_call_id": c["id"],
                                     "name": c["name"], "content": scene.observe(c["name"], r, ctx, actor="agent")})
                    calls.append(call_record(c["name"], c["args"], r.ok, r.error, "agent", result=r.value))
                if _stuck(calls):
                    break
                continue

            messages.append(reply.raw)
            move = scene.user_turn(state, messages, ctx)
            if move is None or isinstance(move, Done):
                break
            if isinstance(move, Do):
                ctx.notes["_by"] = "user"
                ran = []
                while isinstance(move, Do) and len(ran) < USER_RUNS:
                    visible_args = dict(move.args)
                    if getattr(scene, "routes_user_tools", False):
                        public = next((tool for tool in scene._handless(state, ctx) if tool.name == move.tool), None)
                        actual = scene.tool(move.tool, ctx)
                        if public is not None and actual is not None:
                            hidden = set(actual.params.get("properties", {})) - set(public.params.get("properties", {}))
                            visible_args = {key: value for key, value in visible_args.items() if key not in hidden}
                    r = scene.execute(state, move.tool, move.args, ctx, actor="user")
                    calls.append(call_record(move.tool, move.args, r.ok, r.error, "user", result=r.value))
                    observation = scene.observe(move.tool, r, ctx, actor="user")
                    from generation.user import record_action
                    record_action(ctx, messages, move.tool, visible_args, observation)
                    ran.append(f"{move.tool}: {observation}")
                    move = scene.voice(state, messages, ctx,
                                       nudge=REPORT.format(ran="\n".join(ran)))
                if move is None or isinstance(move, Done):
                    ctx.notes["_user_ended_after_tool"] = True
                    break
                if isinstance(move, Do):
                    error = "interaction_budget_exhausted: user tools did not yield a reply or termination"
                    break
                if isinstance(move, Say):
                    messages.append({"role": "user", "content": move.text})
                if _stuck(calls):
                    break
            elif isinstance(move, Say):
                messages.append({"role": "user", "content": move.text})
        except Exception as exc:
            kind = "provider_error" if phase == "provider" or "LLM call failed" in str(exc) else "environment_defect"
            error = f"{kind}: {type(exc).__name__}: {exc}"
            break

    said = "\n".join(str(m.get("content") or "") for m in messages
                     if m.get("role") == "assistant")
    passed, reward, scoring = False, 0.0, {}
    if error is None:
        try:
            score = scene.evaluate(task, state, calls, ctx, said)
            passed, reward, scoring = score.passed, score.reward, score.written()
        except Exception as exc:
            error = f"verdict_broken: {type(exc).__name__}: {exc}"
    changes = {}
    if capture_state:
        from collections import Counter
        import json
        final = state.snapshot()
        for table in sorted(set(initial) | set(final)):
            before = Counter(json.dumps(row, sort_keys=True) for row in initial.get(table, []))
            after = Counter(json.dumps(row, sort_keys=True) for row in final.get(table, []))
            if before != after or (table in initial) != (table in final):
                changes[table] = {"before": [json.loads(row) for row in (before - after).elements()],
                                  "after": [json.loads(row) for row in (after - before).elements()]}
    state.close()
    user_history = []
    if "_user_history" in ctx.notes:
        from generation.user import history
        user_history = history(ctx, messages)
    if hint:
        messages[0]["content"] = _system(scene.world, scene.told(task, hint=False))
    return Trace(messages=messages, calls=calls, passed=passed, reward=reward, error=error,
                 tools=list(seen.values()), fired=dict(ctx.notes.get("_fired") or {}),
                 meta={"parameters": task.parameters, "nonce": task.nonce,
                       "grading": ctx.notes.get("_grading", []), "scoring": scoring, "user_messages": user_history,
                       "user_ended_after_tool": bool(ctx.notes.get("_user_ended_after_tool")),
                       **({"state_changes": changes, "contract_stopped": bool(ctx.notes.get("_contract_stopped"))} if capture_state else {})},
                 world=scene.world.tag, scene=getattr(scene, "expr", scene.name),
                 task_id=task.id, seed_id=str(task.seed.get(scene.world.seed_key, "")))


_STUCK = 4


def _stuck(calls: list) -> bool:
    """The same call, with the same arguments, over and over.

    Neither side gets anywhere from here and every further turn is a paid
    request. Measured on one production episode: the student called
    `get_customer_by_phone` with the same number fifteen times in a row while
    the person answered "yeah, that's my number" to each, and a second episode
    ran thirty turns of the person re-running one diagnostic that could not
    succeed. Nothing in either trace after the second repeat is worth training
    on, and the verdict was decided long before the turn budget ran out.
    """
    if len(calls) < _STUCK:
        return False
    import json
    last = [(c["tool"], json.dumps(c.get("args"), sort_keys=True, default=str))
            for c in calls[-_STUCK:]]
    return len(set(last)) == 1
