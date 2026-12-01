"""Task construction checks, independent of any model's ability to solve it."""
from __future__ import annotations

import json
from generation.core import Ctx
from generation.propose import state_fingerprint


def accept(world, scene, task, cfg, client=None, *, evidence_dir=None):
    """Check an instance and bound verifier, never run a teacher solver.

    Every instance executes local Scene/reward contrasts. These white-box
    checks are not evidence of agent-side solvability; real probes follow.
    """
    state = world.reset()
    ctx = Ctx.for_task(task)
    ctx.notes["_environment"] = scene
    try:
        if not isinstance(task.data, dict) or task.source:
            return "task_defect: new tasks require goal data and a Scene-owned verifier"
        json.dumps(task.written(), allow_nan=False)
        scene.setup(state, ctx)
        if not task.initial_state_hash or task.initial_state_hash != state_fingerprint(world, state):
            return "environment_defect: task replay differs from its constructed initial state"
        catalog = scene.catalog(ctx)
        if len({tool.name for tool in catalog}) != len(catalog):
            return "environment_defect: duplicate effective tool names"
        for actor in ("agent", "user"):
            tools = scene.tools(ctx) if actor == "agent" else scene.user_tools(ctx)
            if any(tool.holder != actor or tool.name not in {t.name for t in catalog} for tool in tools):
                return "environment_defect: catalog and actor visibility disagree"
        if not scene.has_user and task.settles:
            return "task_defect: solo task has private user requirements"
        opening = scene.opening(task, ctx)
        if not isinstance(opening, str) or not opening.strip():
            return "task_defect: no concrete opening request"
        before = state.snapshot()
        initial_messages = [{"role": "system", "content": world.framed(scene.told(task, hint=False))},
                            {"role": "user", "content": opening}]
        task.bind(scene).check(state, {"messages": initial_messages, "calls": [], "answer": "", "grading": []})
        if before != state.snapshot():
            return "environment_defect: verifier changed environment state"
    except Exception as error:
        kind = "accept_failed" if "LLM call failed" in str(error) else "check_broken"
        return f"{kind}: {type(error).__name__}: {error}"
    finally:
        state.close()
    from generation.contracts import validate
    if evidence_dir is None:
        from generation.paths import round_dir
        evidence_dir = round_dir() / 'contracts'
    report = validate(scene, task, cfg, evidence_dir / task.id)
    if report['verified']:
        return 'ok'
    prefix = {'defect': 'reward_defect', 'uncertain': 'contract_unverified',
              'execution_error': 'accept_failed'}[report['validity']]
    return f"{prefix}: {report.get('error', 'Contract validation incomplete')}; evidence: {evidence_dir / task.id / 'result.json'}"
