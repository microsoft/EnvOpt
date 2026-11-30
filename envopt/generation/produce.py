"""order -> data + a ledger.

An order is an integer vector over the bank. Production fills it or says on the
ledger exactly where it fell short.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from generation import hint as hint_mod
from generation.accept import accept
from generation.core import Row, Trace
from generation.filter import Filter
from generation.propose import Grounding, propose
from generation.rollout import rollout
from generation.scene import Misfit, build, load_bank
from generation.world import World


def produce(world: World, order: dict[str, int], filt: Filter, client,
            bank_root: str | Path, cfg, on_row=None, student=None, voice=None,
            on_kept=None, on_task=None, journal=None, tasks_only: bool = False
            ) -> tuple[list[Trace], list[Row]]:
    """Three roles, three models. `client` writes the tasks, `voice` plays the
    person, `student` is the model being trained.

    The ledger is keyed by scene *and* anchor. In aggregate a scene that has
    made three tools impossible is indistinguishable from one that is working:
    the tools that still work carry the average, and the ones that cannot
    produce anything simply never appear. `journal`, if given, is handed every
    proposal that did not survive -- what was rejected and why is the only way
    to tell "the scene broke this" from "the student cannot do it", and without
    it both look like a number going down.
    """
    student = student or client
    if voice is None:
        from generation.llm import LLM
        voice = LLM.user_simulator(cfg)
    k, budget = cfg.k, cfg.budget
    bank = load_bank(bank_root, world.name)
    pool: list[Trace] = []
    ledger: list[Row] = []

    for spec, want in order.items():
        expr, _, named = spec.partition("@")
        only = tuple(x for x in named.split("+") if x)
        try:
            scene = build(world, expr, bank, voice)
        except Misfit as why:
            ledger.append(Row(scene=spec, anchor=f"({why})", ordered=want))
            continue
        probe = world.reset()
        ground = Grounding(world, probe, scene, only)
        probe.close()
        if not ground.changes:
            ledger.append(Row(scene=expr, anchor="(none admitted)", ordered=want))
            continue

        if journal and budget > ground.size:
            journal({"kind": "capacity", "scene": expr, "world": world.name,
                     "persons": len(ground.persons), "anchors": len(ground.changes),
                     "pairs": ground.size, "budget": budget, "ordered": want})

        rows: dict[str, Row] = {}
        got: list[Trace] = []
        proposed = 0
        accepted_total = 0

        def row_for(anchor: str) -> Row:
            if anchor not in rows:
                rows[anchor] = Row(scene=expr, anchor=anchor, ordered=0)
            return rows[anchor]

        ease: dict[str, int] = {}

        def moved(anchor: str) -> int:
            """Move the dial on the *rate*, not on a run of pure failure.

            Written first as "four in a row and not one of them learnable", which
            is a dead band so wide the dial never moved: 52 dead tasks in a run
            and every one of them still at ease 0. One learnable task in ten reset
            the counter and the other nine went on being posed at a difficulty
            nothing could reach. A controller that only actuates when a signal is
            exactly zero is a switch, and a switch is not what the band needs.

            So: judge on the fraction over a window, keep the window short enough
            to follow the learner, and act while there is still signal to act on.
            """
            seen = sum(r.dead + r.learn + r.mastered for r in rows.values())
            hard = sum(r.dead for r in rows.values())
            easy = sum(r.mastered for r in rows.values())
            if seen >= 6:
                if hard / seen > 0.6:
                    ease["*"] = min(ease.get("*", 0) + 1, 3)
                elif easy / seen > 0.4:
                    ease["*"] = max(ease.get("*", 0) - 1, -2)
                else:
                    return ease.get("*", 0)          # inside the band: leave it
                for r in rows.values():              # judge the new setting afresh
                    r.dead = r.learn = r.mastered = 0
            return ease.get("*", 0)

        while (accepted_total if tasks_only else len(got)) < want and proposed < budget:
            n = min(cfg.batch, budget - proposed)
            if tasks_only:
                n = min(n, want - accepted_total)
            step = moved("*")
            for task, verdict in _batch(world, scene, client, ground, cfg, n, step):
                proposed += 1
                anchor = task.change if task is not None else "(no proposal)"
                row = row_for(anchor)
                row.proposed += 1
                if verdict != "ok":
                    head = verdict.split(":")[0]
                    row.rejected[head] = row.rejected.get(head, 0) + 1
                    if journal:
                        journal({"kind": "rejected", "scene": expr, "anchor": anchor,
                                 "verdict": verdict,
                                 "goal": getattr(task, "goal", ""),
                                 "focus": getattr(task, "focus", {}),
                                 "solve": getattr(task, "solve", None)})
                    continue
                row.accepted += 1
                accepted_total += 1
                if on_task:
                    on_task(task_record(world, expr, task))

                if tasks_only:
                    if journal:
                        journal({"kind": "accepted", "scene": expr, "anchor": anchor,
                                 "task_id": task.id, "goal": task.goal})
                    if on_row:
                        on_row(Row(scene=expr, anchor=anchor, ordered=want,
                                   proposed=proposed, accepted=accepted_total))
                    continue

                hinted = False
                traces = _sample(scene, task, student, cfg)
                row.errors += sum(1 for t in traces if t.error)
                won = [t for t in traces if t.passed]
                band = filt.band(len(won), k)

                if band == "dead" and getattr(cfg, "hint", False) and client is not None:
                    note = hint_mod.write(scene, task, world, client, cfg)
                    if note:
                        lit = _sample(scene, task, student, cfg, hint=note)
                        row.errors += sum(1 for t in lit if t.error)
                        hw = [t for t in lit if t.passed]
                        if journal:
                            journal({"kind": "hinted", "scene": expr, "anchor": anchor,
                                     "goal": task.goal, "settles": task.settles,
                                     "won": len(hw), "k": k,
                                     "hint": note, "solve": task.solve,
                                     "trace": [_clean(m) for m in lit[0].messages]
                                              if (lit and not hw) else [],
                                     "calls": lit[0].calls if (lit and not hw) else []})
                        if hw:
                            traces, won = lit, hw
                            band = filt.band(len(hw), k)
                            hinted = True
                setattr(row, band, getattr(row, band) + 1)

                if band == "dead" and journal:
                    journal({"kind": "dead", "world": world.name,
                             "scene": expr,
                             "anchor": anchor, "goal": task.goal, "focus": task.focus,
                             "solve": task.solve, "task": task.written(),
                             "trace": [_clean(m) for m in traces[0].messages]
                                      if traces else [],
                             "calls": traces[0].calls if traces else []})

                if filt.keep_task(len(won), k):
                    row.won += len(won)
                    kept = filt.keep_traces(won, task)[:want - len(got)]
                    for t in kept:
                        t.meta = {"world": world.tag, "scene": expr, "anchor": anchor,
                                  "goal": task.goal, "settles": task.settles,
                                  "change": task.change,
                                  "focus": _label(task.focus), "cells": len(task.delta),
                                  "won": len(won), "k": k, "pass_rate": round(len(won) / k, 3),
                                  "agent_calls": sum(1 for c in t.calls if c["by"] == "agent"),
                                  "person_steps": sum(1 for c in t.calls if c["by"] == "user"),
                                  "person_did": [c["tool"] for c in t.calls if c["by"] == "user"],
                                  "shows": scene.shown(t),
                                  "did": "+".join(k for k, v in (scene.shown(t) or {}).items() if v)
                                         or "(none)",
                                  **({"by": "hint"} if hinted else {})}
                    got += kept
                    if on_kept:
                        on_kept(kept)         # a long run must not hold its output

                if on_row:
                    on_row(Row(scene=expr, anchor=anchor, ordered=want,
                               proposed=proposed, accepted=row.accepted, dead=row.dead,
                               learn=row.learn, mastered=row.mastered, won=row.won,
                               banked=len(got), rejected=row.rejected, errors=row.errors))
                if len(got) >= want:
                    break

        for anchor, row in rows.items():
            row.ordered = want
            row.banked = sum(1 for t in got if t.meta.get("anchor") == anchor)
        ledger += list(rows.values())
        pool += got[:want]

    return pool, ledger


def _label(focus: dict) -> str:
    """The focus record, named the way a person would point at it."""
    return str(next(iter(focus.values()), "")) if focus else ""


def propose_candidate(world, scene, client, ground, cfg, *, draw=None, ease: int = 0, evidence_dir=None):
    """Instantiate and check a concrete Task using the Scene's reusable program."""
    mendable = ("already_true", "reference_left_it_false", "reference_failed",
                "check_broken", "missing_required", "does_forbidden",
                "reference_moved_nothing", "intent_unrecoverable", "solve_not_grounded",
                "task_semantics_unverified", "task_defect")
    retry = (*draw, "") if draw is not None else None
    for attempt in range(3):
        try:
            task = propose(world, scene, client, ground, cfg, retry, ease=ease)
        except Exception as exc:
            kind = "proposer_failed" if "LLM call failed" in str(exc) else "environment_defect"
            return None, f"{kind}: {type(exc).__name__}: {str(exc)[:180]}"
        if task is None:
            return None, "no_proposal"
        try:
            verdict = accept(world, scene, task, cfg, client, evidence_dir=evidence_dir)
        except Exception as exc:
            return task, f"accept_failed: {type(exc).__name__}: {exc}"
        if verdict == "ok" or attempt == 2 or verdict.split(":")[0] not in mendable:
            return task, verdict
        retry = (task.seed, scene.tool(task.change), verdict)


def _batch(world, scene, client, ground, cfg, n: int, ease: int = 0) -> list[tuple]:
    """Legacy SFT batching; certified task production uses the streaming coordinator."""
    with ThreadPoolExecutor(max_workers=max(1, n)) as pool:
        return list(pool.map(lambda _: propose_candidate(world, scene, client, ground, cfg, ease=ease), range(n)))


def _sample(scene, task, client, cfg, hint="") -> list[Trace]:
    if cfg.workers <= 1:
        return [rollout(scene, task, client, cfg, hint) for _ in range(cfg.k)]
    with ThreadPoolExecutor(max_workers=min(cfg.workers, cfg.k)) as ex:
        return list(ex.map(lambda _: rollout(scene, task, client, cfg, hint),
                           range(cfg.k)))


_KEEP = ("role", "content", "tool_calls", "tool_call_id", "name")


def _clean(m: dict) -> dict:
    """Providers add their own fields; training data should not carry them."""
    return {k: v for k, v in m.items() if k in _KEEP and v is not None}


def render(ledger: list[Row]) -> str:
    """Scene by anchor. An anchor with proposals and no acceptances is a road the
    scene closed; one with acceptances and only `dead` is a capability the
    student does not have. Aggregated, the two are the same number going down."""
    head = (f"{'scene':<32}{'anchor':<30}{'prop':>5}{'acc':>5}"
            f"{'dead':>5}{'learn':>6}{'mast':>5}{'bank':>6}")
    lines, last = [head, "-" * len(head)], None
    for r in sorted(ledger, key=lambda r: (r.scene, -r.banked, r.anchor)):
        name = r.scene if r.scene != last else ""
        last = r.scene
        flag = "  <- closed" if r.proposed >= 3 and r.accepted == 0 else \
               ("  <- unreachable" if r.accepted >= 3 and r.learn == 0 and r.dead else "")
        lines.append(f"{name:<32}{r.anchor:<30}{r.proposed:>5}{r.accepted:>5}"
                     f"{r.dead:>5}{r.learn:>6}{r.mastered:>5}{r.banked:>6}{flag}")
        if r.rejected:
            worst = sorted(r.rejected.items(), key=lambda kv: -kv[1])[:3]
            lines.append(" " * 62 + ", ".join(f"{k} {v}" for k, v in worst))
    return "\n".join(lines)


def sft(t: Trace) -> dict:
    """One trace as the trainer wants it.

    `tools` has to travel with the messages: a tool call is only supervisable
    against the surface it was made on, and a scene can change that surface
    mid-episode, so the union of what was actually offered is what is written.
    """
    return {"task_id": f"{t.world}:{t.task_id}",
            "messages": [_clean(m) for m in t.messages],
            "tools": t.tools,
            "meta": {**t.meta, "seed_id": t.seed_id},
            "source": "envopt"}


def task_record(world: World, scene: str, task) -> dict:
    """One portable environment task for online RL.

    The round records a Git revision and its code/env stay unchanged during
    serial training. The record therefore need not embed tool and scene source
    into every row. ``lab.rl.tasks`` resolves the record only against
    the marked run that submitted it and recompiles the verifier from
    ``Task.written()``.

    The nested ``spec`` is also Slime's metadata field; ``id`` is its cheap
    prompt key.  No natural-language paraphrase or SFT trajectory is used as an
    RL prompt -- the reconstructed environment produces the real opening turn.
    """
    spec = {
        "format": "envopt.task.v2" if task.data is not None else "envopt.task.v1",
        "world": world.name,
        "world_tag": world.tag,
        "scene": scene,
        "task": task.written(),
    }
    return {"id": f"{world.tag}:{scene}:{task.id}", "spec": spec}


def dump(pool: list[Trace], ledger: list[Row], out: str | Path) -> None:
    from generation.paths import output_path
    out = output_path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pool.jsonl").open("w") as f:
        for t in pool:
            f.write(json.dumps({"messages": [_clean(m) for m in t.messages],
                                "world": t.world, "scene": t.scene,
                                "task_id": t.task_id, "seed_id": t.seed_id},
                               ensure_ascii=False) + "\n")
    (out / "ledger.txt").write_text(render(ledger))
    (out / "ledger.json").write_text(json.dumps([vars(r) for r in ledger], indent=1))
