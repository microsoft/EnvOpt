"""Run datagen.

    python workspace.py new --note "what this is for"     # -> runs/<id>
    python workspace.py round <id> -- python code/cli.py produce \
        --world telecom_support --order "interactive+many_faults=20" \
        --config config/default.yaml

Everything a run depends on comes from the config; the flags below override it
for a one-off. The resolved config is written next to the output.

`--out` defaults to this run's active round data directory. Generation requires
a run-local package and all outputs must stay inside the run. The external
controller in control/workspace.py owns creation and execution isolation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from generation import filter as filter_mod
from generation.config import Config
from generation.llm import LLM
from generation.produce import dump, produce, render, sft
from generation.scene import Misfit, build, load_bank, selfcheck
from generation.paths import environment, output_path, round_dir, run_root
from generation.world import World

HERE = Path(__file__).parent
ENV = environment()


def _default_out() -> str:
    """Where this copy of the framework writes, if nothing says otherwise.

    A framework inside `runs/<id>/code` writes to its active round (or out/
    before a round is recorded). Source-tree code belongs to no run, so there is no
    answer and the caller is told to make one."""
    if run_root(required=False):
        return str(round_dir())
    return ""


def _sound_scenes(world, order: str, bank_root: str) -> None:
    """Every scene this order names, checked against the world before a run.

    Raises rather than warning. A scene whose declaration contradicts the world
    does not produce worse data, it produces none: acceptance rejects every task
    it poses, the ledger shows a number going down, and nothing anywhere names
    the cause."""
    bank = load_bank(bank_root, world.name)
    for part in (p.strip() for p in order.split(",") if p.strip()):
        expr = part.split("=")[0].split("@")[0].strip()
        try:
            scene = build(world, expr, bank)
        except (Misfit, KeyError) as why:
            raise SystemExit(f"{expr}: {why}")
        if bad := selfcheck(world, scene):
            raise SystemExit(f"{expr} does not hold together:\n  "
                             + "\n  ".join(bad))


def _order(text: str) -> dict:
    out = {}
    for part in text.split(","):
        expr, _, n = part.strip().partition("=")
        out[expr.strip()] = int(n or 1)
    return out


def _tick(r, *, tasks_only=False) -> None:
    if tasks_only:
        print(f"  {r.scene:<28}{r.anchor:<26} accepted {r.accepted}/{r.ordered} "
              f"proposed {r.proposed}", flush=True)
        return
    print(f"  {r.scene:<28}{r.anchor:<26} {r.banked}/{r.ordered}  prop {r.proposed} "
          f"acc {r.accepted}  dead {r.dead} learn {r.learn} mast {r.mastered}",
          flush=True)


def main() -> None:
    p = argparse.ArgumentParser(prog="envopt")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("produce")
    q.add_argument("--world", required=True)
    q.add_argument("--order", required=True, help='"expr=n,expr=n"')
    q.add_argument("--config", default=None, help="yaml or json; see config.py")
    q.add_argument("--filter", default="band")
    q.add_argument("--out", default=_default_out(),
                   help="defaults to this run's out/; required when run "
                        "from the source tree")
    q.add_argument("--model", default=None)                  # one-off overrides
    q.add_argument("--student", default=None)
    q.add_argument("--student-base-url", default=None,
                   help="operator-provided endpoint of the policy being trained")
    q.add_argument("--tasks-only", action="store_true",
                   help="generate accepted environment tasks for online RL; do not sample SFT trajectories")
    q.add_argument("--hint", action="store_true",
                   help="on a task the student drew a blank on, write it a briefing and "
                        "let it try once more. Still the base model's own rollout, and the "
                        "briefing is stripped before the record is written")
    for name in ("k", "budget", "workers", "max-turns"):
        q.add_argument(f"--{name}", type=int, default=None)

    s = sub.add_parser("scenes")
    s.add_argument("--world", required=True)

    c = sub.add_parser("config")
    c.add_argument("--config", default=None)

    k = sub.add_parser("pack")
    k.add_argument("--runs", required=True, help="directory holding run outputs")
    k.add_argument("--out", required=True, help="the training file to write")
    k.add_argument("--per-task", type=int, default=1)
    k.add_argument("--per-scene", type=int, default=0)
    k.add_argument("--lo", type=float, default=0.0, help="lowest task pass rate to keep")
    k.add_argument("--hi", type=float, default=1.0)

    a = p.parse_args()
    if a.cmd == "produce":
        a.out = str(output_path(a.out))

    if a.cmd == "scenes":
        world = World.load(ENV / "worlds" / f"{a.world}.json")
        bank = load_bank(ENV / "bank", a.world)
        print(f"{world.tag}: {len(world.tools)} tools "
              f"({sum(1 for t in world.tools if t.holder == 'user')} user-held), "
              f"seed table {world.seed_table!r}\n")
        print(f"  {'interactive':<24} baseline with a user")
        print(f"  {'solo':<24} baseline without one")
        for name, cls in sorted(bank.items()):
            print(f"  {name:<24} {cls.WHY}")
        return

    if a.cmd == "pack":
        from generation import pack as pack_mod
        recs = pack_mod.pack(pack_mod.load(a.runs), a.per_task, a.per_scene, a.lo, a.hi,
                             pack_mod.identifiers(ENV / "worlds"))
        out = output_path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        text = pack_mod.report(recs)
        out.with_suffix(".report.txt").write_text(text)
        print(text)
        print(f"\n-> {out}")
        return

    cfg = Config.load(a.config).merge(model=getattr(a, "model", None))

    if a.cmd == "config":
        for k, v in vars(cfg).items():
            print(f"{k:<18} {v!r}")
        return


    cfg = cfg.merge(model=a.model, student=a.student, k=a.k, budget=a.budget,
                    workers=a.workers, max_turns=a.max_turns, hint=a.hint or None,
                    student_base_url=a.student_base_url)

    if not a.out:
        raise SystemExit(
            "no --out, and this framework is not inside a run.\n"
            "  python workspace.py new --note '<what this is for>'\n"
            "then run cli.py from that run's code/ directory.")

    world = World.load(ENV / "worlds" / f"{a.world}.json")
    _sound_scenes(world, a.order, str(ENV / "bank"))
    client = LLM(cfg.model, cfg)
    student = LLM(cfg.student, cfg, cfg.student_base_url, cfg.student_api_key) \
        if cfg.student else client
    voice = LLM.user_simulator(cfg)

    out = output_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    live = (out / "sft.jsonl").open("a", buffering=1)
    tasks = (out / "tasks.jsonl").open("a", buffering=1)
    diary = (out / "journal.jsonl").open("a", buffering=1)

    def keep(traces):
        for t in traces:
            live.write(json.dumps(sft(t), ensure_ascii=False) + "\n")

    def note(entry):
        diary.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def keep_task(entry):
        tasks.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    pool, ledger = produce(world, _order(a.order), filter_mod.load(a.filter, cfg), client,
                           ENV / "bank", cfg,
                           on_row=lambda r: _tick(r, tasks_only=a.tasks_only),
                           student=student, voice=voice,
                           on_kept=keep, on_task=keep_task, journal=note,
                           tasks_only=a.tasks_only)
    live.close(); tasks.close(); diary.close()
    print("\n" + render(ledger))
    from generation import pack as pack_mod
    banked = pack_mod.load(a.out)
    if banked:
        print("\n" + pack_mod.actuation(banked))
    dump(pool, ledger, a.out)
    cfg.dump(Path(a.out) / "config.json")
    if a.tasks_only:
        accepted = sum(r.accepted for r in ledger)
        wanted = sum(_order(a.order).values())
        print(f"\n{accepted}/{wanted} accepted tasks -> {a.out}/tasks.jsonl")
        if accepted < wanted:
            raise SystemExit("Task production shortfall; inspect journal before training")
        return
    print(f"\n{len(pool)} traces -> {a.out}/pool.jsonl")


if __name__ == "__main__":
    main()
