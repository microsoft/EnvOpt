"""Validate and reconstruct an EnvOpt task from a frozen run snapshot."""
from __future__ import annotations

import importlib
import json
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FORMAT = "envopt.task.v2"
_IMPORT_LOCK = threading.RLock()


class TaskSpecError(ValueError):
    """The task row cannot be resolved into one executable EnvOpt episode."""


@dataclass(frozen=True)
class LoadedTask:
    world: Any
    scene: Any
    task: Any
    spec: dict
    environment: Any = None


def validate_spec(spec: dict) -> dict:
    """Return ``spec`` after checking the small stable RL contract.

    The task's detailed fields remain owned by ``Task.written``.  This layer
    fixes only the references required to select a world snapshot, build a
    scene stack, and compile the task verifier.
    """
    if not isinstance(spec, dict):
        raise TaskSpecError("task spec must be an object")
    if spec.get("format") == "envopt.task.v3":
        reference = spec.get("environment", {})
        if (not isinstance(reference, dict) or not re.fullmatch(r"[a-zA-Z0-9_-]+", str(reference.get("id", "")))
                or not re.fullmatch(r"[0-9a-f]{64}", str(reference.get("sha256", "")))
                or not isinstance(spec.get("id"), str) or not spec["id"]
                or not isinstance(spec.get("request"), str) or not spec["request"].strip()
                or not isinstance(spec.get("payload"), dict)
                or not re.fullmatch(r"[0-9a-f]{64}", str(spec.get("initial_state_hash", "")))):
            raise TaskSpecError("v3 Task needs a concrete request/payload and frozen environment reference")
        return spec
    if spec.get("format") not in (FORMAT, "envopt.task.v1"):
        raise TaskSpecError(
            f"unsupported task format {spec.get('format')!r}; expected {FORMAT!r}")
    for key in ("world", "world_tag", "scene", "task"):
        if key not in spec:
            raise TaskSpecError(f"task spec is missing {key!r}")
    if not isinstance(spec["task"], dict):
        raise TaskSpecError("task spec 'task' must be an object")
    fields = ("id", "goal", "seed", "data", "verifier", "initial_state_hash") if spec["format"] == FORMAT else ("id", "goal", "seed", "source")
    for key in fields:
        if key not in spec["task"]:
            raise TaskSpecError(f"serialized task is missing {key!r}")
    if spec["format"] == FORMAT and (not isinstance(spec["task"]["data"], dict)
            or spec["task"]["verifier"] != "scene.check" or spec["task"].get("source")):
        raise TaskSpecError("v2 Task requires goal data and a Scene-owned verifier, not per-task code")
    if spec["format"] == FORMAT and (not isinstance(spec["task"]["initial_state_hash"], str)
                                     or len(spec["task"]["initial_state_hash"]) != 64):
        raise TaskSpecError("v2 Task requires its construction-time state fingerprint")
    return spec


def _activate_code(code_root: Path) -> str:
    """Make one run's absolute-import framework modules authoritative.

    A Slime worker serves exactly one EnvOpt run.  Mixing ``core`` from one run
    with ``scene`` from another would be worse than a loud failure, so a worker
    that already imported a different snapshot is rejected.
    """
    code_root = code_root.resolve()
    prefix = "generation." if (code_root / "generation" / "core.py").is_file() else ""
    if not prefix and not (code_root / "core.py").is_file():
        raise TaskSpecError(f"Missing run-local generation implementation: {code_root}")
    names = ([name for name in sys.modules if name == "generation" or name.startswith("generation.")]
             if prefix else ["core", "config", "llm", "propose", "rollout", "scene", "user", "world"])
    for name in names:
        module = sys.modules.get(name)
        source = getattr(module, "__file__", None) if module is not None else None
        if source is None:
            continue
        try:
            Path(source).resolve().relative_to(code_root)
        except ValueError as exc:
            raise TaskSpecError(
                f"worker already imported {name!r} from another framework snapshot: "
                f"{source}") from exc
    text = str(code_root)
    if text not in sys.path:
        sys.path.insert(0, text)
    return prefix


def run_module(run_root: Path, name: str):
    """Import from this run only; retain flat imports for historical snapshots."""
    with _IMPORT_LOCK:
        run_root = Path(run_root).resolve()
        for module_name, module in tuple(sys.modules.items()):
            if module_name != "env" and not module_name.startswith("env."):
                continue
            locations = list(getattr(module, "__path__", ()))
            source = getattr(module, "__file__", None)
            if source:
                locations.append(source)
            if any(not Path(p).resolve().is_relative_to(run_root / "env") for p in locations):
                raise TaskSpecError(f"worker already imported {module_name!r} from another run")
        if str(run_root) not in sys.path:
            sys.path.insert(0, str(run_root))
        prefix = _activate_code(run_root / "code")
        return importlib.import_module(prefix + name)


def load_task(spec: dict, *, run_root: str | Path, voice=None) -> LoadedTask:
    """Rebuild one task against ``run_root/code`` and ``run_root/env``.

    ``run_root`` is supplied by the controller, never trusted from the dataset.
    This keeps a task row portable and prevents it from redirecting privileged
    rollout workers to arbitrary source or environment paths.
    """
    spec = validate_spec(spec)
    run_root = Path(run_root).resolve()
    code_root, env_root = run_root / "code", run_root / "env"
    if not (run_root / "run.json").is_file():
        raise TaskSpecError(f"not a marked EnvOpt run: {run_root}")
    if not code_root.is_dir() or not env_root.is_dir():
        raise TaskSpecError(f"run is missing code/ or env/: {run_root}")
    if spec["format"] == "envopt.task.v3":
        module = run_module(run_root, "environment")
        task = module.Task.read(spec)
        environment = module.load(env_root / "bank", task.environment)
        return LoadedTask(world=None, scene=None, task=task, spec=spec, environment=environment)
    with _IMPORT_LOCK:
        Task = run_module(run_root, "core").Task
        compile_check = run_module(run_root, "propose").compile_check
        scene_module = run_module(run_root, "scene")
        build, load_bank = scene_module.build, scene_module.load_bank
        World = run_module(run_root, "world").World

    world_name = str(spec["world"])
    if Path(world_name).name != world_name or world_name in (".", ".."):
        raise TaskSpecError("world must be a name inside the run, not a path")
    world_path = env_root / "worlds" / f"{world_name}.json"
    if not world_path.is_file():
        raise TaskSpecError(f"world snapshot does not exist: {world_path}")
    world = World.load(world_path)
    if world.tag != str(spec["world_tag"]):
        raise TaskSpecError(
            f"world version mismatch: row names {spec['world_tag']!r}, "
            f"snapshot is {world.tag!r}")

    check = None if spec["format"] == FORMAT else compile_check(str(spec["task"].get("source") or ""))
    if check is None and spec["format"] != FORMAT:
        raise TaskSpecError(
            f"task {spec['task'].get('id', '')!r} has an invalid verifier")
    task = Task.read(spec["task"], check)
    try:
        bank = load_bank(env_root / "bank", world.name)
        scene = build(world, str(spec["scene"]), bank, voice)
    except Exception as exc:
        raise TaskSpecError(
            f"cannot build scene {spec['scene']!r} for {world.tag}: {exc}") from exc
    return LoadedTask(world=world, scene=scene, task=task.bind(scene) if spec["format"] == FORMAT else task, spec=spec)


def preflight(tasks: str | Path, run_root: str | Path) -> dict:
    """Exercise the real worker loader/reset before launching Ray or a model.

    Execute only in the experiment sandbox or leased pods, never on the host.
    No policy/user/grader requests and no task or verifier rewriting.
    """
    count, scenes = 0, set()
    for number, line in enumerate(Path(tasks).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            loaded = load_task(json.loads(line)["spec"], run_root=run_root)
            if loaded.environment is not None:
                module = run_module(Path(run_root), "environment")
                episode = loaded.environment.reset(loaded.task)
                try:
                    before = module.fingerprint(episode.snapshot())
                    for actor in ("agent", "user"):
                        episode.tools(actor)
                    if before != module.fingerprint(episode.snapshot()):
                        raise TaskSpecError("Tool visibility mutated initial state")
                finally:
                    episode.close()
                scenes.add(("", loaded.task.environment["id"]))
                count += 1
                continue
            core = run_module(Path(run_root), "core")
            state = loaded.world.reset()
            try:
                ctx = core.Ctx.for_task(loaded.task)
                ctx.notes["_environment"] = loaded.scene
                loaded.scene.setup(state, ctx)
                if loaded.spec["format"] == FORMAT:
                    fingerprint = run_module(Path(run_root), "propose").state_fingerprint
                    if loaded.task.initial_state_hash != fingerprint(loaded.world, state):
                        raise TaskSpecError("reset differs from the constructed task state")
                for tool in loaded.scene.tools(ctx):
                    tool.schema()
            finally:
                state.close()
            scenes.add((loaded.world.name, str(loaded.spec["scene"])))
            count += 1
        except Exception as error:
            raise TaskSpecError(f"RL task {number} failed worker reconstruction: {error}") from error
    if not count:
        raise TaskSpecError("empty RL dataset")
    return {"tasks": count, "world_scenes": len(scenes), "reset_verified": True}
