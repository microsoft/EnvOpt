"""Experiment-only Codex invocation and explicit upstream-availability fallback."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
from datetime import datetime

IMAGE = "envopt-evolver:codex-0.167.0-alpha.3.2-r1"
MODEL = "gpt-6-astra"
MODELS = ("gpt-6-astra", "gpt-6.1-terra")
BASE_URL = "http://127.0.0.1:8812/v1"


def models_for(model):
    """Return the fallback models for an evolver model."""
    if model in MODELS:
        return MODELS
    raise ValueError('Unsupported experiment evolver model')


class WorkerUnavailable(RuntimeError):
    pass


def unavailable(message: str) -> bool:
    return bool(re.search(r"(?i)rate[ _-]limit|too many requests|HTTP (429|5\d\d)|"
                          r"model.{0,40}(unavailable|not found)|upstream.{0,40}(error|unavailable)", message))


def next_profile(record: dict, actual: dict) -> tuple[str, str] | None:
    """Retry the failing role; a deadline must not erase a known worker failure."""
    if record.get("exit_code") not in (75, 124):
        return None
    models = models_for(record["model"])
    main = models.index(record["model"])
    worker = models.index(record["worker_model"])
    worker_failure = record.get("availability_scope") == "worker" or (
        record["exit_code"] == 124 and any(not row["completed"] and unavailable(json.dumps(row["states"]))
                                           for row in actual.get("workers", [])))
    if worker_failure and worker < len(models) - 1:
        worker += 1
    elif main < len(models) - 1:
        main += 1
    elif worker < len(models) - 1:
        worker += 1
    else:
        return None
    return models[main], models[worker]


def command(prompt: str, *, note: str = "notes/agent-final.md", model: str = MODEL,
            max_workers: int = 3, worker_model: str = "gpt-6.1-terra", effort: str = "high") -> list[str]:
    if not note.startswith("notes/") or ".." in note.split("/"):
        raise ValueError("Agent final note must stay in this run's notes directory")
    if worker_model not in models_for(model):
        raise ValueError("Unsupported experiment evolver model")
    if effort != "high":
        raise ValueError("This study uses high effort for both coding roles")
    return [
        "codex", "exec", "--json",
        "-c", 'default_permissions="envopt_author"',
        "-c", 'permissions.envopt_author.filesystem={":root"="read",":slash_tmp"="write",'
        '"/experiment/env"="write","/experiment/config"="write","/experiment/notes"="write"}',
        "-c", 'permissions.envopt_author.network.enabled=true',
        "-c", 'approval_policy="never"', "--model", model,
        "-c", 'model_provider="envopt"',
        "-c", 'model_providers.envopt={name="EnvOpt API", '
        f'base_url="{BASE_URL}", wire_api="responses", requires_openai_auth=false, supports_websockets=false}}',
        "-c", 'model_reasoning_effort="high"',
        "-c", 'tool_output_token_limit=6000',
        "-c", 'features.multi_agent=true',
        "-c", f'agents.max_threads={max_workers}',
        "-c", 'agents.max_depth=1',
        "-c", f'agents.default_subagent_model="{worker_model}"',
        "-c", f'agents.default_subagent_reasoning_effort="{effort}"',
        "-c", 'projects."/experiment".trust_level="trusted"',
        "--output-last-message", "/experiment/" + note, prompt,
    ]


def native_sessions(logs: Path):
    """Read each thread's own events, excluding a full fork's copied parent history."""
    for path in (logs / "coding_agent_state/sessions").rglob("*.jsonl"):
        rows = []
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        metas = [row["payload"] for row in rows if row.get("type") == "session_meta"]
        if not metas:
            continue
        meta = metas[0]  # Later session_meta records may belong to a forked parent.
        if any(item.get("id") != meta.get("id") for item in metas[1:]):
            boundary = next((index for index, row in enumerate(rows)
                             if row.get("type") == "event_msg"
                             and row.get("payload", {}).get("type") == "thread_settings_applied"), len(rows))
            rows = rows[boundary + 1:]
        yield path, meta, rows


def delegation_events(path: Path) -> dict:
    """Read actual CLI collaboration events, never infer delegation from prose."""
    parent, workers, closed, live = None, {}, set(), set()
    peak, usage = 0, {}
    for position, line in enumerate(path.read_text().splitlines()):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "thread.started":
            parent = event.get("thread_id")
        if event.get("type") == "turn.completed":
            usage = event.get("usage", {})
        item = event.get("item", {})
        if not isinstance(item, dict) or event.get("type") != "item.completed" or item.get("type") != "collab_tool_call":
            continue
        if item.get("tool") == "spawn_agent" and item.get("status") == "completed":
            for identity in item.get("receiver_thread_ids", []):
                workers[identity] = {"id": identity, "task": item.get("prompt"),
                                     "parent": item.get("sender_thread_id"), "spawn_position": position,
                                     "completed": False, "states": []}
                live.add(identity)
            peak = max(peak, len(live))
        for identity, state in item.get("agents_states", {}).items():
            if identity in workers:
                workers[identity].update(state)
                workers[identity]["states"].append({"position": position, **state})
                if state.get("status") == "completed":
                    workers[identity]["completed"] = True
        if item.get("tool") == "close_agent":
            for identity in item.get("receiver_thread_ids", []):
                if identity not in workers:
                    continue  # Historical cleanup is not a worker spawned by this session.
                state = item.get("agents_states", {}).get(identity, {})
                if item.get("status") == "completed" or state.get("status") == "not_found":
                    closed.add(identity)
                    live.discard(identity)
                    if identity in workers:
                        workers[identity]["close_position"] = position
    intervals = []
    for history, meta, rows in native_sessions(path.parent):
        source = meta.get("source")
        spawned = source.get("subagent", {}).get("thread_spawn", {}) if isinstance(source, dict) else {}
        if spawned.get("parent_thread_id") != parent or not parent:
            continue
        identity = meta["id"]
        worker = workers.setdefault(identity, {"id": identity, "parent": parent,
                                               "completed": False, "states": []})
        worker.update(task_path=spawned.get("agent_path"), native_history=str(history),
                      started_epoch=datetime.fromisoformat(meta["timestamp"].replace("Z", "+00:00")).timestamp())
        status, finished = "running", None
        for row in rows:
            payload = row.get("payload", {})
            if row.get("type") != "event_msg":
                continue
            kind = payload.get("type")
            if kind == "task_started":
                status, finished = "running", None
            elif kind == "task_complete":
                status = "errored" if payload.get("error") else "completed"
                finished = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")).timestamp()
                worker["states"].append({"status": status, "error": payload.get("error"), "source": "native"})
            elif kind == "turn_aborted":
                status = "interrupted"
                finished = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")).timestamp()
        worker.update(status=status, completed=status == "completed", finished_epoch=finished)
        intervals += [(worker["started_epoch"], 1), (finished if finished is not None else float("inf"), -1)]
    running = 0
    for _, delta in sorted(intervals):
        running += delta
        peak = max(peak, running)
    return {"parent": parent, "workers": list(workers.values()), "closed": sorted(closed),
            "peak_workers": peak, "parent_reported_usage": usage}


def publish_team(run, draft: Path, archive: Path, log: Path, max_workers: int) -> dict:
    """Validate the small handoff and publish it into controller-owned context."""
    from .workspace import copy_inputs, write_json
    actual = delegation_events(log)
    write_json(archive / "delegation.json", actual)
    if not actual.get("parent"):
        raise ValueError("Missing native coordinator thread identity")
    if any(not (draft / name).is_file() for name in ("plan.md", "assignments.json")):
        for worker in actual["workers"]:
            if not worker["completed"] and unavailable(json.dumps(worker["states"])):
                raise WorkerUnavailable("A worker exhausted its model availability retries")
    for filename in ("plan.md", "assignments.json"):
        if not (draft / filename).is_file() or not (draft / filename).read_text().strip():
            raise ValueError(f"Evolver handoff missing {draft.name}/{filename}")
    assignments = json.loads((draft / "assignments.json").read_text())["workers"]
    if not isinstance(assignments, list) or any(not isinstance(worker, dict) for worker in assignments):
        raise ValueError("Worker assignments must be a list of objects")
    observed = {worker["id"]: worker for worker in actual["workers"]}
    def native_id(value):
        matches = {identity for identity, worker in observed.items()
                   if value == identity or value == worker.get("task_path")
                   or (worker.get("task_path") and value == worker["task_path"].rsplit("/", 1)[-1])}
        if len(matches) != 1:
            raise ValueError(f"Worker handle has no unique native thread: {value}")
        return matches.pop()
    for worker in assignments:
        worker["agent_id"] = native_id(worker["agent_id"])
        if worker.get("superseded_by"):
            worker["superseded_by"] = native_id(worker["superseded_by"])
    declared = [worker["agent_id"] for worker in assignments]
    if set(declared) != set(observed) or len(declared) != len(set(declared)):
        raise ValueError("Worker assignments must match actual spawned agent IDs")
    for worker in assignments:
        recorded = observed[worker["agent_id"]]
        if not worker.get("superseded_by") and not recorded["completed"] and unavailable(json.dumps(recorded["states"])):
            raise WorkerUnavailable("A retained worker exhausted its model availability retries")
    if actual["peak_workers"] > max_workers:
        raise ValueError("Workers exceeded the configured concurrency limit")
    if any(worker.get("parent") != actual["parent"]
           for worker in observed.values()):
        raise ValueError("Only direct Scene workers can be handed off")
    owners, reports = set(), set()
    for worker in assignments:
        observed_worker = observed[worker["agent_id"]]
        replacement = worker.get("superseded_by")
        if replacement:
            successor = observed.get(replacement, {})
            native_end = observed_worker.get("finished_epoch")
            native_start = successor.get("started_epoch")
            ended_before = (native_end <= native_start if native_end is not None and native_start is not None
                            else observed_worker.get("close_position", float("inf")) < successor.get("spawn_position", -1))
            if not ended_before:
                raise ValueError("A replacement must start after its predecessor closed; preserve both IDs")
            continue
        if not observed_worker["completed"]:
            if unavailable(json.dumps(observed_worker["states"])):
                raise WorkerUnavailable("A retained worker exhausted its model availability retries")
            raise ValueError("Retained Scene workers must complete before handoff")
        files = worker.get("files")
        if not isinstance(files, list) or not files or len(files) != len(set(files)):
            raise ValueError("Each worker needs distinct owned Scene file paths")
        for filename in files:
            path = Path(filename)
            if (path.is_absolute() or ".." in path.parts or path.parts[:2] != ("env", "bank")
                    or path.as_posix() in owners):
                raise ValueError("Workers own disjoint Scene files; shared World/config edits belong to the coordinator")
            owners.add(path.as_posix())
        report = Path(worker["report"])
        if report.is_absolute() or ".." in report.parts or report.parts[:1] != ("submissions",):
            raise ValueError("Worker reports belong in this handoff's submissions directory")
        if report.as_posix() in reports:
            raise ValueError("Each worker must submit a distinct report")
        reports.add(report.as_posix())
        if not (draft / report).is_file() or not (draft / report).read_text().strip():
            raise ValueError("A spawned worker did not submit its report")
        copy_inputs(draft / report, archive / report)
    copy_inputs(draft / "plan.md", archive / "plan.md")
    copy_inputs(draft / "assignments.json", archive / "assignments.json")
    return actual


def native_history(run, actual: dict) -> dict:
    """Link actual parent/worker IDs to their persistent native message/tool logs."""
    identities = {actual.get("parent"), *(w["id"] for w in actual.get("workers", []))} - {None}
    records = {}
    for path, meta, rows in native_sessions(run.logs):
        identity = meta["id"]
        if identity not in identities:
            continue
        models, events = set(), 0
        for row in rows:
            payload = row.get("payload", {})
            if row.get("type") == "turn_context":
                models.add((payload.get("model"), payload.get("effort")))
            events += row.get("type") == "response_item"
        if identity in identities:
            records[identity] = {"path": str(path.relative_to(run.root)), "response_items": events,
                                 "models": [{"model": m, "effort": e} for m, e in sorted(models, key=str)]}
    return {"threads": records, "missing": sorted(identities - records.keys()),
            "scope": "Native session records, including each worker's own calls/results; not just parent events."}


def edit(run, *, note: str) -> int:
    from .workspace import run_command, write_json
    from .context import refresh
    from lab.configuration import experiment_config
    refresh(run)
    state = run.meta["evolution"]
    settings = experiment_config(run.root)["evolver"]
    max_workers = settings["max_workers"]
    models = models_for(settings["main_model"])
    model_index = models.index(settings["main_model"])
    worker_index = models.index(settings["worker_model"])
    allow_fallback = settings.get("allow_model_fallback", True)
    iteration = f"{state['completed']:03d}" if state.get("cold_started") else "bootstrap"
    for _ in range(5):
        model, worker_model = models[model_index], models[worker_index]
        identity = str(time.time_ns())
        key = Path(note).stem + "-" + identity
        draft = run.root / "notes" / iteration / key
        archive = run.root / "evolve_context/iterations" / iteration / "attempts" / key
        draft.mkdir(parents=True)
        log = run.logs / f"evolver-{identity}.jsonl"
        prompt = ("You are the coordinating Evolver in EnvOpt: evolve reusable tool environments and task distributions "
                  "to improve the target model's capabilities on the kinds of tasks represented by the supplied Dev benchmark(s). Read code/evolution/GUIDE.md completely; "
                  "it is authoritative for the current construction, validation and scoring interfaces. Then "
                  "establish the current stage and history from evolve_context/. Perform the deep case analysis and plan "
                  "yourself; delegate independent Scene implementation/refinement when useful to native worker subagents, "
                  f"at most {max_workers} concurrently, following the GUIDE's handoff contract. "
                  f"Workers must use {worker_model}/high on the same 8812 compatibility provider. If spawn accepts model/effort, "
                  "explicitly set that configured pair. Start with no conversation fork (fork_turns=none when offered); "
                  "pass a scoped assignment and relevant guide/context/code paths, not the coordinator's full history. "
                  f"Write this session's plan, assignments and worker submissions under {draft.relative_to(run.root)}. "
                  "Keep handoff notes short: changes, check outcomes, remaining issues and evidence pointers. "
                  "Native history already preserves full commands/results; do not duplicate test scripts or create extra "
                  "integration/quality/checks reports. Finish the existing handoff rather than prolonging documentation. "
                  "Reuse recorded analysis and partial work after an interrupted session; do not repeat a full survey without new evidence. "
                  "Implement the objective in evolve_context/current.json. Integrate the results, wait for all worker turns "
                  "to finish, close workers if that tool is available, finish the handoff, then exit. Native thread IDs or "
                  "the returned canonical task handles identify workers. No agent may launch services or formal generation/probes.")
        record = {"model": model, "base_url": BASE_URL, "prompt": prompt, "note": note,
                  "allow_model_fallback": allow_fallback,
                  "iteration": iteration, "search_index": state.get("search_index"),
                  "attempt": state.get("edit_budget", {}).get("attempt"),
                  "construction_attempt": state.get("edit_budget", {}).get("construction_attempt"),
                  "archive": str(archive.relative_to(run.root)), "log": str(log.relative_to(run.root)),
                  "max_workers": max_workers, "worker_model": worker_model, "effort": settings["reasoning_effort"],
                  "timeout_seconds": settings["session_timeout_seconds"], "started_epoch": time.time(),
                  "guide_sha256": hashlib.sha256((run.code / "evolution/GUIDE.md").read_bytes()).hexdigest()}
        session_file = run.root / "evolve_context/sessions" / (identity + ".json")
        write_json(session_file, record)
        print(f"EVOLVER_START main={model}/high worker={worker_model}/high log={log.name}", flush=True)
        code = run_command(run, command(prompt, note=note, model=model, max_workers=max_workers,
                                       worker_model=worker_model, effort=settings["reasoning_effort"]),
                           coding_agent=True, log_path=log, timeout_seconds=settings["session_timeout_seconds"])
        record.update(exit_code=code, finished_epoch=time.time())
        actual = delegation_events(log)
        record["native_history"] = native_history(run, actual)
        if code == 0:
            try:
                record["delegation"] = publish_team(run, draft, archive, log, max_workers)
                if record["native_history"]["missing"]:
                    raise ValueError("Native histories are missing for actual agent IDs")
                expected = {actual["parent"]: model, **{w["id"]: worker_model for w in actual["workers"]}}
                for identity, history in record["native_history"]["threads"].items():
                    if any(row != {"model": expected[identity], "effort": "high"} for row in history["models"]):
                        raise ValueError("Native agent model/effort differs from the submitted role setting")
                record["handoff"] = "complete"
            except WorkerUnavailable as error:
                code = 75
                record.update(handoff="incomplete", error=str(error), exit_code=code, availability_scope="worker")
            except (ValueError, KeyError, TypeError, OSError) as error:
                record.update(handoff="incomplete", error=str(error), exit_code=1)
                code = 1
                print(f"Evolver handoff rejected: {error}", flush=True)
        write_json(session_file, record)
        write_json(archive / "session.json", record)
        refresh(run)
        if code not in (75, 124):
            return code  # Code bugs or missing completion are not model availability failures.
        if not allow_fallback:
            print(f"EVOLVER_STOP configured_models_required main={model} worker={worker_model} reason={code}", flush=True)
            return code
        retry = next_profile(record, actual)
        if retry is None:
            return code
        model_index, worker_index = (models.index(value) for value in retry)
        print(f"EVOLVER_RETRY preserved={draft.relative_to(run.root)} reason={code} next_main={models[model_index]} next_worker={models[worker_index]}", flush=True)
    return 75
