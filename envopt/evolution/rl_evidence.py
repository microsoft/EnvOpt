"""Post-training evidence from existing RL samples; never resample for a probe."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tarfile

from .api import digest, write_json
from .evidence import Case, Evidence, persist_cases


def _thin(row):
    result = {key: deepcopy(row.get(key)) for key in (
        "session_id", "task_id", "group_index", "sample_index", "environment", "scene",
        "passed", "reward", "error", "abort_reason", "messages", "calls", "events",
        "tools", "user_messages", "scoring", "grading", "final_state", "termination", "parameters",
        "sampling_model", "sampling_seed")}
    def project(message):
        if isinstance(message, dict) and message.get('role') == 'assistant':
            message.pop('reasoning_content', None)
            message.pop('reasoning', None)
    for key in ('messages', 'user_messages'):
        for message in result.get(key) or []:
            project(message)
    for event in result.get('events') or []:
        if isinstance(event, dict):
            project(event.get('message'))
    return result


def collect(run_root: Path, job: dict, output: Path, *, per_stratum=1, max_tasks=24,
            selection="priority") -> tuple[list[Case], dict]:
    """Summarize ALL groups and select intact representative groups by outcome.

    Source paths and code revision come from the controller's private job record.
    Full raw samples remain in the training archives. Selection is for analysis,
    not a filter on training data or another policy rollout.
    """
    root, directory = Path(run_root).resolve(), Path(job["out"]).resolve()
    task_path = Path(job["data"]).resolve()
    if job.get("run") != str(root):
        from control.continuation import inherited_job
        inherited = inherited_job(root, job.get("id", ""))
        if inherited is None or inherited != job:
            raise ValueError("RL evidence must belong to the selected run/job")
    if not directory.is_relative_to(root) or not task_path.is_relative_to(root):
        raise ValueError("RL evidence must belong to the selected run/job")
    if per_stratum < 1 or max_tasks < 0 or (max_tasks == 0 and selection != 'ledger_only'):
        raise ValueError("Invalid RL analysis budget")
    if selection not in ("priority", "balanced", "ledger_only"):
        raise ValueError("Unknown diagnostic selection strategy")
    tasks = {}
    for line in task_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        spec = row["spec"]
        identity = spec.get("id") or spec.get("task", {}).get("id")
        if not identity or identity in tasks:
            raise ValueError("Missing or duplicate concrete Task identity")
        tasks[identity] = spec
    budget = json.loads((directory / "training_budget.json").read_text())
    expected = budget["samples_per_prompt"]
    groups, sessions = defaultdict(list), set()
    archives = sorted(directory.glob("rollouts-node-*.tar.gz"))
    for path in archives:
        with tarfile.open(path) as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                with archive.extractfile(member) as stream:
                    row = json.load(stream)
                identity = row.get("session_id")
                if not identity or identity in sessions or row.get("task_id") not in tasks:
                    raise ValueError("Unknown or duplicate episode in RL archive")
                sessions.add(identity)
                reward = row.get("reward")
                invalid_reward = type(reward) not in (int, float) or not math.isfinite(reward) or not 0 <= reward <= 1
                key = (row["task_id"], row["group_index"])
                groups[key].append({"archive": path.name, "member": member.name,
                    "session": identity, "reward": row.get("reward"),
                    "error": row.get("error") or row.get("abort_reason") or ("invalid_recorded_reward" if invalid_reward else None),
                    "passed": row.get("passed"),
                    'policy_tokens': (row.get('token_capture') or {}).get('captured_tokens'),
                    'execution_seconds': (row.get('execution_timing') or {}).get('execution_seconds'),
                    'termination': row.get('termination'),
                    "scene": row.get("environment", {}).get("id") if isinstance(row.get("environment"), dict) else row.get("scene")})
    strata, ledger = defaultdict(list), []
    for (identity, index), rows in sorted(groups.items(), key=lambda item: (str(item[0][1]), item[0][0])):
        values = [r["reward"] for r in rows if not r["error"] and isinstance(r["reward"], (int, float))]
        if len(values) != expected:
            label = "aborted_or_incomplete"
        elif len(set(values)) > 1:
            label = "mixed"
        elif values[0] == 1:
            label = "all_success"
        elif values[0] == 0:
            label = "all_failure"
        else:
            label = "constant_partial"
        environment = rows[0]["scene"] or "unknown"
        record = {"task_id": identity, "group_index": index, "environment": environment,
                  "stratum": label, "rewards": values, "episodes": len(rows),
                  "aborted": sum(bool(r["error"]) for r in rows),
                  "source_episodes": rows}
        ledger.append(record)
        strata[(environment, label)].append(record)
    selected = []
    environments = sorted({env for env, _ in strata})
    priority = ("aborted_or_incomplete", "mixed", "all_failure", "all_success", "constant_partial")
    candidates = {label: [] for label in priority}
    for depth in range(0 if selection == 'ledger_only' else per_stratum):
        for label in priority:
            for environment in environments:
                rows = strata.get((environment, label), [])
                if depth < len(rows):
                    candidates[label].append(rows[depth])
                    if selection == "priority" and len(selected) < max_tasks:
                        selected.append(rows[depth])
    if selection == "balanced":
        seen = set()
        while len(selected) < max_tasks and any(candidates.values()):
            for label in priority:
                rows = candidates[label]
                if not rows or len(selected) == max_tasks:
                    continue
                index = next((i for i, row in enumerate(rows) if row["environment"] not in seen), 0)
                row = rows.pop(index)
                selected.append(row)
                seen.add(row["environment"])
    selected_locations = {(r["archive"], r["member"]) for group in selected for r in group["source_episodes"]}
    episodes = {}
    for path in archives if selected_locations else []:
        with tarfile.open(path) as archive:
            for member in archive:
                if (path.name, member.name) in selected_locations:
                    with archive.extractfile(member) as stream:
                        row = json.load(stream)
                    episodes[row["session_id"]] = _thin(row)
    cases = []
    for group in selected:
        identity = group["task_id"]
        spec = tasks[identity]
        case_id = f"{group['environment']}:{identity}:{group['group_index']}"
        evidence, outcomes = [], []
        def add(channel, index, text, attempt=-1):
            text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
            eid = digest([job["id"], case_id, channel, index, attempt])[:24]
            evidence.append(Evidence(eid, case_id, attempt, channel, index, text))
        add("author_task", 0, {"visibility": "author-only synthetic task, not student knowledge", "spec": spec})
        if spec.get("format") == "envopt.task.v3":
            name = spec["environment"]["id"]
            revision = job.get("revision", "")
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("Invalid frozen environment code reference")
            git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            git_env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", GIT_TERMINAL_PROMPT="0")
            code = subprocess.run(["git", "-C", str(root), "--no-pager", "show",
                                   f"{revision}:env/bank/{name}.py"], env=git_env,
                                  capture_output=True, text=True, check=True).stdout
            add("author_code", 0, "Author-only environment code; assess agent solvability from its actual visible information.\n" + code)
        for attempt, source in enumerate(group["source_episodes"]):
            row = episodes[source["session"]]
            error = source["error"]
            outcomes.append({"repeat": attempt, "passed": None if error else row["passed"],
                             "reward": row["reward"], "termination": row["termination"] or ("aborted" if error else "recorded"),
                             "sampling_group": row["group_index"],
                             "sampling_initialization": budget["load_checkpoint"],
                             "recorded_model_label": row["sampling_model"],
                             "sampling_update_range": [budget["rollout_start"], budget["rollout_end"]]})
            for index, message in enumerate(row["messages"] or []):
                add("message", index, message, attempt)
            for index, tool in enumerate(row["tools"] or []):
                add("tool_schema", index, tool, attempt)
            add("executed_receipts", 0, row["calls"] or [], attempt)
            add("recorded_reward_evidence", 0, {"scoring": row["scoring"], "grading": row["grading"],
                "interpretation": "Actual verifier decisions, not ground truth about whether its requirements are justified"}, attempt)
            add("author_final_state", 0, {"visibility": "author-only state, not automatically agent-visible",
                                         "state": row["final_state"]}, attempt)
            if row["user_messages"]:
                add("private_user_history", 0, {"visibility": "user-private unless actually reported to agent",
                                               "messages": row["user_messages"]}, attempt)
            if error:
                add("execution_error", 0, str(error), attempt)
        cases.append(Case(case_id, "synthetic_rl", group["environment"], tuple(outcomes), tuple(evidence)))
    summary = {"job": job["id"], "revision": job.get("revision"), "groups": ledger,
               "policy_initialization": budget["load_checkpoint"],
               "sampling_update_range": [budget["rollout_start"], budget["rollout_end"]],
               "task_file_sha256": hashlib.sha256(task_path.read_bytes()).hexdigest(),
               "archive_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in archives},
               "strata": {f"{env}/{kind}": len(rows) for (env, kind), rows in strata.items()},
               "selected_cases": [c.id for c in cases], "selected_groups": len(cases),
               "total_groups": len(ledger), "total_episodes": len(sessions),
               "unobserved_tasks": sorted(set(tasks) - {g["task_id"] for g in ledger}),
               "purpose": "post-training diagnostics; no new rollouts and no reused training samples",
               "scope": "all groups counted; query any group on demand" if selection == 'ledger_only' else "all groups counted; only selected intact groups deeply analyzed",
               "policy_note": "Online groups were sampled at different updates, not all under the final checkpoint. The recorded model label may name the base architecture/tokenizer, not the loaded training weights."}
    if selection != "priority":
        summary["selection"] = selection
    write_json(Path(output) / "sampling.json", summary)
    if selection != 'ledger_only':
        persist_cases(cases, Path(output) / "evidence")
    return cases, summary
