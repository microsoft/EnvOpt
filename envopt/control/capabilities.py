"""Evidence-linked capability definitions and measured views, not LLM scores."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .workspace import write_json

FORMAT = "envopt.capabilities.v1"


def _revision(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def empty():
    return {"format": FORMAT, "revision": _revision([]), "capabilities": []}


def load(root):
    path = Path(root) / "evolve_context/capabilities.json"
    value = json.loads(path.read_text()) if path.exists() else empty()
    if value.get("format") != FORMAT or value.get("revision") != _revision(value["capabilities"]):
        raise ValueError("Capability definitions changed without a valid revision")
    return value


def indexes(root):
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(
        (Path(root) / "evolve_context/evaluation").glob("*/index.json"))}


def prepare(root, updates):
    """Build the proposed map without publishing it before the plan is valid."""
    previous = load(root)
    if not isinstance(updates, list):
        raise ValueError("capability_updates must be a list")
    sources = indexes(root)
    if "baseline" not in sources:
        raise ValueError("Capabilities require the published fixed-dev baseline index")
    allowed = {row["case_id"] for row in sources["baseline"]["cases"]}
    cases = {name: {r["id"]: r for r in index["cases"]} for name, index in sources.items()}
    definitions = {item["id"]: deepcopy(item) for item in previous["capabilities"]}
    updated = set()
    fields = {"id", "domain", "requirement", "task_ids", "evidence"}
    for item in updates:
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError("Capability updates contain only id/domain/requirement/task_ids/evidence; no model-written metrics")
        identity = item["id"]
        if not isinstance(identity, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", identity) or identity in updated:
            raise ValueError("Capability IDs must be unique stable lowercase identifiers")
        updated.add(identity)
        if any(not isinstance(item[k], str) or not item[k].strip() for k in ("domain", "requirement")):
            raise ValueError("Capabilities need a domain and concrete task requirement")
        tasks = item["task_ids"]
        if not isinstance(tasks, list) or not tasks or any(not isinstance(t, str) for t in tasks):
            raise ValueError("Capability task_ids must be a nonempty list of fixed-dev case_id values")
        if len(tasks) != len(set(tasks)) or not set(tasks) <= allowed:
            raise ValueError("Capability task IDs must be unique members of the fixed dev split")
        evidence = item["evidence"]
        if not isinstance(evidence, list) or not evidence:
            raise ValueError("Capability definitions require actual case evidence")
        for ref in evidence:
            if not isinstance(ref, dict) or set(ref) != {"checkpoint", "id"}:
                raise ValueError("Evidence needs checkpoint and trajectory id")
            row = cases.get(ref["checkpoint"], {}).get(ref["id"])
            if row is None or row["case_id"] not in tasks:
                raise ValueError("Capability evidence must reference a real associated dev case")
        definitions[identity] = deepcopy(item)
        definitions[identity]["task_ids"] = sorted(tasks)
    items = sorted(definitions.values(), key=lambda item: item["id"])
    return {"format": FORMAT, "revision": _revision(items), "capabilities": items}


def validate_review(plan, definitions, *, accepted_capabilities=()):
    ids = {item["id"] for item in definitions["capabilities"]}
    if not ids:
        raise ValueError("The first plan must register evidence-linked capabilities")
    reviews = plan.get("coverage_review")
    if not isinstance(reviews, list) or any(not isinstance(r, dict) for r in reviews):
        raise ValueError("coverage_review must review every registered capability")
    reviewed = [r.get("capability_id") for r in reviews]
    if any(not isinstance(x, str) for x in reviewed) or len(reviewed) != len(set(reviewed)) or set(reviewed) != ids:
        raise ValueError("coverage_review must contain each registered capability exactly once")
    trained = set(accepted_capabilities) & ids
    for item in plan["items"]:
        targets = item.get("target", {}).get("capabilities", [])
        if not isinstance(targets, list) or any(not isinstance(t, str) for t in targets) or not set(targets) <= ids:
            raise ValueError("Environment targets must reference registered capabilities")
        if item["action"] != "pause":
            if not targets:
                raise ValueError("Every training environment needs a capability target")
            trained.update(targets)
    for review in reviews:
        if review.get("decision") not in ("train", "monitor", "defer") or not isinstance(review.get("reason"), str) or not review["reason"].strip():
            raise ValueError("Capability reviews need train/monitor/defer and a concise rationale")
        if review["decision"] == "train" and review["capability_id"] not in trained:
            raise ValueError("A train decision needs an environment with a positive task allocation")


def publish(root, definitions, *, iteration):
    root = Path(root)
    write_json(root / "evolve_context/iterations" / f"{iteration:03d}" / "capabilities.json", definitions)
    write_json(root / "evolve_context/capabilities.json", definitions)


def _metrics(rows):
    graded = [r for r in rows if type(r.get("passed")) is bool]
    rewards = [r["reward"] for r in rows if type(r.get("reward")) in (int, float)]
    return {"trajectories": len(rows), "graded": len(graded),
            "passed": sum(r["passed"] for r in graded),
            "success_rate": sum(r["passed"] for r in graded) / len(graded) if graded else None,
            "mean_reward": sum(rewards) / len(rewards) if rewards else None}


def view(root, checkpoint, catalog):
    definitions = load(root)
    sources = indexes(root)
    baseline = sources["baseline"]["cases"]
    current = sources[checkpoint]["cases"]
    allowed = {r["case_id"] for r in baseline}
    covered, rows = set(), []
    for item in definitions["capabilities"]:
        tasks = set(item["task_ids"])
        covered.update(tasks)
        environments = []
        for entry in catalog:
            if item["id"] not in entry.get("capability_ids", []):
                continue
            observed = entry.get("last_rl")
            matches = bool(observed and observed.get("source_sha256") == entry.get("source_sha256")
                           and observed.get("parameters") == entry.get("sampling", {}).get("parameters"))
            environments.append({"id": entry["id"], "sampling_enabled": entry.get("sampling_enabled", True),
                                 "last_rl": observed, "observed_version_matches": matches})
        rows.append({**item, "task_count": len(tasks), "task_fraction": len(tasks)/len(allowed) if allowed else 0,
                     "baseline": _metrics([r for r in baseline if r["case_id"] in tasks]),
                     "current": _metrics([r for r in current if r["case_id"] in tasks]), "environments": environments})
    return {"revision": definitions["revision"], "checkpoint": checkpoint, "capabilities": rows,
            "total_tasks": len(allowed), "mapped_tasks": len(covered), "unmapped_task_ids": sorted(allowed-covered),
            "note": "Mapped means at least one documented requirement, not complete coverage of every requirement in that task. Associated task outcomes are not isolated capability measurements. Membership can overlap; never sum group totals. Env rewards are historical online observations, not fresh final-checkpoint evaluations."}


def markdown(value):
    def rate(item):
        return "—" if item["success_rate"] is None else f"{item['success_rate']:.1%} ({item['passed']}/{item['graded']})"
    lines = ["## Capability coverage", "", f"Mapped {value['mapped_tasks']}/{value['total_tasks']} fixed-dev tasks. Definition revision: `{value['revision']}`.", "",
             "| Capability | Task requirement | Tasks | Baseline → current task success | Environments / latest online reward |",
             "|---|---|---:|---|---|"]
    for row in value["capabilities"]:
        envs = []
        for env in row["environments"]:
            last = env["last_rl"] or {}
            reward, mixed = last.get("mean_reward"), last.get("mixed_group_fraction")
            measured = "unmeasured" if reward is None else f"reward {reward:.3f}, mixed {mixed:.1%}" if mixed is not None else f"reward {reward:.3f}"
            envs.append(f"{env['id']} ({'enabled' if env['sampling_enabled'] else 'paused'}; {measured}; iteration {last.get('iteration', '—')}; {'matching code/parameters' if env['observed_version_matches'] else 'old version/parameters or unmeasured'})")
        cells = [row["id"], row["requirement"], str(row["task_count"]), rate(row["baseline"])+" → "+rate(row["current"]), "; ".join(envs) or "No associated environment"]
        lines.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
    lines += ["", value["note"], "", "Unmapped task IDs: " + ", ".join(value["unmapped_task_ids"]) if value["unmapped_task_ids"] else "No unmapped fixed-dev tasks.", ""]
    return lines
