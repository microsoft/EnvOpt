"""Evidence-linked Scene coverage, without importing generated environment code."""
from __future__ import annotations

import json
import re


def inspect(run, orders: dict | None = None) -> dict:
    """Validate an author-declared map; do not pretend to certify its semantics."""
    root = run.root
    protocol_path = root / "rounds/baseline/eval/protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else {}
    domains = set(protocol.get("tasks", {}))
    cases = {f"{domain}:{task}" for domain, tasks in protocol.get("tasks", {}).items() for task in tasks}
    problems, patterns, bank, covered = [], [], {}, set()
    path = root / "config/coverage.json"
    try:
        document = json.loads(path.read_text())
        patterns = document["patterns"]
        if not isinstance(patterns, list) or not patterns:
            raise ValueError("patterns must be a nonempty list")
    except (OSError, ValueError, KeyError, TypeError) as error:
        problems.append(f"Write config/coverage.json with the dev pattern-to-Scene map: {error}")
        patterns = []
    names, declared_scenes, plan_domains = set(), set(), set()
    planned = {f"{world}/{scene}" for world, scenes in (orders or {}).items() for scene in scenes}
    for item in patterns:
        if not isinstance(item, dict):
            problems.append("Each coverage pattern must be an object")
            continue
        name = item.get("pattern")
        if not isinstance(name, str) or not name.strip() or name in names:
            problems.append("Patterns need distinct, descriptive names")
            continue
        names.add(name)
        labels, evidence, scenes = (item.get(key) for key in ("domains", "evidence", "scenes"))
        if any(not isinstance(v, list) or any(not isinstance(x, str) for x in v)
               for v in (labels, evidence, scenes)):
            problems.append(f"{name}: domains, evidence and scenes must be string lists")
            continue
        if not labels or not set(labels) <= domains:
            problems.append(f"{name}: use actual dev domain/category names")
        if not evidence or not set(evidence) <= cases:
            problems.append(f"{name}: evidence must cite actual public dev case_id values")
        if any(not any(case.startswith(domain + ":") for case in evidence) for domain in labels):
            problems.append(f"{name}: each claimed domain needs its own dev evidence")
        if not scenes:
            problems.append(f"{name}: unimplemented coverage gap: {item.get('gap') or 'no Scene'}")
        if item.get("gap"):
            problems.append(f"{name}: unresolved gap: {item['gap']}")
        valid_scenes = []
        for reference in scenes:
            if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_+@-]+", reference):
                problems.append(f"{name}: invalid World/Scene reference {reference!r}")
                continue
            world, scene = reference.split("/", 1)
            if not (root / "env/worlds" / (world + ".json")).is_file():
                problems.append(f"{name}: missing World {world}")
                continue
            layers = [part for part in scene.split("@", 1)[0].split("+") if part not in ("solo", "interactive")]
            if not layers or any(not any((root / "env/bank" / folder / (layer + ".py")).is_file()
                                         for folder in (world, "_common")) for layer in layers):
                problems.append(f"{name}: missing business Scene implementation for {reference}")
                continue
            bank.setdefault(world, {})[scene] = 1
            declared_scenes.add(reference)
            valid_scenes.append(reference)
        if valid_scenes:
            covered.update(set(labels) & domains)
        if planned.intersection(valid_scenes):
            plan_domains.update(set(labels) & domains)
    missing = sorted(domains - covered)
    if not domains:
        problems.append("Missing fixed dev protocol")
    if missing:
        problems.append("Uncovered dev domains/categories: " + ", ".join(missing))
    if orders is not None:
        if planned - declared_scenes:
            problems.append("Training Scenes absent from coverage map: " + ", ".join(sorted(planned - declared_scenes)))
        if domains - plan_domains:
            problems.append("Training plan drops dev domains/categories: " + ", ".join(sorted(domains - plan_domains)))
    return {"authority": "Controller validates references; pattern semantics and completeness are author claims.",
            "source": "config/coverage.json", "domains": sorted(domains), "patterns": patterns,
            "bank_orders": bank, "declared_scene_count": len(declared_scenes),
            "missing_domains": missing, "planned_domains": sorted(plan_domains) if orders is not None else None,
            "mapped": not problems, "problems": problems,
            "limit": "No numeric coverage score: finite dev evidence and construction checks do not prove full benchmark reconstruction."}
