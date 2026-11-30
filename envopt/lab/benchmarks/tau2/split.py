"""Deterministic domain and task-feature stratification, independent of scores."""
from __future__ import annotations

import hashlib
import json
import random
import math
import re
from collections import Counter
from pathlib import Path

_DATA = Path.home() / "benchmark-sources" / "tau2-bench" / "data" / "tau2" / "domains"
_DOMAINS = ["airline", "retail", "telecom"]
SPLIT_PROTOCOL = "domain_task_features_v2"


def _domains_dir(data_dir: Path | None) -> Path:
    if data_dir is None:
        return _DATA
    data_dir = Path(data_dir)
    direct = data_dir / "domains"
    nested = data_dir / "tau2" / "domains"
    return direct if direct.is_dir() else nested


def _base_task_ids(domain: str, data_dir: Path | None = None) -> list[str]:
    split = json.loads((_domains_dir(data_dir) / domain / "split_tasks.json").read_text())
    base = split.get("base")
    if not isinstance(base, list):
        raise ValueError(f"{domain}: no 'base' split list found")
    return [str(task_id) for task_id in base]


def split_fingerprint(domains: list[str], data_dir: Path | None = None) -> str:
    digest = hashlib.sha256()
    digest.update(SPLIT_PROTOCOL.encode())
    root = _domains_dir(data_dir)
    for domain in sorted(domains):
        for filename in ("split_tasks.json", "tasks.json"):
            path = root / domain / filename
            if not path.is_file():
                raise FileNotFoundError(f"tau2 split data missing for {domain}: {path}")
            digest.update((domain + "/" + filename).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def task_features(domain: str, task: dict) -> tuple[str, ...]:
    """Use benchmark task annotations, never student outcomes or trajectories.

    Airline/retail tasks may require several business operations. Lookup-only
    and no-prescribed-action cases stay explicit rather than being discarded.
    Telecom IDs specify the issue family and simulator persona directly.
    These labels describe annotated requirements, not measured difficulty.
    """
    if domain == "telecom":
        identity = str(task["id"])
        issue = re.match(r"\[([^]]+)\]", identity)
        persona = re.search(r"\[PERSONA:([^]]+)\]", identity)
        if not issue or not persona:
            raise ValueError("Telecom base task lacks its issue/persona labels")
        return ("issue:" + issue.group(1), "persona:" + persona.group(1))
    actions = {a["name"] for a in (task.get("evaluation_criteria") or {}).get("actions") or []}
    business = sorted(a for a in actions if not a.startswith(("get_", "find_", "search_")) and a != "calculate")
    if not actions:
        return ("requirement:no_prescribed_action",)
    if not business:
        return ("requirement:lookup_only",)
    return tuple("operation:" + action for action in business)


def base_features(domain: str, data_dir: Path | None = None) -> dict[str, tuple[str, ...]]:
    ids = _base_task_ids(domain, data_dir)
    tasks = json.loads((_domains_dir(data_dir) / domain / "tasks.json").read_text())
    by_id = {str(task["id"]): task for task in tasks}
    if len(ids) != len(set(ids)) or len(tasks) != len(by_id) or not set(ids) <= by_id.keys():
        raise ValueError(f"{domain}: duplicate or missing base task definitions")
    return {identity: task_features(domain, by_id[identity]) for identity in sorted(ids)}


def _partition(features: dict[str, tuple[str, ...]], cut: int, seed: str) -> tuple[list[str], list[str]]:
    """Two-fold iterative multilabel stratification with exact fold sizes."""
    rng = random.Random(seed)
    ids = sorted(features)
    rng.shuffle(ids)
    rank = {identity: i for i, identity in enumerate(ids)}
    remaining = set(ids)
    totals = Counter(label for labels in features.values() for label in labels)
    wanted = [{label: count * size / len(ids) for label, count in totals.items()}
              for size in (cut, len(ids)-cut)]
    capacity = [cut, len(ids)-cut]
    folds = [[], []]
    while remaining:
        counts = Counter(label for identity in remaining for label in features[identity])
        least = min(counts.values())
        label = rng.choice(sorted(k for k, count in counts.items() if count == least))
        candidates = sorted((i for i in remaining if label in features[i]), key=rank.get)
        for identity in candidates:
            available = [side for side in (0, 1) if capacity[side] > 0]
            best = max((wanted[side][label], capacity[side]) for side in available)
            choices = [side for side in available if (wanted[side][label], capacity[side]) == best]
            side = rng.choice(choices)
            folds[side].append(identity)
            capacity[side] -= 1
            for feature in features[identity]:
                wanted[side][feature] -= 1
            remaining.remove(identity)
    selected = set(folds[0])
    observed = Counter(label for identity in selected for label in features[identity])
    bounds = {label: (math.floor(count * cut / len(ids)), math.ceil(count * cut / len(ids)))
              for label, count in totals.items()}
    def penalty(label, count):
        low, high = bounds[label]
        return max(low-count, 0, count-high) ** 2
    while True:
        best, change = 0, None
        for left in sorted(selected):
            for right in sorted(set(ids)-selected):
                delta = Counter(features[right])
                delta.subtract(features[left])
                improvement = sum(penalty(k, observed[k]+v)-penalty(k, observed[k]) for k, v in delta.items())
                if improvement < best:
                    best, change = improvement, (left, right, delta)
        if change is None:
            break
        left, right, delta = change
        selected.remove(left)
        selected.add(right)
        observed.update(delta)
    folds = [list(selected), list(set(ids)-selected)]
    return sorted(folds[0]), sorted(folds[1])


def make_split(seed: int = 1234, eval_frac: float = 0.5,
               data_dir: Path | None = None,
               domains: list[str] | None = None,
               ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    eval_split: dict[str, list[str]] = {}
    test_split: dict[str, list[str]] = {}
    if not math.isfinite(eval_frac) or not 0 < eval_frac < 1:
        raise ValueError("eval_frac must be between zero and one")
    for domain in sorted(domains or _DOMAINS):
        features = base_features(domain, data_dir)
        task_ids = sorted(features)
        if len(task_ids) < 2:
            raise ValueError(
                f"{domain}: at least two base tasks are required for a held-out split")
        cut = min(max(round(len(task_ids) * eval_frac), 1), len(task_ids) - 1)
        eval_split[domain], test_split[domain] = _partition(features, cut, f"{seed}:{domain}")
    return eval_split, test_split
