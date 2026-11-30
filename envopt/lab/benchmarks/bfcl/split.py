"""Deterministic category-stratified split of BFCL cases."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from bfcl_eval.constants.category_mapping import ALL_CATEGORIES, TEST_COLLECTION_MAPPING

_UPSTREAM_ROOT = Path(os.environ.get(
    "BFCL_HOME", str(Path.home() / "benchmark-sources" / "bfcl")))
_DEFAULT_DATA = _UPSTREAM_ROOT / "bfcl_eval" / "data"
_SPECIAL_PREFIXES = ("memory_", "web_search_")


def expand_categories(categories: list[str]) -> list[str]:
    """Expand BFCL collection aliases into the exact native leaf categories."""
    expanded: set[str] = set()
    for category in categories:
        if category in TEST_COLLECTION_MAPPING:
            expanded.update(TEST_COLLECTION_MAPPING[category])
        elif category in ALL_CATEGORIES:
            expanded.add(category)
        else:
            raise ValueError(f"unknown BFCL category or collection: {category}")
    return sorted(expanded)


def _source_path(category: str, data_root: Path) -> Path:
    if category.startswith("memory_"):
        return data_root / "BFCL_v4_memory.json"
    if category.startswith("web_search_"):
        return data_root / "BFCL_v4_web_search.json"
    return data_root / f"BFCL_v4_{category}.json"


def _load_jsonl_ids(path: Path) -> list[str]:
    case_ids = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            case_ids.append(str(json.loads(line)["id"]))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"invalid BFCL data row in {path}: {exc}") from exc
    return case_ids


def _load_native_ids(categories: list[str], data_root: Path) -> dict[str, list[str]]:
    """Use BFCL's loader for categories whose IDs are synthesized at runtime."""
    script = """
import json
import sys
from bfcl_eval.utils import load_dataset_entry
categories = json.loads(sys.argv[1])
print(json.dumps({category: [str(row[\"id\"]) for row in load_dataset_entry(category)]
                  for category in categories}))
"""
    with tempfile.TemporaryDirectory(prefix="bfcl-split-") as project_root:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(_UPSTREAM_ROOT), env.get("PYTHONPATH", "")])
        env["BFCL_PROJECT_ROOT"] = project_root
        env["BFCL_DATA_ROOT"] = str(data_root)
        result = subprocess.run(
            [sys.executable, "-c", script, json.dumps(categories)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"BFCL native split loader returned invalid JSON: {result.stdout[-500:]}") from exc
    return {str(key): [str(value) for value in values]
            for key, values in payload.items()}


def load_case_ids(categories: list[str], data_root: Path | None = None) -> dict[str, list[str]]:
    root = Path(data_root or _DEFAULT_DATA).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"BFCL data root not found: {root}")

    native = [category for category in categories
              if category == "format_sensitivity"
              or category.startswith(_SPECIAL_PREFIXES)]
    loaded = _load_native_ids(native, root) if native else {}
    for category in categories:
        if category in loaded:
            continue
        path = _source_path(category, root)
        if not path.is_file():
            raise FileNotFoundError(
                f"BFCL category data missing for {category}: {path}")
        loaded[category] = _load_jsonl_ids(path)
    for category, ids in loaded.items():
        if not ids:
            raise ValueError(f"BFCL category {category} resolved to zero cases")
        if len(ids) != len(set(ids)):
            raise ValueError(f"BFCL category {category} contains duplicate case IDs")
    return loaded


def split_fingerprint(categories: list[str], data_root: Path | None = None) -> str:
    """Hash the selected category inputs so stale split files cannot be reused."""
    root = Path(data_root or _DEFAULT_DATA).resolve()
    digest = hashlib.sha256()
    for category in expand_categories(categories):
        path = _source_path(category, root)
        if not path.is_file():
            raise FileNotFoundError(
                f"BFCL category data missing for {category}: {path}")
        digest.update(category.encode())
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def make_split(categories: list[str], seed: int = 1234,
               eval_frac: float = 0.5,
               data_root: Path | None = None) -> tuple[dict, dict]:
    leaves = expand_categories(categories)
    all_ids = load_case_ids(leaves, data_root)
    eval_split, test_split = {}, {}
    for category in leaves:
        case_ids = sorted(all_ids[category])
        random.Random(f"{seed}:{category}").shuffle(case_ids)
        cut = int(len(case_ids) * eval_frac)
        eval_split[category] = sorted(case_ids[:cut])
        test_split[category] = sorted(case_ids[cut:])
    return eval_split, test_split
