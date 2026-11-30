"""Locate this code's run; all generation outputs belong to that run."""
from __future__ import annotations

import json
from pathlib import Path


def run_root(required: bool = True) -> Path | None:
    root = Path(__file__).resolve().parents[2]
    if (root / "run.json").is_file() and (root / "code" / "generation").is_dir():
        return root
    if required:
        raise RuntimeError("Generation requires a run-local copy; use workspace.py new/run")
    return None


def environment() -> Path:
    root = run_root(required=False)
    return root / "env" if root else Path(__file__).resolve().parents[1] / "seed"


def round_dir() -> Path:
    root = run_root()
    active = json.loads((root / "run.json").read_text()).get("active_round")
    if active is None:
        return root / "out"
    return root / "rounds" / str(active) / "data"


def output_path(path: str | Path | None = None) -> Path:
    root = run_root()
    target = Path(path).resolve() if path else round_dir().resolve()
    try:
        relative = target.relative_to(root)
    except ValueError:
        raise ValueError("Generation output must stay inside the current run") from None
    if not relative.parts or relative.parts[0] not in ("out", "rounds", "artifacts", "logs", "notes"):
        raise ValueError("Generation outputs belong in out/, rounds/, artifacts/, logs/ or notes/")
    return target
