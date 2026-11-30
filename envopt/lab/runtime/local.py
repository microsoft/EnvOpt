"""Single-machine command execution used by the RL runner."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def remote_run(host: str, cmd: str, cfg=None, timeout: float | None = None,
               check: bool = False, retries: int = 1, deadline: float | None = None):
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode:
        raise RuntimeError(f"command failed rc={proc.returncode}: {proc.stderr[-1000:]}")
    return proc


def push_file(host: str, local_path: Path, target: str, cfg=None, timeout=None) -> None:
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local_path, target)


def push_tree(host: str, local_path: Path, target: str, cfg=None, timeout=None) -> None:
    shutil.copytree(local_path, target, symlinks=True, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git", "__pycache__", ".service", "*.pyc"))


def pull_file(host: str, source: str, local_path: Path, cfg=None, timeout=None) -> None:
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, local_path)
