"""One ordinary Git repository per run; no shared metadata or object store."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

TRACKED = ("code", "env", "config", "notes", "examples", ".gitignore")


def git(root: Path, *args: str, check: bool = True, text: bool = True) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null",
               GIT_CONFIG_SYSTEM="/dev/null", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(
        ["git", "-C", str(root), "-c", "core.hooksPath=/dev/null",
         "-c", "user.name=EnvOpt", "-c", "user.email=envopt@local",
         "-c", "commit.gpgsign=false", *args],
        env=env, capture_output=True, text=text, check=check)


def validate(root: Path) -> None:
    metadata = root / ".git"
    if not metadata.is_dir() or metadata.is_symlink():
        raise ValueError("run needs its own .git directory; linked worktrees are not supported")
    if (metadata / "commondir").exists() or (metadata / "objects/info/alternates").exists():
        raise ValueError("run Git must not share an object store")
    if any(path.is_symlink() for path in metadata.rglob("*")):
        raise ValueError("run Git metadata must not contain symlinks")
    top = Path(git(root, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
    actual = Path(git(root, "rev-parse", "--absolute-git-dir").stdout.strip()).resolve()
    if top != root.resolve() or actual != metadata.resolve():
        raise ValueError("Git resolved outside this run")


def revision(root: Path, *, clean: bool = False) -> str:
    validate(root)
    if clean and git(root, "status", "--porcelain", "--", "code", "env", "config").stdout:
        raise ValueError("Generation inputs changed; begin a new round before training")
    return git(root, "rev-parse", "HEAD").stdout.strip()


def commit(root: Path, message: str) -> str:
    validate(root)
    for name in TRACKED:
        path = root / name
        if not path.exists():
            continue
        entries = [path, *path.rglob("*")] if path.is_dir() else [path]
        if any(item.is_symlink() for item in entries):
            raise ValueError(f"Run input {name} must contain ordinary files, not symlinks")
    git(root, "add", "-A", "--", *(name for name in TRACKED if (root / name).exists()))
    git(root, "commit", "--allow-empty", "-m", message)
    return revision(root)


def initialize(root: Path) -> str:
    if (root / ".git").exists():
        raise ValueError("Refusing to reuse an existing Git repository")
    git(root, "init", "--template=")
    git(root, "symbolic-ref", "HEAD", "refs/heads/main")
    return commit(root, "Initial EnvOpt run inputs")
