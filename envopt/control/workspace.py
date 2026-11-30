"""Host-owned run creation, independent Git history, and serial execution."""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from . import sandbox, versioning

HERE = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("ENVOPT_RUNS_ROOT", str(HERE / "runs"))).resolve()
FORMAT = "envopt.run.v2"
CODE = ("generation", "evolution", "cli.py", "labclient.py")
EDITABLE = ("code", "env", "config", "notes")
BEIJING = timezone(timedelta(hours=8))


def now() -> str:
    return datetime.now(BEIJING).isoformat(timespec="seconds")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def copy_inputs(src: Path, dst: Path) -> None:
    """Copy ordinary files only. No outside links, shared inodes or sync hooks."""
    if src.is_symlink():
        raise ValueError(f"Input symlinks are not supported: {src}")
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for item in sorted(src.iterdir()):
            if item.name in ("__pycache__", ".git", ".service") or item.suffix == ".pyc":
                continue
            copy_inputs(item, dst / item.name)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


@dataclass(frozen=True)
class Run:
    root: Path

    @property
    def code(self) -> Path:
        return self.root / "code"

    @property
    def env(self) -> Path:
        return self.root / "env"

    @property
    def out(self) -> Path:
        return self.root / "out"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def meta(self) -> dict:
        return json.loads((self.root / "run.json").read_text())

    def note(self, **fields) -> None:
        write_json(self.root / "run.json", {**self.meta, **fields})

    def __str__(self) -> str:
        return str(self.root)


def open_(rid: str) -> Run:
    root = (Path(rid) if Path(rid).is_absolute() else RUNS / rid).resolve()
    if root.parent != RUNS.resolve() or not (root / "run.json").is_file():
        raise ValueError("Not a marked run directly under EnvOpt runs/")
    return Run(root)


def listing() -> list[Run]:
    return [Run(p) for p in sorted(RUNS.iterdir()) if (p / "run.json").is_file()] \
        if RUNS.is_dir() else []


def new(name: str = "", *, note: str = "", from_: str = "", benchmark: str = "",
        environments: Path | None = None, empty_bank: bool = False) -> Run:
    if name and not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("run name may contain letters, digits, underscores and hyphens")
    parent = open_(from_) if from_ else None
    if empty_bank and (parent or environments is not None):
        raise ValueError("Choose an empty bank or explicit inherited/seed inputs")
    if parent and environments is not None:
        raise ValueError("Choose inherited run inputs or a starter environment bank, not both")
    if environments is not None and (not Path(environments).is_dir() or not any(Path(environments).glob("*.py"))):
        raise ValueError("A nonempty complete-environment seed bank is required")
    if parent and parent.meta.get("format") != FORMAT:
        raise ValueError("--from requires a v2 run; legacy runs remain untouched and readable")
    launched = datetime.now(BEIJING)
    rid = launched.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    if name:
        rid += "-" + name
    root = RUNS / rid
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name_ in (*EDITABLE, "examples", "evolve_context", "out", "rounds", "logs", "artifacts", ".service"):
        (root / name_).mkdir()
    code_source = parent.code if parent else HERE
    for item in CODE:
        copy_inputs(code_source / item, root / "code" / item)
    if parent:
        copy_inputs(parent.env, root / "env")
    elif environments is not None:
        environments = Path(environments)
        if not environments.is_dir() or not any(environments.glob("*.py")):
            raise ValueError("A nonempty complete-environment seed bank is required")
        copy_inputs(environments, root / "env/bank")
        write_json(root / "env/seed_manifest.json", {"benchmark": benchmark,
            "kind": "complete_environments", "files": sorted(p.name for p in environments.glob("*.py"))})
    elif empty_bank:
        (root / "env/bank").mkdir()
        write_json(root / "env/seed_manifest.json", {"benchmark": benchmark, "kind": "empty", "files": []})
    else:
        manifest = json.loads((HERE / "seed/benchmarks.json").read_text())
        if benchmark and benchmark not in manifest:
            raise ValueError(f"No seed package for {benchmark}")
        selected = manifest[benchmark] if benchmark else sorted({w for names in manifest.values() for w in names})
        (root / "env/bank").mkdir()
        for world in selected:
            for path in (HERE / "seed/worlds").glob(world + ".*"):
                copy_inputs(path, root / "env/worlds" / path.name)
        write_json(root / "env/seed_manifest.json", {"benchmark": benchmark, "worlds": selected})
    copy_inputs(parent.root / "examples" if parent else HERE / "examples", root / "examples")
    copy_inputs(parent.root / "config" if parent else HERE / "configs", root / "config")
    if parent:
        copy_inputs(parent.root / "notes", root / "notes")
    (root / ".gitignore").write_text(
        "/run.json\n/rounds/\n/out/\n/logs/\n/artifacts/\n/.service/\n/evolve_context/\n"
        "__pycache__/\n*.pyc\n")
    token = root / ".service" / "token"
    token.write_text(secrets.token_urlsafe(32))
    token.chmod(0o600)
    source = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE,
                            capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=HERE,
                           capture_output=True, text=True).stdout.strip()
    run = Run(root)
    write_json(root / "run.json", {
        "format": FORMAT, "id": rid, "created": launched.isoformat(timespec="seconds"), "note": note,
        "timezone": "Asia/Shanghai",
        "source_commit": source, "source_dirty": bool(dirty),
        "from_run": parent.root.name if parent else None,
        "from_revision": versioning.revision(parent.root) if parent else None,
        "active_round": None,
        "seed_benchmark": benchmark,
    })
    run.note(initial_revision=versioning.initialize(root))
    return run


def begin_round(run: Run, note: str = "", *, iteration: int | None = None) -> dict:
    if run.meta.get("format") != FORMAT:
        raise ValueError("Round versioning requires a v2 run")
    for path in (run.root / ".service" / "jobs").glob("*.json"):
        if json.loads(path.read_text())["state"] not in ("done", "failed"):
            raise RuntimeError("Wait for this run's training/evaluation job to finish")
    existing = [int(p.name) for p in (run.root / "rounds").iterdir()
                if p.is_dir() and p.name.isdigit()]
    existing += [int(p.stem) for p in (run.root / '.service/rounds').glob('*.json') if p.stem.isdigit()]
    for path in (run.root / '.service/jobs').glob('*.json'):
        submission = str(json.loads(path.read_text()).get('round_id', ''))
        if submission.isdigit():
            existing.append(int(submission))
    rid = f"{max(existing, default=-1) + 1:03d}"
    revision = versioning.commit(run.root, f"Round {rid}: {note or 'generation inputs'}")
    directory = run.root / "rounds" / rid
    for name in ("data", "train", "eval", "analysis"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    manifest = {"id": rid, "revision": revision, "note": note,
                "created": now(), "jobs": []}
    if iteration is not None:
        manifest['iteration'] = iteration
    write_json(directory / "manifest.json", manifest)
    write_json(run.root / ".service" / "rounds" / f"{rid}.json", manifest)
    run.note(active_round=rid)
    return manifest


def _lab_url() -> str:
    if os.environ.get("ENVOPT_LAB"):
        return os.environ["ENVOPT_LAB"]
    path = Path(os.environ.get("ENVOPT_LAB_CONFIG", HERE / "lab" / "config.yaml"))
    cfg = yaml.safe_load(path.read_text()) or {}
    host = str(os.environ.get("ENVOPT_LAB_HOST", cfg.get("host", "127.0.0.1")))
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    port = int(os.environ.get("ENVOPT_LAB_PORT", cfg.get("port", 8977)))
    return f"http://{host}:{port}"


def _lab_health(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=2) as response:
            return json.loads(response.read())
    except Exception:
        return None


@contextmanager
def lab_service(run: Run):
    address = run.root / ".service/lab_address.json"
    saved = json.loads(address.read_text()) if address.is_file() else {}
    url = saved.get("url", "")
    health = _lab_health(url) if url else None
    if health and health.get("run") != str(run.root):
        health = None
    if not health:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
    process = None
    log = None
    try:
        if not health:
            log = (run.root / ".service" / "lab.log").open("a")
            environment = {**os.environ, "ENVOPT_ACTIVE_RUN": str(run.root),
                           "ENVOPT_LAB_HOST": "127.0.0.1", "ENVOPT_LAB_PORT": str(port)}
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", "lab.service"], cwd=HERE,
                env=environment, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
            for _ in range(60):
                if (_lab_health(url) or {}).get("run") == str(run.root):
                    write_json(address, {"url": url, "pid": process.pid})
                    break
                if process.poll() is not None:
                    raise RuntimeError(f"Lab failed to start; see {run.root / '.service/lab.log'}")
                time.sleep(0.5)
            else:
                raise RuntimeError("Lab did not become healthy")
        yield url
    finally:
        cleanup_pending = False
        if process is not None:
            from . import stage_budget
            bounded = stage_budget.fixed(run)
            end = time.monotonic() + 300
            while process.poll() is None:
                observation = _lab_health(url)
                busy = observation.get('busy') if observation is not None else bounded
                if not busy:
                    break
                if bounded and time.monotonic() >= end:
                    cleanup_pending = True
                    write_json(run.root / '.service/lab_cleanup_pending.json', {
                        'at': now(), 'pid': process.pid, 'url': url,
                        'reason': 'Owned Lab busy or unobservable after bounded 300-second settlement',
                        'action': 'Retain the existing owner and job for reconciliation; never kill or resubmit blindly',
                        'active_job': run.meta.get('evolution', {}).get('active_job')})
                    break
                time.sleep(2)
            if not cleanup_pending:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        if log:
            log.close()
        if cleanup_pending:
            raise stage_budget.StageBudgetExhausted(
                'Lab settlement exceeded 5 minutes; original owned job retained for reconciliation')


def run_command(run: Run, argv: list[str], *, editing: bool = False,
                coding_agent: bool = False, readonly_history: bool = False,
                log_path: Path | None = None, timeout_seconds: int | None = None) -> int:
    if not argv:
        raise ValueError("workspace run needs a command after --")
    if run.meta.get("format") != FORMAT:
        raise ValueError("Isolated execution requires a v2 run; legacy files are unchanged")
    versioning.validate(run.root)
    with lab_service(run) as url:
        for path in (run.root / ".service" / "jobs").glob("*.json"):
            if json.loads(path.read_text())["state"] not in ("done", "failed"):
                raise RuntimeError("Evolver stays paused until this run's lab job finishes")
        from .agent import IMAGE as coding_image
        started = time.time()
        code = None
        log_path = log_path or run.logs / (datetime.now(BEIJING).strftime("%Y%m%d-%H%M%S-")
                                          + secrets.token_hex(3) + ".log")
        if log_path.resolve().parent != run.logs.resolve():
            raise ValueError("Command logs belong directly in this run's logs directory")
        run.note(phase="editing" if editing or coding_agent else "executing")
        try:
            code = sandbox.execute(
                run.root, argv, url=url,
                token=(run.root / ".service" / "token").read_text().strip(),
                round_id=None if editing or coding_agent or readonly_history else run.meta.get("active_round"),
                image=coding_image if coding_agent else None, coding_agent=coding_agent,
                log=log_path, timeout_seconds=timeout_seconds)
        finally:
            run.note(phase="idle")
            record = {"stage": "coding" if coding_agent else "execution", "argv": argv[:3],
                      "log": str(log_path.relative_to(run.root)),
                      "started_epoch": started, "finished": now(), "seconds": time.time() - started,
                      "exit_code": code, "round": run.meta.get("active_round")}
            with (run.root / ".service/timing.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        while any(json.loads(path.read_text())["state"] not in ("done", "failed")
                  for path in (run.root / ".service" / "jobs").glob("*.json")):
            time.sleep(2)
        return code


def evolve(run: Run, *, iterations: int, evolver: list[str], round_command: list[str]) -> None:
    """A command-level serial loop; the experiment owns the model/strategy.

    Each Evolver command is one edit session (it may resume its own saved
    conversation). It exits before the generation/train/eval command begins.
    No agent process remains alive to edit inputs during training.
    """
    if iterations < 1 or not evolver or not round_command:
        raise ValueError("evolve requires positive iterations and both commands")
    with lab_service(run):
        for _ in range(iterations):
            if run_command(run, evolver, editing=True):
                raise RuntimeError("Evolver command failed; iteration stopped")
            manifest = begin_round(run, "automatic evolution iteration")
            code = run_command(run, round_command)
            directory = run.root / "rounds" / manifest["id"]
            current = json.loads((directory / "manifest.json").read_text())
            failed_jobs = [j for j in current["jobs"] if j["state"] == "failed"]
            current.update(exit_code=code, finished=now(),
                           state="failed" if code or failed_jobs else "done")
            write_json(run.root / ".service/rounds" / f"{manifest['id']}.json", current)
            write_json(directory / "manifest.json", current)
            if code or failed_jobs:
                raise RuntimeError(f"Round {manifest['id']} failed; inspect its results before resuming")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    create = sub.add_parser("new")
    create.add_argument("--name", default="")
    create.add_argument("--note", default="")
    create.add_argument("--from", dest="from_", default="")
    sub.add_parser("list")
    show = sub.add_parser("show")
    show.add_argument("id")
    for name in ("run", "round"):
        action = sub.add_parser(name)
        if name == "round":
            action.add_argument("--note", default="")
        action.add_argument("id")
        action.add_argument("argv", nargs=argparse.REMAINDER)
    loop = sub.add_parser("evolve")
    loop.add_argument("id")
    loop.add_argument("--iterations", required=True, type=int)
    loop.add_argument("--evolver", required=True, help="command for one Evolver edit session")
    loop.add_argument("--round-command", required=True, help="generation + blocking train/eval command")
    args = parser.parse_args()
    if args.cmd == "new":
        print(new(args.name, note=args.note, from_=args.from_))
    elif args.cmd == "list":
        for run in listing():
            print(run.root.name, run.meta.get("note", ""))
    elif args.cmd == "show":
        print(json.dumps(open_(args.id).meta, ensure_ascii=False, indent=2))
    elif args.cmd == "evolve":
        evolve(open_(args.id), iterations=args.iterations,
               evolver=shlex.split(args.evolver), round_command=shlex.split(args.round_command))
    else:
        run = open_(args.id)
        if args.cmd == "round":
            print(json.dumps(begin_round(run, args.note), ensure_ascii=False))
        argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
        if argv:
            raise SystemExit(run_command(run, argv))
        if args.cmd == "run":
            parser.error("run requires a command after --")


if __name__ == "__main__":
    main()
