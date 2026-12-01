"""GPU hygiene: reap tagged EnvOpt processes, verify emptiness, fail closed.


Unknown GPU owners are never killed. Failed scans are never interpreted as idle.
"""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

OWNER = "envopt-lab-v1"


def _query(fields, kind):
    result = subprocess.run(
        ["nvidia-smi", "--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=20, check=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def snapshot():
    pids = sorted({int(line) for line in _query("pid", "compute-apps")})
    memory = [int(line) for line in _query("memory.used", "gpu")]
    if not memory:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return {"gpu_pids": pids, "memory_mib": memory}


def _identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(stat[1]), stat[19], stat[0]
    except (OSError, ValueError, IndexError):
        return None


def _owned(token, stale, pids=None):
    excluded = {os.getpid(), 1}
    parent = os.getpid()
    while parent > 1:
        identity = _identity(parent)
        if identity is None or identity[0] in excluded:
            break
        parent = identity[0]
        excluded.add(parent)
    owned = {}
    paths = Path("/proc").glob("[0-9]*/environ") if pids is None else (Path(f"/proc/{pid}/environ") for pid in pids)
    for path in paths:
        pid = int(path.parent.name)
        if pid in excluded:
            continue
        try:
            values = path.read_bytes().split(b"\0")
            if b"ENVOPT_GPU_CLEANUP=1" in values:
                continue
            tagged = ("ENVOPT_GPU_OWNER=" + OWNER).encode() in values
            current = ("ENVOPT_GPU_LEASE=" + token).encode() in values
            legacy = any(v.startswith(b"ENVOPT_RL_JOB_TAG=") and v.split(b"=", 1)[1] for v in values)
            identity = _identity(pid)
            if identity and identity[2] != "Z" and ((tagged and (stale or current)) or (stale and legacy)):
                owned[pid] = identity[1]
        except OSError:
            pass
    return owned


def clean(token, *, stale=False, check_only=False, memory_limit=1024):
    record = {"started_epoch": time.time(), "stale_recovery": stale, "signals": []}
    try:
        record["before"] = snapshot()
        if not check_only:
            for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
                owned = _owned(token, stale)
                for pid, started in owned.items():
                    if _owned(token, stale, [pid]).get(pid) != started:
                        continue
                    try:
                        os.kill(pid, sig)
                        record["signals"].append({"pid": pid, "signal": sig.name})
                    except ProcessLookupError:
                        pass
                deadline = time.monotonic() + grace
                while _owned(token, stale) and time.monotonic() < deadline:
                    time.sleep(0.25)
        deadline = time.monotonic() + 10
        while True:
            record["after"] = snapshot()
            record["remaining_owned"] = list(_owned(token, stale)) if not check_only else []
            record["clean"] = (not record["after"]["gpu_pids"] and not record["remaining_owned"]
                               and max(record["after"]["memory_mib"]) <= memory_limit)
            if record["clean"] or time.monotonic() >= deadline:
                break
            time.sleep(1)
        if not record["clean"]:
            record["error"] = "GPU not empty or owned processes remain; unknown owners were not killed"
    except Exception as error:
        record.update(clean=False, error=f"{type(error).__name__}: {error}")
    record["finished_epoch"] = time.time()
    return record


def assert_local_empty(log_path: Path):
    record = clean("", check_only=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).write_text(json.dumps(record, indent=2))
    if not record["clean"]:
        raise RuntimeError(f"GPU preflight failed; see {log_path}")
