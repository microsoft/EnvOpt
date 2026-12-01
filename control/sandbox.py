"""Run an experiment command with only its own files mounted into Docker."""
from __future__ import annotations

import os
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from .container_transport import isolated_transport

IMAGE = "envopt-evolver:py311"
CLIENT_ENV = ("ENVOPT_BASE_URL", "ENVOPT_API_KEY",
              "ENVOPT_USER_BASE_URL", "ENVOPT_USER_API_KEY")


def command(root: Path, argv: list[str], *, url: str, token: str,
            round_id: str | None = None, image: str | None = None,
            coding_agent: bool = False, timeout_seconds: int | None = None) -> tuple[list[str], dict]:
    image = image or os.environ.get("ENVOPT_EVOLVER_IMAGE", IMAGE)
    checked = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
    if checked.returncode:
        raise RuntimeError(f"Missing sandbox image {image}; build it with: "
                           "docker build -t envopt-evolver:py311 control")
    args = ["docker", "run", "--rm", "--init", "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}", "--network=host",
            "--workdir=/experiment", "--pids-limit=512",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m",
            "--mount", f"type=bind,src={root},dst=/experiment,readonly",
            "--tmpfs", "/experiment/.service:ro,mode=000,size=1m"]
    writable = ("env", "config", "notes") if coding_agent else ("out", "logs", "artifacts")
    for name in writable:
        args += ["--mount", f"type=bind,src={root / name},dst=/experiment/{name}"]
    if coding_agent:
        state = root / "logs" / "coding_agent_state"
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        args += ["--mount", f"type=bind,src={state},dst=/home/evolver/.codex"]
    if round_id is not None:
        for name in ("data", "analysis"):
            relative = f"rounds/{round_id}/{name}"
            args += ["--mount", f"type=bind,src={root / relative},dst=/experiment/{relative}"]
    env = dict(os.environ)
    values = {"ENVOPT_LAB": url, "ENVOPT_LAB_TOKEN": token,
              "ENVOPT_RUN_ID": root.name, "ENVOPT_RUN_ROOT": "/experiment",
              "PYTHONPATH": "/experiment/code", "GIT_OPTIONAL_LOCKS": "0",
              "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    if coding_agent:
        # non-coding phase receives the run-scoped Lab capability.
        values.pop("ENVOPT_LAB_TOKEN")
        values.pop("ENVOPT_LAB")
    for key in CLIENT_ENV:
        if key in os.environ:
            values[key] = os.environ[key]
    if round_id is not None:
        values["ENVOPT_ROUND"] = round_id
    for key, value in values.items():
        env[key] = value
        args += ["--env", key]
    args += [image]
    if coding_agent and timeout_seconds is not None:
        if type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ValueError("Coding-session timeout must be a positive integer")
        args += ["timeout", "--signal=TERM", "--kill-after=10s", str(timeout_seconds)]
    args += argv
    return args, env


def execute(root: Path, argv: list[str], *, log: Path | None = None, **kwargs) -> int:
    args, env = command(root, argv, **kwargs)
    urls = [kwargs['url'], 'http://127.0.0.1:8812/v1']
    urls += [env[key] for key in ('ENVOPT_BASE_URL', 'ENVOPT_USER_BASE_URL') if env.get(key)]
    with isolated_transport(args, urls, cleanup_dir=Path(root) / 'logs/container_cleanup') as args:
        return _execute(args, env, log=log, **kwargs)


def _execute(args, env, *, log=None, **kwargs):
    if log is None:
        return subprocess.run(args, env=env).returncode
    with log.open("a", buffering=1) as output:
        started = time.monotonic()
        process = subprocess.Popen(args, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        completed, failed = False, False
        last_error, terminal_error = "", ""
        try:
            for line in process.stdout:
                output.write(line)
                if not kwargs.get("coding_agent"):
                    sys.stdout.write(line)
                if kwargs.get("coding_agent"):
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("type") == "item.completed" and event.get("item", {}).get("type") == "agent_message":
                        print("EVOLVER " + event["item"].get("text", "")[:800], flush=True)
                    elif event.get("type") in ("error", "turn.failed"):
                        print("EVOLVER " + line.strip(), flush=True)
                    completed |= event.get("type") == "turn.completed"
                    failed |= event.get("type") == "turn.failed"
                    if event.get("type") == "turn.failed":
                        terminal_error = json.dumps(event)
                    elif event.get("type") == "error":
                        last_error = json.dumps(event)
                    elif event.get("type") in ("item.completed", "turn.completed"):
                        last_error = ""  # A recovered retry must not classify a later code failure.
            code = process.wait()
            deadline = kwargs.get("timeout_seconds")
            timed_out = code == 124 or (code == 137 and deadline is not None
                                        and time.monotonic() - started >= deadline)
            if kwargs.get("coding_agent") and timed_out:
                output.write("Coding session exceeded its bounded process deadline.\n")
                return 124
            if kwargs.get("coding_agent") and (not completed or failed):
                output.write("Coding session has no successful turn.completed event.\n")
                if re.search(r"(?i)(?:http|status(?: code)?)[^\d]{0,12}(?:429|5\d\d)|"
                             r"rate[ _-]limit(?:[ _-]exceeded)?|too many requests|"
                             r"model.{0,40}(?:unavailable|not found)|upstream.{0,40}(?:unavailable|error)",
                             terminal_error or last_error):
                    return 75
                return code or 1
            return code
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
