"""Independent SFT, RL and evaluation jobs, plus train/eval convenience calls.

This is the whole of what a round sees of training and evaluation: a path goes
out, a score comes back. The service that does the work lives outside the round
and is not snapshotted into it -- see `lab/service.py` for why -- so this is a
stub over HTTP and nothing else. No API key, no import of
the training stack.

    from labclient import sft_train, evaluate
    trained = sft_train("../artifacts/train.jsonl", tag="v47")
    r = evaluate(trained, benchmark="tau2")
    r["metrics"]      # {"overall": .., "telecom": .., ...}
    r["traces"]       # directory of per-task trajectories
    r["checkpoint"]   # a run-scoped checkpoint handle

Blocks for as long as the job takes -- a tau2 round is roughly forty minutes --
and polls rather than holding a request open, so a dropped connection loses
nothing. `wait=False` returns the job id instead, for a caller that wants to do
something else meanwhile and `poll()` later.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
import urllib.error
import urllib.request

LAB = os.environ.get("ENVOPT_LAB", "http://127.0.0.1:8977")
DONE = {"done", "failed"}


class LabError(RuntimeError):
    pass


def _call(path: str, body: dict | None = None) -> dict:
    url = f"{LAB}{path}"
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if os.environ.get("ENVOPT_LAB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["ENVOPT_LAB_TOKEN"]
        headers["X-EnvOpt-Run"] = os.environ["ENVOPT_RUN_ID"]
    req = urllib.request.Request(
        url, method="POST" if body is not None else "GET",
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise LabError(f"{url}: {e.code} {e.read().decode()[:300]}") from None
    except urllib.error.URLError as e:
        raise LabError(
            f"cannot reach the lab at {LAB} ({e.reason}). "
            "The host workspace controller owns service startup and credentials.") from None


def submit(data: str, *, tag: str = "", benchmark: str | None = None,
           epochs: int | None = None, pods: int | None = None, out: str = "",
           baseline: bool = False, trainer: str = "sft",
           resume_job: str = "", operation: str | None = None,
           checkpoint: str = "", source_job: str = "") -> str:
    """Hand over a corpus. Returns the job id.

    Paths are resolved here. The service runs in its own directory and a
    relative path means something different there -- the first attempt at this
    resolved `../artifacts/train.jsonl` against the service's cwd and reported
    a file that had never existed.
    """
    data = Path(data).resolve()
    out = str(Path(out).resolve()) if out else ""
    job = _call("/jobs", {"data": str(data), "tag": tag, "benchmark": benchmark,
                          "epochs": epochs, "pods": pods, "out": out,
                          "baseline": baseline, "trainer": trainer,
                          "resume_job": resume_job, "operation": operation,
                          "checkpoint": checkpoint, "source_job": source_job})
    return job["id"]


def poll(job_id: str) -> dict:
    return _call(f"/jobs/{job_id}")


def _result(jid: str, *, wait: bool, every: int, on_state) -> dict:
    """Shared polling; a failed measurement is never presented as a score."""
    if not wait:
        return {"id": jid, "state": "queued"}
    seen = ""
    while True:
        job = poll(jid)
        if job.get("state") != seen:
            seen = job.get("state", "")
            (on_state or (lambda s, j: print(f"  lab: {s}", flush=True)))(seen, job)
        if seen in DONE:
            break
        time.sleep(every)
    if job["state"] == "failed":
        raise LabError(f"{job.get('error')}\n{job.get('traceback', '')}")
    return job


def sft_train(data: str, *, tag: str = "", benchmark: str | None = None,
              epochs: int | None = None, pods: int | None = None, out: str = "",
              wait: bool = True, every: int = 60, on_state=None) -> dict:
    """Only train; return a checkpoint, without metrics or eval dependencies.

    With no benchmark, use lab/sft_config.yaml. ``benchmark`` optionally selects
    an existing benchmark's SFT preset (e.g. BFCL's template and epochs); it
    does not run that benchmark or require its evaluation environment.
    """
    jid = submit(data, tag=tag, benchmark=benchmark, epochs=epochs,
                 pods=pods, out=out, operation="sft_train")
    return _result(jid, wait=wait, every=every, on_state=on_state)


def rl_train(tasks: str, *, tag: str = "", pods: int | None = None,
             out: str = "", wait: bool = True, every: int = 60,
             on_state=None, resume_job: str = "") -> dict:
    """Only online Slime training; return HF and optimizer checkpoint handles."""
    jid = submit(tasks, tag=tag, pods=pods, out=out, trainer="rl",
                 operation="rl_train", resume_job=resume_job)
    return _result(jid, wait=wait, every=every, on_state=on_state)


def evaluate(checkpoint: str | dict, *, run_marker: str | None = None,
             tag: str = "", benchmark: str | None = None,
             pods: int | None = None, out: str = "", wait: bool = True,
             every: int = 60, on_state=None) -> dict:
    """Only evaluate a lab-produced checkpoint. Accept a result or job handle.

    A full training result supplies its run marker; otherwise ``run_marker``
    defaults to ENVOPT_RUN_ROOT/run.json. The service resolves the checkpoint
    from its private job registry and verifies it belongs to that run.
    """
    source_job = ""
    if isinstance(checkpoint, dict):
        source_job = checkpoint["id"]
        if run_marker is None and checkpoint.get("run"):
            run_marker = str(Path(checkpoint["run"]) / "run.json")
        checkpoint = ""
    elif "/" not in checkpoint:
        source_job, checkpoint = checkpoint, ""
    marker = run_marker or str(Path(os.environ.get("ENVOPT_RUN_ROOT", "..")) / "run.json")
    jid = submit(marker, tag=tag, benchmark=benchmark,
                 pods=pods, out=out, operation="evaluate",
                 checkpoint=checkpoint, source_job=source_job)
    return _result(jid, wait=wait, every=every, on_state=on_state)


def sft_train_eval(data: str, *, tag: str = "", benchmark: str | None = None,
                   epochs: int | None = None, pods: int | None = None,
                   out: str = "", wait: bool = True, every: int = 60,
                   on_state=None) -> dict:
    """Compose SFT then evaluation."""
    jid = submit(data, tag=tag, benchmark=benchmark, epochs=epochs,
                 pods=pods, out=out, operation="sft_train_eval")
    return _result(jid, wait=wait, every=every, on_state=on_state)


def rl_train_eval(tasks: str, *, tag: str = "", benchmark: str | None = None,
                  pods: int | None = None, out: str = "", wait: bool = True,
                  every: int = 60, on_state=None, resume_job: str = "") -> dict:
    """Compose online Slime training then the ordinary benchmark evaluation."""
    jid = submit(tasks, tag=tag, benchmark=benchmark, pods=pods, out=out,
                 trainer="rl", resume_job=resume_job, operation="rl_train_eval")
    return _result(jid, wait=wait, every=every, on_state=on_state)


def sft_eval(data: str, **kwargs) -> dict:
    """Deprecated name for sft_train_eval; old run clients remain supported."""
    warnings.warn("sft_eval is renamed to sft_train_eval", DeprecationWarning,
                  stacklevel=2)
    return sft_train_eval(data, **kwargs)


def rl_eval(tasks: str, **kwargs) -> dict:
    """Deprecated name for rl_train_eval; this still trains then evaluates."""
    warnings.warn("rl_eval is renamed to rl_train_eval", DeprecationWarning,
                  stacklevel=2)
    return rl_train_eval(tasks, **kwargs)


def base_eval(run_marker: str | None = None, *, tag: str = "base",
              benchmark: str | None = None, pods: int | None = None,
              out: str = "", wait: bool = True, every: int = 60,
              on_state=None) -> dict:
    """Score the benchmark's configured base model without training it.

    ``run_marker`` is only an ownership marker: the lab still requires every
    request and output to belong to one marked EnvOpt run.  The checkpoint is
    taken from the benchmark's frozen ``sft.model_dir``; callers cannot supply
    an arbitrary privileged path.
    """
    marker = run_marker or str(Path(os.environ.get("ENVOPT_RUN_ROOT", "..")) / "run.json")
    jid = submit(marker, tag=tag, benchmark=benchmark, pods=pods, out=out,
                 baseline=True, operation="evaluate")
    return _result(jid, wait=wait, every=every, on_state=on_state)
