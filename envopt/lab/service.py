"""Local lab service: RL training and benchmark evaluation on this machine.

    python -m lab.service

Runs started by ``control.evolve`` submit jobs over HTTP. Jobs run one at a time
because they use all local GPUs.
"""
from __future__ import annotations

import copy
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tempfile
import traceback
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ENVOPT = HERE.parent
RUNS = Path(os.environ.get("ENVOPT_RUNS_ROOT", str(ENVOPT / "runs"))).resolve()
ACTIVE_RUN = Path(os.environ["ENVOPT_ACTIVE_RUN"]).resolve() if os.environ.get("ENVOPT_ACTIVE_RUN") else None

SERVICE_CONFIG = Path(os.environ.get("ENVOPT_LAB_CONFIG", HERE / "config.yaml"))
SERVICE = yaml.safe_load(SERVICE_CONFIG.read_text()) or {}
HOST = str(os.environ.get("ENVOPT_LAB_HOST", SERVICE.get("host", "127.0.0.1")))
PORT = int(os.environ.get("ENVOPT_LAB_PORT", SERVICE.get("port", 8977)))
DEFAULT_PODS = int(SERVICE.get("default_pods", 1))
DEFAULT_BENCHMARK = str(SERVICE.get("default_benchmark", ""))
BENCHMARKS_ROOT = (HERE / SERVICE.get("benchmarks_dir", "benchmarks")).resolve()
RL_CONFIG = (HERE / SERVICE.get("rl_config", "rl/config.yaml")).resolve()
SFT_CONFIG = (HERE / SERVICE.get("sft_config", "sft_config.yaml")).resolve()


def _expand(value):
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return os.path.expandvars(value) if isinstance(value, str) else value


def _benchmarks() -> list[str]:
    return sorted(p.name for p in BENCHMARKS_ROOT.iterdir()
                  if p.is_dir() and (p / "config.yaml").is_file()
                  and not (yaml.safe_load((p / "config.yaml").read_text()) or {}).get("operator_only"))


@contextmanager
def _benchmark_environment(benchmark: str):
    """Apply the benchmark config's environment block; existing variables win."""
    root = BENCHMARKS_ROOT / benchmark
    cfg = yaml.safe_load((root / "config.yaml").read_text()) or {}
    values = cfg.get("environment") or {}
    before: dict[str, str | None] = {}
    try:
        for key, raw in values.items():
            key = str(key)
            before[key] = os.environ.get(key)
            if key in os.environ:
                continue
            value = os.path.expandvars(str(raw)).format(
                benchmark_dir=root, lab_dir=HERE, envopt_dir=ENVOPT)
            os.environ[key] = value
        yield
    finally:
        for key, old in before.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _lab_env() -> None:
    for key, raw in (SERVICE.get("environment") or {}).items():
        value = os.path.expandvars(str(raw)).format(lab_dir=HERE, envopt_dir=ENVOPT)
        os.environ.setdefault(str(key), value)


_jobs: dict[str, dict] = {}
_lock = threading.Lock()          # one job at a time; the GPUs are exclusive
_jobs_lock = threading.RLock()    # HTTP submission and registry snapshots
TRAIN_OPERATIONS = {"sft_train", "rl_train", "sft_train_eval", "rl_train_eval"}
EVAL_OPERATIONS = {"evaluate", "sft_train_eval", "rl_train_eval"}


def _save_job(job: dict) -> None:
    """Private service records belong to the run, outside the Evolver view."""
    directory = Path(job["run"]) / ".service" / "jobs"
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".{job['id']}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(job, indent=2))
    temporary.replace(directory / f"{job['id']}.json")


def _load_jobs() -> None:
    """Restore completed stages after workspace.run restarts the lab."""
    with _jobs_lock:
        paths = (list((ACTIVE_RUN / ".service/jobs").glob("*.json")) if ACTIVE_RUN else
                 [*RUNS.glob("*/.service/jobs/*.json"), *(HERE / ".jobs").glob("*.json")])
        for path in paths:
            job = json.loads(path.read_text())
            if job.get("id") != path.stem or _run_root(Path(job["run"])) is None:
                continue
            if job["state"] not in ("done", "failed"):
                if ACTIVE_RUN is None:
                    continue  # A shared registry cannot diagnose another process's live job.
                job["state"] = "failed"
                job["error"] = "Lab restarted before this job finished"
                _save_job(job)
                _record_round(job)
            _jobs[job["id"]] = job


def _public_job(job: dict) -> dict:
    """The run-facing result: handles and local artifacts, no host diagnostics."""
    fields = ("id", "state", "operation", "trainer", "benchmark", "tag", "records",
              "metrics", "train_min", "eval_min", "repeats", "repeats_by_target", "task_counts",
              "length_filter", "training_completed", "source_job", "resume_job",
              "round_id", "revision", "started", "rl_audit")
    result = {key: job[key] for key in fields if key in job}
    root = Path(job["run"])
    result["run"] = "/experiment"
    for key in ("data", "out", "traces"):
        if job.get(key):
            result[key] = str(Path("/experiment") / Path(job[key]).relative_to(root))
    if job.get("checkpoint"):
        result["checkpoint"] = job.get("source_job") or job["id"]
    if job.get("training_checkpoint"):
        result["training_checkpoint"] = job["id"]
    if job.get("error"):
        kind = job["error"].split(":", 1)[0]
        result["error"] = f"{kind}: lab job failed; operator diagnostics are retained for {job['id']}"
    return result


def _record_round(job: dict) -> None:
    if job.get("round_id") is None:
        return
    from control.workspace import write_json
    root = Path(job["run"])
    private = root / ".service" / "rounds" / f"{job['round_id']}.json"
    with _jobs_lock:
        manifest = json.loads(private.read_text())
        record = {k: job[k] for k in ("id", "operation", "state", "revision")}
        manifest["jobs"] = [j for j in manifest["jobs"] if j["id"] != job["id"]] + [record]
        write_json(private, manifest)
        write_json(root / "rounds" / job["round_id"] / "manifest.json", manifest)


@contextmanager
def _local_gpus(log_dir: Path):
    from .runtime import gpu
    log_dir.mkdir(parents=True, exist_ok=True)
    gpu.assert_local_empty(log_dir / "gpu_preflight.json")
    yield ["localhost"]


def _run_root(path: Path) -> Path | None:
    """The marked run that owns `path`, or None.

    The lab is privileged -- it sees the API key and the neighbouring
    framework -- while a round is not. A request may therefore name only files
    inside its own marked run. This does not turn a local process into an OS
    sandbox, but it keeps the service boundary honest: the lab will not read an
    arbitrary path or write an artifact outside the round that asked.
    """
    path = path.resolve()
    try:
        rel = path.relative_to(RUNS.resolve())
    except ValueError:
        return None
    if not rel.parts:
        return None
    root = RUNS / rel.parts[0]
    if ACTIVE_RUN is not None and root.resolve() != ACTIVE_RUN:
        return None
    return root if (root / "run.json").is_file() else None


def _config(benchmark: str, epochs: int | None) -> tuple[dict, dict]:
    """Return the paired benchmark config."""
    return _sft_config(benchmark, epochs), _eval_config(benchmark)


def _sft_config(benchmark: str | None, epochs: int | None) -> dict:
    """Return the training config for a benchmark."""
    if benchmark:
        path = BENCHMARKS_ROOT / benchmark / "config.yaml"
        cfg = copy.deepcopy(yaml.safe_load(path.read_text())["sft"])
    else:
        cfg = yaml.safe_load(SFT_CONFIG.read_text())
    if epochs is not None:
        cfg["swift"]["num_train_epochs"] = epochs
    return cfg


def _eval_config(benchmark: str, *, split: str = "dev", model_profile: str | None = None) -> dict:
    """The effective config and, when the benchmark has one, its fixed split.

    A split is a benchmark asset, not a resolved-config accident. Tau2's 25/57/57
    eval half is the one every previous number used; leaving only
    `use_eval_test_split: true` here does nothing when `stages.evaluate` is called
    directly and silently broadens the run to the full base set.
    """
    if split not in {"dev", "test"}:
        raise ValueError("evaluation split must be dev or test")
    root = BENCHMARKS_ROOT / benchmark
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    ev = copy.deepcopy(cfg["eval"])
    ev.setdefault("reuse_serving_across_repeats", ev.get("remote_pool", True))
    serving = Path(str(ev["serving_config"]))
    if not serving.is_absolute():
        ev["serving_config"] = str((HERE / serving).resolve())
    split_path = root / ("split.json" if split == "dev" else "test_split.json")
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing fixed {split} split: {split_path}")
    ev["task_ids_by_domain"] = json.loads(split_path.read_text())
    ev["split"] = split
    from .models import evaluation
    return evaluation(ev, benchmark, model_profile)


def _preflight(benchmark: str) -> None:
    """Fail before leasing GPUs when a benchmark's host runtime is absent."""
    root = BENCHMARKS_ROOT / benchmark
    cfg = yaml.safe_load((root / "config.yaml").read_text()) or {}
    spec = dict(cfg.get("preflight") or {})
    for key, values in (cfg.get('runtime_preflight') or {}).items():
        spec[key] = [*spec.get(key, []), *values]
    missing = []
    for key in spec.get("environment", []):
        if not os.environ.get(str(key)):
            missing.append(f"environment {key}")

    def resolved(raw) -> Path:
        value = os.path.expandvars(str(raw)).format(
            benchmark_dir=root, lab_dir=HERE, envopt_dir=ENVOPT)
        return Path(value).expanduser()

    for raw in spec.get("files", []):
        path = resolved(raw)
        if not path.is_file():
            missing.append(f"file {path}")
    for raw in spec.get("directories", []):
        path = resolved(raw)
        if not path.is_dir():
            missing.append(f"directory {path}")
    for name in spec.get("executables", []):
        if not shutil.which(str(name)):
            missing.append(f"executable {name}")
    for image in spec.get("docker_images", []):
        checked = subprocess.run(
            ["docker", "image", "inspect", str(image)],
            capture_output=True, text=True)
        if checked.returncode:
            missing.append(f"docker image {image}")
    if missing:
        raise RuntimeError(f"{benchmark} preflight failed: missing " + "; ".join(missing))
    for command in spec.get("commands", []):
        argv = [os.path.expandvars(str(arg)).format(
            benchmark_dir=root, lab_dir=HERE, envopt_dir=ENVOPT) for arg in command]
        checked = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        if checked.returncode:
            raise RuntimeError(f"{benchmark} preflight command failed: "
                               f"{checked.stderr[-2000:] or checked.stdout[-2000:]}")


def _job_configs(job: dict) -> tuple[dict | None, dict | None, dict | None]:
    """Resolve settings before execution; checkpoint loading changes paths only."""
    train = job["operation"] in TRAIN_OPERATIONS
    evaluate = job["operation"] in EVAL_OPERATIONS
    root, out = Path(job["run"]), Path(job["out"])
    trainer = job["trainer"]
    marker = root / "run.json"
    meta = json.loads(marker.read_text()) if marker.is_file() else {}
    if train and not marker.is_file():
        raise ValueError("Training requires a marked evolution run; standalone output roots are evaluation-only")
    pending_limit = root / '.service/pending_turn_limit_change.json'
    if train and pending_limit.is_file():
        pending = json.loads(pending_limit.read_text())
        if (pending.get('state') != 'applied'
                and meta.get('evolution', {}).get('completed', 0) >= pending['after_completed']):
            raise RuntimeError('A turn-limit change is pending; reconcile the completed iteration before new RL.')
    if meta.get("evolution"):
        from .configuration import experiment_config
        config = experiment_config(root)
        if train and config["trainer"] != trainer:
            raise ValueError("This evolution run has a fixed trainer")
        if evaluate and (config["benchmark"] != job["benchmark"] or job.get("eval_split", "dev") != "dev"):
            raise ValueError("This evolution run has a fixed dev evaluation protocol")
        sft_cfg = config.get("sft") if trainer == "sft" else None
        rl_cfg = config.get("rl") if trainer == "rl" else None
        eval_cfg = config["eval"] if evaluate else None
        if sft_cfg and job.get("epochs") not in (None, sft_cfg["swift"]["num_train_epochs"]):
            raise ValueError("Epochs differ from the saved experiment configuration")
    else:
        sft_cfg = _sft_config(job["benchmark"], job.get("epochs")) if trainer == "sft" else None
        rl_cfg = None
        if trainer == "rl" and job.get("resume_job"):
            previous = _checkpoint_job(root, source_job=job["resume_job"])
            rl_cfg = yaml.safe_load((Path(previous["out"]) / "resolved_config.yaml").read_text())["rl"]
        elif trainer == "rl":
            rl_cfg = _expand(yaml.safe_load(RL_CONFIG.read_text())) or {}
        eval_cfg = _eval_config(job["benchmark"], split=job.get("eval_split", "dev"),
                                model_profile=job.get("model_profile")) if evaluate else None
    if eval_cfg is not None:
        limit = int(job.get("eval_task_limit_per_domain", 0))
        if limit:
            from .eval_suite import is_suite
            if is_suite(eval_cfg):
                raise ValueError('Joint evolution uses the complete frozen Dev targets, not an operator canary subset')
            eval_cfg["task_ids_by_domain"] = {k: v[:limit] for k, v in eval_cfg["task_ids_by_domain"].items()}
            eval_cfg["operator_canary_limit_per_domain"] = limit
        bench_cfg = eval_cfg.get(eval_cfg.get("benchmark"), {})
        if bench_cfg.get("embedding"):
            bench_cfg["embedding_cache_dir"] = os.environ.get(
                "ENVOPT_TAU3_EMBEDDING_CACHE_DIR", str(out / "embedding_cache"))
    if rl_cfg is not None and job.get("resume_training_checkpoint"):
        rl_cfg["load_checkpoint"] = job["resume_training_checkpoint"]
        rl_cfg["comparison_checkpoint"] = job["resume_hf_checkpoint"]
    return sft_cfg, rl_cfg, eval_cfg


def _check_distribution_tasks(job, count):
    profile = Path(job['run']) / '.service/experiment_config.json'
    settings = json.loads(profile.read_text()) if profile.is_file() else {}
    if settings.get('evolver', {}).get('distribution_contract') != 'target_distribution_v1':
        return
    minimum = settings['evolver'].get('construction_budget', {}).get('minimum_tasks', 96)
    from hashlib import sha256
    data = Path(job['data'])
    data_hash = sha256(data.read_bytes()).hexdigest()
    quality_path = data.with_name('quality.json')
    quality = json.loads(quality_path.read_text()) if quality_path.is_file() else {}
    from .configuration import construction_limits
    receipts = []
    generation = Path(job['run']) / 'out/generation'
    for path in generation.glob('*/construction.json'):
        if path.is_symlink() or not path.resolve().is_relative_to(generation.resolve()):
            raise ValueError('Construction receipt must belong to this run')
        receipt = json.loads(path.read_text())
        if receipt.get('task_sha256') == data_hash:
            receipts.append(receipt)
    from evolution.components import from_profile
    if len(receipts) != 1 or receipts[0].get('components') != from_profile(settings):
        raise ValueError('Training data requires its matching construction receipt')
    if receipts:
        if (len(receipts) != 1 or receipts[0].get('protocol') != 'target_distribution_v1'
                or receipts[0].get('state') != 'ready' or receipts[0].get('target') != 96
                or len(receipts[0].get('tasks', [])) != count):
            raise ValueError('RL data lacks one matching completed construction receipt')
        minimum = construction_limits(settings, receipts[0]).get('minimum_tasks', 96)
    if (type(minimum) is not int or not 1 <= minimum <= 96
            or not minimum <= count <= 96 or quality.get('accepted') != count or quality.get('state') != 'ready'
            or quality.get('reset_verified') is not True
            or quality.get('task_sha256') != data_hash):
        raise ValueError('Target-distribution RL requires the saved minimum/target count of verified, unchanged Tasks')


def _run(job: dict) -> None:
    """Dispatch only the requested stages; combinations reuse those stages."""
    train = job["operation"] in TRAIN_OPERATIONS
    evaluate = job["operation"] in EVAL_OPERATIONS
    sft_cfg, rl_cfg, eval_cfg = _job_configs(job)
    from . import eval_suite
    suite = evaluate and eval_suite.is_suite(eval_cfg)
    if evaluate:
        for name in eval_suite.names(eval_cfg) if suite else [job['benchmark']]:
            with _benchmark_environment(name):
                _preflight(name)
    out = Path(job["out"]); out.mkdir(parents=True, exist_ok=True)
    trainer = job["trainer"]
    (out / "resolved_config.yaml").write_text(yaml.safe_dump(
        {"operation": job["operation"], "trainer": trainer,
         **({"sft": sft_cfg} if sft_cfg is not None else {}),
         **({"rl": rl_cfg} if rl_cfg is not None else {}),
         **({"eval": eval_cfg} if eval_cfg is not None else {})},
        sort_keys=False, allow_unicode=True))

    ds = out / "train.jsonl"
    if not train:
        job["records"] = 0
        job["train_min"] = 0.0
    elif trainer == "sft":
        from .serialization import to_swift
        max_len = int(sft_cfg["swift"].get("max_length") or 16384)
        src = [json.loads(l) for l in Path(job["data"]).read_text().splitlines()
               if l.strip()]
        lengths = Path(job["data"]).with_name("lengths.json")
        if lengths.is_file():
            measured = {x["task_id"]: int(x["n"])
                        for x in json.loads(lengths.read_text())}
            before = len(src)
            src = [r for r in src if measured.get(r.get("task_id"), 0) <= max_len]
            job["length_filter"] = {"limit": max_len, "before": before,
                                    "after": len(src),
                                    "longest": max(measured.values(), default=0)}
        else:
            job["length_filter"] = {"limit": max_len, "measured": False}
        if not src:
            raise ValueError("SFT corpus is empty after length filtering")
        with ds.open("w") as f:
            for rec in src:
                rec["messages"] = to_swift(rec["messages"])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        job["records"] = len(src)
    else:
        from .rl.runner import validate_tasks
        job["records"] = validate_tasks(Path(job["data"]))
        _check_distribution_tasks(job, job['records'])
        job["length_filter"] = {"online_environment_tasks": True}
    if evaluate:
        job["repeats"] = int(eval_cfg.get("num_repeats", 1))
        if suite:
            job['repeats_by_target'] = {name: child['num_repeats'] for name, child in eval_cfg['targets'].items()}
            counts = set(job['repeats_by_target'].values())
            job['repeats'] = next(iter(counts)) if len(counts) == 1 else None
        ids = eval_cfg.get("task_ids_by_domain") or {}
        job["task_counts"] = {k: len(v) for k, v in ids.items()}

    with _local_gpus(out / "gpu_lifecycle") as names:
        job["pod_names"] = names
        if (out / "cancel.request").exists():
            raise RuntimeError("Job cancelled before model execution")
        (out / "lease_acquired.json").write_text(json.dumps({
            "job_id": job["id"], "pods": names,
            "acquired_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        }, indent=2))
        run_id = f"{job['id']}-{Path(job['run']).name}"
        if train:
            from .rl.runner import run_rl_phase
            job["state"] = "training"
            t = time.time()
            trained = run_rl_phase(
                Path(job["data"]), out, run_root=Path(job["run"]),
                pods=names, cfg=rl_cfg, run_id=run_id)
            job["checkpoint"] = trained["checkpoint_path"]
            job["training_checkpoint"] = trained["training_checkpoint_path"]
            job["rl_audit"] = json.loads((out / "rollout_audit.json").read_text())
            if job['rl_audit'].get('batching', {}).get('complete') is False:
                raise RuntimeError("RL task coverage or actual batch-size audit failed; do not evaluate this checkpoint")
            normalization = job["rl_audit"].get("reward_normalization")
            if not normalization or not normalization["complete"]:
                raise RuntimeError("RL reward normalization audit did not pass; do not evaluate this checkpoint")
            if not job["rl_audit"].get("token_capture", {}).get("complete"):
                raise RuntimeError("RL lost or failed to audit actual policy tokens; do not evaluate this checkpoint")
            job["train_min"] = round((time.time() - t) / 60, 1)

        if train:
            if not job.get("checkpoint"):
                raise RuntimeError("Training returned no checkpoint")
            job["training_completed"] = True
            _save_job(job)  # Survives a later eval failure or controller restart.
        with _jobs_lock:
            if (out / "cancel.request").exists():
                raise RuntimeError("Job cancelled; completed training artifacts are preserved")
            if evaluate:
                job["state"] = "evaluating"
        if evaluate:
            from .evaluation import run_eval_phase
            t = time.time()
            marker = Path(job["run"]) / "run.json"
            private_eval = Path(job["run"]) / ".service/evaluations" / job["id"] if marker.is_file() else out
            scored = (eval_suite.run(Path(job['checkpoint']), private_eval, eval_cfg) if suite else
                      run_eval_phase(Path(job["checkpoint"]), private_eval, eval_cfg,
                                     benchmark=eval_cfg.get("benchmark")))
            job["metrics"] = scored.get("metrics", {})
            from .feedback import publish
            if marker.is_file():
                run_meta = json.loads(marker.read_text())
                tool_events = (run_meta.get("evolution") or {}).get("setting", {}).get("include_tool_events", False)
                publish(private_eval / "eval", out / "eval", job["metrics"], include_tool_events=tool_events)
            job["eval_min"] = round((time.time() - t) / 60, 1)
            job["traces"] = str(out / "eval")
    job["state"] = "done"


def _worker(job: dict) -> None:
    with _lock:
        try:
            environment = (_benchmark_environment(job["benchmark"])
                           if job["operation"] in EVAL_OPERATIONS and job['benchmark'] in _benchmarks()
                           else nullcontext())
            with environment:
                _run(job)
        except Exception as exc:
            job["state"] = "failed"
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["traceback"] = traceback.format_exc()[-3000:]
        finally:
            _save_job(job)
            _record_round(job)
            out = Path(job["out"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps(_public_job(job), indent=2))


def _checkpoint_job(root: Path, *, source_job: str = "", checkpoint: str = "") -> dict:
    """Resolve a service-recorded training artifact, never a caller-chosen path."""
    with _jobs_lock:
        candidates = ([_jobs.get(source_job)] if source_job else list(_jobs.values()))
    for previous in candidates:
        if (not previous or previous.get("run") != str(root)
                or not previous.get("training_completed")
                or not previous.get("checkpoint")):
            continue
        if checkpoint and checkpoint != previous["checkpoint"]:
            continue
        if source_job or checkpoint:
            return previous
    if source_job:
        from control.continuation import inherited_job
        inherited = inherited_job(root, source_job)
        if inherited is not None and (not checkpoint or checkpoint == inherited['checkpoint']):
            return inherited
    raise ValueError("checkpoint/source_job must name a lab training checkpoint from the same run")


def _new_job(req: dict) -> dict:
    """Validate a request before queuing it or starting GPU work."""
    if not isinstance(req, dict):
        raise ValueError("request must be a JSON object")
    baseline = bool(req.get("baseline"))
    legacy_trainer = str(req.get("trainer") or "sft").lower()
    if legacy_trainer not in ("sft", "rl"):
        raise ValueError("trainer must be 'sft' or 'rl'")
    operation = req.get("operation") or (
        "evaluate" if baseline else f"{legacy_trainer}_train_eval")
    if operation not in TRAIN_OPERATIONS | EVAL_OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}")
    trainer = operation.split("_", 1)[0] if operation in TRAIN_OPERATIONS else None
    if trainer == "sft":
        raise ValueError("Only RL training is supported")
    if baseline and (operation != "evaluate" or legacy_trainer == "rl"):
        raise ValueError("baseline is evaluation only and has no RL trainer")
    data = Path(req.get("data") or "").resolve()
    if not data.is_file():
        raise ValueError(f"no such data/run marker file: {data}")
    root = _run_root(data)
    if root is None:
        raise ValueError("data/run marker must be inside a marked envopt run")
    if any(j["run"] == str(root) and j["state"] not in ("done", "failed") for j in _jobs.values()):
        raise ValueError("This run already has a lab job; wait for it before continuing")
    meta = json.loads((root / "run.json").read_text())
    if meta.get("phase") == "editing":
        raise ValueError("Training/evaluation starts only after the Evolver edit session exits")
    round_id, revision = meta.get("active_round"), ""
    if meta.get("format") == "envopt.run.v2" and operation in TRAIN_OPERATIONS:
        if round_id is None:
            raise ValueError("Begin a versioned round before training (workspace.py round)")
        from control.versioning import revision as git_revision
        revision = git_revision(root, clean=True)
        recorded = json.loads((root / ".service/rounds" / f"{round_id}.json").read_text())
        if revision != recorded["revision"]:
            raise ValueError("Run revision differs from the recorded round")
    elif round_id is not None:
        revision = json.loads((root / ".service/rounds" / f"{round_id}.json").read_text())["revision"]
    benchmark = req.get("benchmark")
    if operation in EVAL_OPERATIONS:
        benchmark = benchmark or DEFAULT_BENCHMARK
    if operation == "rl_train" and benchmark:
        raise ValueError("rl_train uses lab/rl/config.yaml; select a benchmark in evaluate")
    policy = (meta.get("evolution") or {}).get("setting") or {}
    suite_request = bool(policy.get('targets')) and benchmark == policy.get('benchmark')
    if benchmark and benchmark not in _benchmarks() and not suite_request:
        raise ValueError(f"unknown benchmark {benchmark!r}; have {_benchmarks()}")
    if operation in EVAL_OPERATIONS and not benchmark:
        raise ValueError("evaluation requires a benchmark")
    if operation in EVAL_OPERATIONS and policy.get("benchmark") and benchmark != policy["benchmark"]:
        raise ValueError("This evolution run has a fixed evaluation benchmark")
    eval_limit = meta.get("eval_task_limit_per_domain", 0)
    if isinstance(eval_limit, bool) or not isinstance(eval_limit, int) or eval_limit < 0:
        raise ValueError("Invalid operator evaluation limit")
    epochs = req.get("epochs")
    if epochs is not None:
        if trainer != "sft":
            raise ValueError("epochs applies only to SFT; RL steps live in lab/rl/config.yaml")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
    raw_pods = req.get("pods")
    pods = DEFAULT_PODS if raw_pods is None else raw_pods
    if isinstance(pods, bool) or not isinstance(pods, int) or pods < 1:
        raise ValueError("pods must be a positive integer")

    checkpoint, source_job, resume_checkpoint, resume_hf = "", "", "", ""
    if req.get("source_job") or req.get("checkpoint"):
        if operation != "evaluate" or baseline:
            raise ValueError("checkpoint/source_job applies only to non-baseline evaluation")
    if operation == "evaluate":
        if baseline:
            if suite_request:
                raise ValueError('Joint baselines must be validated target-by-target before initialization')
            cfg = yaml.safe_load((BENCHMARKS_ROOT / benchmark / "config.yaml").read_text())
            checkpoint = cfg.get("base_model") or cfg["sft"]["model_dir"]
        else:
            previous = _checkpoint_job(
                root, source_job=req.get("source_job") or "",
                checkpoint=req.get("checkpoint") or "")
            checkpoint, source_job = previous["checkpoint"], previous["id"]
    if req.get("resume_job"):
        previous = _checkpoint_job(root, source_job=str(req["resume_job"]))
        if trainer != "rl" or previous.get("trainer") != "rl" or not previous.get("training_checkpoint"):
            raise ValueError("resume_job must name a completed RL training stage from the same run")
        resume_checkpoint = previous["training_checkpoint"]
        resume_hf = previous["checkpoint"]

    jid = uuid.uuid4().hex[:12]
    label = operation + (f"_{benchmark}" if benchmark else "")
    base = (root / "rounds" / round_id / ("eval" if operation == "evaluate" else "train")
            if round_id is not None else root / "artifacts")
    out = Path(req.get("out") or base / f"{label}_{jid}").resolve()
    if _run_root(out) != root:
        raise ValueError("out must be inside the same run as data/run marker")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("out already contains artifacts; choose a fresh directory")
    with _jobs_lock:
        for previous in _jobs.values():
            other = Path(previous["out"])
            if out == other or out in other.parents or other in out.parents:
                raise ValueError("out overlaps an existing lab job; choose a fresh directory")
    return {"id": jid, "state": "queued", "operation": operation,
            "round_id": round_id, "revision": revision,
            "data": str(data), "run": str(root), "out": str(out),
            "trainer": trainer, "benchmark": benchmark,
            "tag": req.get("tag") or f"job-{jid}", "epochs": epochs, "pods": pods,
            "baseline": baseline, "checkpoint": checkpoint, "source_job": source_job,
            "resume_job": req.get("resume_job") or "",
            "resume_training_checkpoint": resume_checkpoint,
            "resume_hf_checkpoint": resume_hf,
            "eval_task_limit_per_domain": eval_limit,
            "started": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")}


class Handler(BaseHTTPRequestHandler):
    def _authorized_root(self) -> Path:
        rid = self.headers.get("X-EnvOpt-Run", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", rid):
            raise PermissionError("Run-scoped authorization required")
        root = RUNS / rid
        if ACTIVE_RUN is not None and root.resolve() != ACTIVE_RUN:
            raise PermissionError("This service belongs to another run")
        token_file = root / ".service" / "token"
        if root.is_symlink() or not token_file.is_file():
            raise PermissionError("Invalid run authorization")
        expected = "Bearer " + token_file.read_text().strip()
        if not hmac.compare_digest(self.headers.get("Authorization", ""), expected):
            raise PermissionError("Invalid run authorization")
        return root.resolve()

    @staticmethod
    def _path(raw: str, root: Path) -> str:
        path = Path(raw)
        if path.is_relative_to("/experiment"):
            path = root / path.relative_to("/experiment")
        elif not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError("Path is outside the authorized run")
        parts = path.relative_to(root).parts
        if not parts or parts[0] not in ("out", "rounds", "artifacts", "run.json"):
            raise ValueError("Only run data/artifacts and the run marker may be submitted")
        return str(path)

    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            with _jobs_lock:
                busy = _lock.locked() or any(
                    job["state"] not in ("done", "failed") for job in _jobs.values())
                return self._send(200, {"ok": True, "busy": busy, "jobs": len(_jobs),
                                        "run": str(ACTIVE_RUN) if ACTIVE_RUN else None})
        if self.path.startswith("/jobs/"):
            try:
                root = self._authorized_root()
            except PermissionError as exc:
                return self._send(401, {"error": str(exc)})
            job = _jobs.get(self.path.rsplit("/", 1)[-1])
            if not job or job["run"] != str(root):
                return self._send(404, {"error": "no such job"})
            return self._send(200, _public_job(job))
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        parts = self.path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "cancel":
            try:
                root = self._authorized_root()
            except PermissionError as exc:
                return self._send(401, {"error": str(exc)})
            with _jobs_lock:
                job = _jobs.get(parts[1])
                if not job or job["run"] != str(root):
                    return self._send(404, {"error": "no such job"})
                if job["state"] in ("done", "failed"):
                    return self._send(200, _public_job(job))
                if job.get("trainer") != "rl" or job["state"] == "evaluating":
                    return self._send(409, {"error": "Active cancellation is currently supported for RL queue/training only"})
                out = Path(job["out"])
                out.mkdir(parents=True, exist_ok=True)
                (out / "cancel.request").touch()
                job["cancel_requested"] = True
                _save_job(job)
            return self._send(202, {"id": job["id"], "state": job["state"], "cancel_requested": True})
        if self.path != "/jobs":
            return self._send(404, {"error": "not found"})
        try:
            root = self._authorized_root()
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(req, dict):
                raise ValueError("request must be an object")
            req["data"] = self._path(req.get("data") or "run.json", root)
            if req.get("out"):
                req["out"] = self._path(req["out"], root)
            with _jobs_lock:
                job = _new_job(req)
                if job["run"] != str(root):
                    raise ValueError("Job belongs to another run")
                _save_job(job)
                _record_round(job)
                _jobs[job["id"]] = job
        except PermissionError as exc:
            return self._send(401, {"error": str(exc)})
        except (TypeError, ValueError) as exc:
            return self._send(400, {"error": str(exc)})
        threading.Thread(target=_worker, args=(job,), daemon=True).start()
        self._send(202, {"id": job["id"], "state": "queued"})

    def log_message(self, fmt, *args):        # one line per request, not two
        sys.stderr.write(f"{datetime.now():%H:%M:%S} {fmt % args}\n")


def main() -> None:
    _lab_env()
    from .runtime import api_proxy
    api_proxy.ensure_running()
    names = _benchmarks()
    if not names:
        raise SystemExit(f"no benchmark config under {BENCHMARKS_ROOT}")
    if DEFAULT_BENCHMARK not in names:
        raise SystemExit(f"default_benchmark {DEFAULT_BENCHMARK!r} not in {names}")
    print(f"lab on {HOST}:{PORT}   benchmarks: {', '.join(names)} "
          f"(default {DEFAULT_BENCHMARK})", flush=True)
    print(f"  service config {SERVICE_CONFIG}", flush=True)
    print(f"  envopt {ENVOPT}", flush=True)
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        _load_jobs()
        server.serve_forever()


if __name__ == "__main__":
    main()
