"""Single-machine Slime GRPO lifecycle."""
from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .tasks import validate_spec
from .batching import task_batches


HERE = Path(__file__).resolve().parent
ENVOPT = HERE.parents[1]
DEFAULT_CONFIG = HERE / "config.yaml"

def load_config(path: str | Path | None = None) -> dict:
    from ..service import _expand
    return _expand(yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text()) or {})


def validate_tasks(path: str | Path) -> int:
    """Fail before GPUs are touched if any JSONL row is not reconstructable."""
    count = 0
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            validate_spec(row.get("spec"))
        except Exception as exc:
            raise ValueError(f"invalid RL task row {line_number}: {exc}") from exc
        count += 1
    if count == 0:
        raise ValueError("RL task file is empty")
    return count


def _slug(text: str) -> str:
    clean = "".join(c if c.isalnum() or c in "-_" else "-" for c in text)
    return clean.strip("-")[:80] or "rl"


def _run_ray_job(pod: str, launch: str, *, stage: str, python: str,
                 submission_id: str, out_dir: Path, remote, poll_seconds: float = 30,
                 address: str = "http://127.0.0.1:8265") -> dict:
    """Submit and poll a Ray job until it reaches a terminal state."""
    from .audit import training_steps, training_steps_from_text
    query = (f"{shlex.quote(python)} {shlex.quote(stage + '/job_status.py')} "
             f"--job-id {shlex.quote(submission_id)} --log {shlex.quote(stage + '/slime.log')} "
             f"--address {shlex.quote(address)}")
    submissions = []

    def submit():
        try:
            result = remote.remote_run(pod, launch, timeout=180, retries=1)
            details = {"returncode": result.returncode, "stderr": result.stderr[-1000:]}
            if result.returncode:
                log = remote.remote_run(pod, f"tail -c 2000 {shlex.quote(stage + '/submission.log')}", timeout=30, retries=1)
                details["output"] = log.stdout
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            details = {"acknowledgement_error": f"{type(error).__name__}: {error}"}
        submissions.append(details)
        (out_dir / "submission.json").write_text(json.dumps({
            "id": submission_id, "attempts": submissions, "lifecycle": "detached_ray_job_v1"}, indent=2))

    if (out_dir / "cancel.request").exists():
        raise RuntimeError("RL job cancelled before submission")
    submit()
    deadline = time.monotonic() + 24 * 3600
    observation_errors = 0
    last_training_step = None
    while True:
        cancel = (out_dir / "cancel.request").exists()
        progress = {"updated_epoch": time.time(), "job_id": submission_id,
                    "cancel_requested": cancel, "state": "observing"}
        terminal = None
        try:
            response = remote.remote_run(pod, query + (" --stop" if cancel else ""), timeout=60, retries=1)
            if response.returncode:
                raise RuntimeError(response.stderr[-1000:])
            info = json.loads(response.stdout)
            progress.update(state=info["status"], message=info.get("message"))
            if info["status"] == "NOT_FOUND":
                if cancel:
                    raise ValueError("RL job cancelled before Ray accepted it")
                if len(submissions) >= 2:
                    raise ValueError("Ray confirms the submitted job is absent")
                submit()  # Same idempotency key; never duplicate a training job.
            else:
                live = out_dir / "slime_live.log"
                live.write_text(info.get("tail", ""))
                steps = (training_steps_from_text(info.get("last_training_step_line") or "")
                         or training_steps(live))
                if steps:
                    last_training_step = steps[-1]
                progress["last_training_step"] = last_training_step
                if info["status"] in ("SUCCEEDED", "FAILED", "STOPPED"):
                    terminal = {key: value for key, value in info.items()
                                if key not in ("tail", "last_training_step_line")}
        except (RuntimeError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            observation_errors += 1
            progress["read_error"] = f"{type(error).__name__}: {error}"
        progress["observation_errors"] = observation_errors
        temporary = out_dir / "live_progress.tmp"
        temporary.write_text(json.dumps(progress, indent=2))
        temporary.replace(out_dir / "live_progress.json")
        if terminal is not None:
            terminal["observation_errors"] = observation_errors
            (out_dir / "ray_job_result.json").write_text(json.dumps(terminal, indent=2))
            return terminal
        if time.monotonic() >= deadline:
            remote.remote_run(pod, query + " --stop", timeout=60, retries=1)
            raise TimeoutError("RL job exceeded its execution deadline")
        time.sleep(poll_seconds)


def _preflight_read(pod, command, remote, *, timeout=180, check=False):
    return remote.remote_run(pod, command, timeout=timeout, check=check)


def _remote_preflight(pods: list[str], cfg: dict, remote) -> None:
    required = [
        f"{cfg['env_prefix']}/bin/python",
        f"{cfg['env_prefix']}/bin/ray",
        f"{cfg['slime_source']}/train.py",
        f"{cfg['megatron_source']}/megatron/core",
        cfg["model_dir"],
    ]
    missing = [path for path in required if not Path(path).exists()]
    if missing:
        raise RuntimeError(f"RL runtime is incomplete: {missing}")
    remote.remote_run(pods[0], shlex.quote(cfg['env_prefix'] + '/bin/python') + ' -c ' + shlex.quote(
        "import slime, sglang, megatron, ray, torch, jsonschema; assert torch.cuda.is_available()"),
        check=True, timeout=300)
    if cfg.get('model_profile'):
        from ..models import profile
        expected = profile(cfg['model_profile'])['architecture']
        actual = json.loads((Path(cfg["model_dir"]) / "config.json").read_text())
        if any(actual.get(k) != v for k, v in expected.items()):
            raise RuntimeError("Checkpoint architecture does not match the selected policy profile")


def _stage(pods: list[str], run_root: Path, tasks: Path, stage: str, remote, *, cfg: dict, out_dir: Path) -> None:
    import shutil
    root = Path(stage)
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    for name in ('__init__.py', 'rl/__init__.py', 'rl/tasks.py', 'rl/generate.py', 'rl/messages.py',
                 'rl/model_provider.py', 'rl/execution.py', 'rl/rewards.py', 'rl/data_source.py', 'rl/batching.py'):
        remote.push_file(pods[0], ENVOPT / 'lab' / name, f"{stage}/controller/lab/{name}")
    for name in ('__init__.py', 'api.py'):
        remote.push_file(pods[0], ENVOPT / 'evolution' / name, f"{stage}/controller/evolution/{name}")
    for name in ('code', 'env'):
        remote.push_tree(pods[0], run_root / name, f"{stage}/run/{name}")
    remote.push_file(pods[0], run_root / 'run.json', f"{stage}/run/run.json")
    config = tasks.with_name('config.json')
    if not config.is_file():
        config = run_root / 'out/config.json'
    if config.is_file():
        remote.push_file(pods[0], config, f"{stage}/run/out/config.json")
    for src, name in ((tasks, 'tasks.jsonl'), (HERE / 'launch_slime.sh', 'launch_slime.sh'),
                      (HERE / 'job_status.py', 'job_status.py')):
        remote.push_file(pods[0], src, f"{stage}/{name}")
    launch = root / 'launch_slime.sh'
    launch.chmod(launch.stat().st_mode | 0o111)
    script = ("import json; import lab.rl.generate; from lab.rl.tasks import preflight; print(json.dumps(preflight("
              + repr(stage + '/tasks.jsonl') + ", " + repr(stage + '/run') + ")))")
    checked = remote.remote_run(pods[0],
        f"cd /tmp && PYTHONPATH={shlex.quote(stage + '/controller')} "
        f"{shlex.quote(cfg['env_prefix'] + '/bin/python')} -c {shlex.quote(script)}",
        check=True, timeout=300)
    (out_dir / "task_loading.json").write_text(checked.stdout)


def _start_ray(pods: list[str], cfg: dict, stage: str, remote) -> str:
    ray = shlex.quote(f"{cfg['env_prefix']}/bin/ray")
    busy = remote.remote_run(pods[0], "pgrep -f '[r]aylet|[g]cs_server' || true", timeout=60)
    if busy.stdout.strip():
        raise RuntimeError("A Ray cluster is already running on this machine")
    ray_id = hashlib.sha256(stage.encode()).hexdigest()[:12]
    temp = shlex.quote(f"/tmp/er-{ray_id}")
    remote.remote_run(
        pods[0],
        f"export ENVOPT_RL_JOB_TAG={shlex.quote(ray_id)}; mkdir -p {temp}; "
        f"{ray} start --head --node-ip-address=127.0.0.1 --port=6379 "
        f"--dashboard-host=127.0.0.1 --dashboard-port=8265 "
        f"--num-gpus={int(cfg['gpus_per_node'])} --temp-dir={temp}",
        check=True, timeout=180)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        ready = remote.remote_run(pods[0], "curl -fsS --max-time 5 http://127.0.0.1:8265/api/version >/dev/null", timeout=30)
        if ready.returncode == 0:
            return "127.0.0.1"
        time.sleep(3)
    raise RuntimeError("Ray Jobs API did not become ready")


def _ensure_reference(pod: str, cfg: dict, remote, *, controller_root: str | None = None) -> None:
    target = cfg["reference_checkpoint"]
    check = remote.remote_run(
        pod, f"test -f {shlex.quote(target + '/latest_checkpointed_iteration.txt')}",
        timeout=60)
    if check.returncode == 0:
        return
    model_script = cfg.get('model_script', 'qwen3-4B-Instruct-2507.sh')
    if not re.fullmatch(r'[a-zA-Z0-9_.-]+\.sh', model_script):
        raise ValueError('Model recipe must be one Slime model-script basename')
    extra, exports = '', ''
    if cfg.get('rope_scaling'):
        if not controller_root:
            raise ValueError('Scaled reference conversion requires the staged model provider')
        extra = '--custom-model-provider-path lab.rl.model_provider.provide_model'
        exports = 'export ENVOPT_RL_ROPE_SCALING=' + shlex.quote(json.dumps(cfg['rope_scaling']))
    pythonpath = ':'.join(p for p in [controller_root, cfg['megatron_source'], cfg['slime_source']] if p)
    command = f"""
set -euo pipefail
cd {shlex.quote(cfg['slime_source'])}
source {shlex.quote('scripts/models/' + model_script)}
{exports}
mkdir -p {shlex.quote(str(Path(target).parent))}
PYTHONPATH={shlex.quote(pythonpath)} \
  {shlex.quote(cfg['env_prefix'] + '/bin/python')} tools/convert_hf_to_torch_dist.py \
  "${{MODEL_ARGS[@]}}" \
  {extra} \
  --hf-checkpoint {shlex.quote(cfg.get('base_model_dir', cfg['model_dir']))} \
  --save {shlex.quote(target)}
"""
    remote.remote_run(pod, command, check=True, timeout=7200, retries=1)


def _rollout_window(pod: str, cfg: dict, remote) -> tuple[int, int]:
    """Return [start, end) rollout IDs; config ``num_rollout`` means new steps."""
    load = str(cfg.get("load_checkpoint") or "")
    start, offset = 0, 0
    if load:
        marker = f"{load.rstrip('/')}/latest_checkpointed_iteration.txt"
        result = remote.remote_run(pod, f"cat {shlex.quote(marker)}", check=True, timeout=120)
        raw = (result.stdout or "").strip()
        try:
            start = int(raw) + 1
        except ValueError as exc:
            raise RuntimeError(f"resume checkpoint has non-numeric latest iteration {raw!r}: {marker}") from exc
        cursor = f"{load.rstrip('/')}/rollout/global_dataset_state_dict_{start-1}.pt"
        script = ("import json,pathlib,torch; p=pathlib.Path(" + repr(cursor) + "); "
                  "s=torch.load(p,map_location='cpu',weights_only=False) if p.is_file() else {}; "
                  "print(json.dumps(s.get('sample_offset',0) if "
                  "s.get('metadata',{}).get('envopt_prompt_data_sha256')==" + repr(cfg['_task_sha256']) + " else 0))")
        result = remote.remote_run(pod, shlex.quote(cfg['env_prefix'] + '/bin/python') +
                                   ' -c ' + shlex.quote(script), check=True, timeout=120)
        offset = json.loads(result.stdout.strip())
    counts = task_batches(cfg['_records'], cfg['rollout_batch_size'], offset=offset,
                          updates=cfg['_requested_rollouts'])
    cfg.update(_task_offset=offset, _task_batches=counts, num_rollout=len(counts))
    return start, start + len(counts)


def _measure_update(pod: str, cfg: dict, checkpoint: str, out_dir: Path, remote) -> None:
    """Compare representative HF tensors with this job's actual starting weights."""
    if cfg.get("load_checkpoint") and not cfg.get("comparison_checkpoint"):
        return
    previous = str(cfg.get("comparison_checkpoint") or cfg["model_dir"])
    script = '''import json,pathlib
from safetensors import safe_open
def index(root):
 p=pathlib.Path(root)
 return p,json.loads((p/'model.safetensors.index.json').read_text())['weight_map']
a,am=index(PREVIOUS);b,bm=index(CURRENT)
keys=sorted(k for k in am if k in bm and '.layers.0.' in k and k.endswith('weight'))
if not keys: keys=sorted(k for k in am if k in bm and k.endswith('weight'))[:8]
rows=[]
for key in keys:
 with safe_open(str(a/am[key]),framework='pt',device='cpu') as f: x=f.get_tensor(key).float()
 with safe_open(str(b/bm[key]),framework='pt',device='cpu') as f: y=f.get_tensor(key).float()
 d=(x-y).abs()
 rows.append({'tensor':key,'elements':d.numel(),'changed':int((d>0).sum()),'max_abs_diff':float(d.max())})
assert rows, 'No comparable HF weight tensors'
print(json.dumps({'previous':PREVIOUS,'current':CURRENT,'tensors':rows,
                  'weights_changed':any(r['changed'] for r in rows)}))
'''.replace('PREVIOUS', repr(previous)).replace('CURRENT', repr(checkpoint))
    result = remote.remote_run(pod, shlex.quote(cfg['env_prefix'] + '/bin/python')
                               + ' -c ' + shlex.quote(script), check=True, timeout=300)
    evidence = json.loads(result.stdout.strip())
    (out_dir / "parameter_update.json").write_text(json.dumps(evidence, indent=2))


def _launch_env(cfg: dict, stage: str, run_tag: str, pod_count: int,
                debug_rollout_only: bool) -> dict[str, str]:
    save_root = f"{cfg['save_root']}/{run_tag}/torch_dist"
    hf_root = f"{stage}/hf"
    pythonpath = ":".join([
        cfg["megatron_source"], cfg["slime_source"], f"{stage}/controller"])
    values = {
        "SLIME_ENV_PREFIX": cfg["env_prefix"],
        "SLIME_SOURCE": cfg["slime_source"],
        "MEGATRON_SOURCE": cfg["megatron_source"],
        "ENVOPT_CONTROLLER_ROOT": f"{stage}/controller",
        "ENVOPT_RL_RUN_ROOT": f"{stage}/run",
        "ENVOPT_RL_TASKS": f"{stage}/tasks.jsonl",
        "ENVOPT_RL_TRAJECTORY_DIR": f"{stage}/rollouts",
        "ENVOPT_RL_JOB_TAG": hashlib.sha256(stage.encode()).hexdigest()[:12],
        "HF_CHECKPOINT": cfg["model_dir"],
        "MODEL_SCRIPT": cfg.get('model_script', 'qwen3-4B-Instruct-2507.sh'),
        "REF_CHECKPOINT": cfg["reference_checkpoint"],
        "SLIME_LOAD_ROOT": str(cfg.get("load_checkpoint") or save_root),
        "SLIME_SAVE_ROOT": save_root,
        "SLIME_HF_ROOT": hf_root,
        "ACTOR_NUM_NODES": str(pod_count),
        "GPUS_PER_NODE": str(cfg["gpus_per_node"]),
        "TENSOR_MODEL_PARALLEL_SIZE": str(cfg.get("tensor_model_parallel_size", 1)),
        "LOG_PROBS_CHUNK_SIZE": str(cfg.get("log_probs_chunk_size", 1024)),
        "NUM_ROLLOUT": str(cfg.get("_rollout_end", cfg["num_rollout"])),
        "ROLLOUT_BATCH_SIZE": str(cfg["rollout_batch_size"]),
        "N_SAMPLES_PER_PROMPT": str(cfg["n_samples_per_prompt"]),
        "ROLLOUT_TEMPERATURE": str(cfg["rollout_temperature"]),
        "ROLLOUT_MAX_CONTEXT_LEN": str(cfg["rollout_max_context_len"]),
        "ROLLOUT_MAX_RESPONSE_LEN": str(cfg["rollout_max_response_len"]),
        "ROLLOUT_GPUS_PER_ENGINE": str(cfg["rollout_gpus_per_engine"]),
        "MAX_TOKENS_PER_GPU": str(cfg["max_tokens_per_gpu"]),
        "LEARNING_RATE": str(cfg["learning_rate"]),
        "KL_LOSS_COEF": str(cfg.get("kl_loss_coef", 0.0)),
        "SAVE_INTERVAL": str(cfg["save_interval"]),
        "SAVE_OPTIMIZER": "1" if cfg.get("save_optimizer", True) else "0",
        "RESUME_TRAINING": "1" if cfg.get("load_checkpoint") else "0",
        "RL_SEED": str(cfg["seed"]),
        "ENVOPT_RL_EPISODE_TIMEOUT_SEC": str(cfg["episode_timeout_sec"]),
        "ENVOPT_RL_EPISODE_BUDGET_PROTOCOL": cfg.get('episode_budget_protocol', 'legacy_abort'),
        "ENVOPT_RL_OUTPUT_BUDGET_PROTOCOL": cfg.get('output_budget_protocol', 'legacy'),
        "ENVOPT_RL_EPISODE_CONCURRENCY": str(cfg.get('episode_concurrency', 64)),
        "ENVOPT_RL_MAX_POLICY_TURNS": str(cfg["max_policy_turns"]),
        "ENVOPT_RL_SUBMISSION_ID": "envopt-" + hashlib.sha256(stage.encode()).hexdigest()[:16],
        "PYTHONPATH": pythonpath,
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "DEBUG_ROLLOUT_ONLY": "1" if debug_rollout_only else "0",
    }
    user_model = os.environ.get("ENVOPT_RL_USER_MODEL") or cfg.get("user_model")
    user_base_url = os.environ.get("ENVOPT_RL_USER_BASE_URL") or cfg.get("user_base_url")
    if user_model:
        values["ENVOPT_RL_USER_MODEL"] = str(user_model)
    values["ENVOPT_RL_USER_TEMPERATURE"] = str(cfg.get("user_temperature", 0.0))
    values["ENVOPT_RL_USER_REASONING_EFFORT"] = str(cfg.get("user_reasoning_effort", "none"))
    if user_base_url:
        values["ENVOPT_RL_USER_BASE_URL"] = str(user_base_url)
    secret_name = str(cfg.get("user_api_key_env") or "")
    if secret_name and os.environ.get(secret_name):
        values["ENVOPT_RL_USER_API_KEY"] = os.environ[secret_name]
    if 'enable_thinking' in cfg:
        values['ENVOPT_RL_ENABLE_THINKING'] = '1' if cfg['enable_thinking'] else '0'
        values['ENVOPT_RL_POLICY_REQUEST_OPTIONS'] = json.dumps({'chat_template_kwargs': {'enable_thinking': bool(cfg['enable_thinking'])}})
    if cfg.get('reasoning_parser'):
        values['SGLANG_REASONING_PARSER'] = cfg['reasoning_parser']
    if cfg.get('reasoning_history'):
        if cfg['reasoning_history'] not in ('omit', 'preserve'):
            raise ValueError('Unsupported policy reasoning-history mode')
        values['ENVOPT_RL_REASONING_HISTORY'] = cfg['reasoning_history']
    if cfg.get('rope_scaling'):
        values['ENVOPT_RL_ROPE_SCALING'] = json.dumps(cfg['rope_scaling'])
        values['ENVOPT_RL_EXTENDED_CONTEXT'] = str(int(cfg['rope_scaling']['factor'] * cfg['rope_scaling']['original_max_position_embeddings']))
    return values


def run_rl_phase(tasks: Path, out_dir: Path, *, run_root: Path,
                 pods: list[str] | None = None, cfg: dict | None = None,
                 run_id: str = "", debug_rollout_only: bool = False) -> dict:
    """Run one Slime GRPO job and return its HF checkpoint.

    Infrastructure errors raise. Environment/verifier errors are marked
    ``remove_sample`` by the generate plugin and never become reward zero.
    """
    from ..runtime import local as remote

    cfg = load_config() if cfg is None else dict(cfg)
    if type(cfg.get('episode_concurrency', 64)) is not int or cfg.get('episode_concurrency', 64) < 1:
        raise ValueError('RL episode_concurrency must be a positive integer')
    if (type(cfg.get('episode_timeout_sec')) not in (int, float)
            or not math.isfinite(cfg['episode_timeout_sec']) or cfg['episode_timeout_sec'] <= 0):
        raise ValueError('RL episode_timeout_sec must be finite and positive')
    if cfg.get('episode_budget_protocol', 'legacy_abort') not in ('legacy_abort', 'completed_turns_v1'):
        raise ValueError('Unknown RL episode budget protocol')
    tasks, out_dir, run_root = Path(tasks), Path(out_dir), Path(run_root)
    records = validate_tasks(tasks)
    kl_loss_coef = float(cfg.get("kl_loss_coef", 0.0))
    if not math.isfinite(kl_loss_coef) or kl_loss_coef < 0:
        raise ValueError("RL kl_loss_coef must be finite and nonnegative")
    cfg['_records'], cfg['_task_sha256'] = records, hashlib.sha256(tasks.read_bytes()).hexdigest()
    cfg['_requested_rollouts'] = cfg.get('num_rollout')
    batches = task_batches(records, cfg['rollout_batch_size'], updates=cfg['_requested_rollouts'])
    cfg['num_rollout'] = len(batches)
    pods = ["localhost"]
    if int(cfg["num_rollout"]) < 1:
        raise ValueError("RL num_rollout must be >= 1")
    total_ranks = len(pods) * int(cfg["gpus_per_node"])
    tensor_parallel = int(cfg.get("tensor_model_parallel_size", 1))
    if tensor_parallel < 1 or total_ranks % tensor_parallel:
        raise ValueError("Tensor parallel size must divide the GPU count")
    data_parallel = total_ranks // tensor_parallel
    if any(count * cfg['n_samples_per_prompt'] < data_parallel or
           count * cfg['n_samples_per_prompt'] % data_parallel for count in batches):
        raise ValueError(
            f"Every RL batch, including its tail, must be a positive multiple of "
            f"the {data_parallel} Megatron data-parallel ranks")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "training_budget.json").write_text(json.dumps({
        "records": records, "new_rollouts": cfg["num_rollout"],
        "prompts_per_rollout": cfg["rollout_batch_size"],
        "samples_per_prompt": cfg["n_samples_per_prompt"],
        "requested_episodes": sum(batches) * cfg["n_samples_per_prompt"],
        "tasks_per_update": batches,
        "episodes_per_update": [count * cfg['n_samples_per_prompt'] for count in batches],
        "dataset_batch_protocol": "finite_tail_v1",
        "load_checkpoint": cfg.get("load_checkpoint"),
        "tensor_parallel": tensor_parallel, "data_parallel": data_parallel,
        "reward_protocol": "task_episode_grpo_v1", "trajectory_protocol": "lossless_policy_turns_v1",
        "interaction_protocol": "full_assistant_message_v1",
        "dataset_cursor_protocol": "content_scoped_v1",
        "kl_loss_coef": kl_loss_coef,
        "episode_execution_protocol": "bounded_admission_v1",
        "episode_concurrency": cfg.get('episode_concurrency', 64),
        "episode_execution_timeout_sec": cfg['episode_timeout_sec'],
        "episode_budget_protocol": cfg.get('episode_budget_protocol', 'legacy_abort'),
        "output_budget_protocol": cfg.get('output_budget_protocol', 'legacy'),
        "max_output_tokens": cfg['rollout_max_response_len'],
        "user_end_protocol": cfg.get('user_end_protocol', 'legacy'),
    }, indent=2))
    user_base_url = os.environ.get("ENVOPT_RL_USER_BASE_URL") or cfg.get("user_base_url")
    run_tag = _slug(run_id or out_dir.name)
    stage = f"{cfg['stage_root'].rstrip('/')}/{run_tag}"
    _remote_preflight(pods, cfg, remote)
    _stage(pods, run_root, tasks, stage, remote, cfg=cfg, out_dir=out_dir)
    _ensure_reference(pods[0], cfg, remote, controller_root=f'{stage}/controller')
    rollout_start, rollout_end = _rollout_window(pods[0], cfg, remote)
    cfg["_rollout_start"], cfg["_rollout_end"] = rollout_start, rollout_end
    if cfg.get("save_interval") is None:
        cfg["save_interval"] = rollout_end
    budget_path = out_dir / "training_budget.json"
    budget = json.loads(budget_path.read_text())
    budget.update(rollout_start=rollout_start, rollout_end=rollout_end,
                  save_interval=cfg["save_interval"], task_offset=cfg['_task_offset'],
                  new_rollouts=cfg['num_rollout'], tasks_per_update=cfg['_task_batches'],
                  episodes_per_update=[count * cfg['n_samples_per_prompt'] for count in cfg['_task_batches']],
                  requested_episodes=sum(cfg['_task_batches']) * cfg['n_samples_per_prompt'])
    if any(count < data_parallel or count % data_parallel for count in budget['episodes_per_update']):
        raise ValueError("Resumed tail batch is incompatible with the data-parallel ranks")
    budget_path.write_text(json.dumps(budget, indent=2))
    for index in range(rollout_start, rollout_end):
        Path(f"{stage}/hf/rollout_{index}").mkdir(parents=True, exist_ok=True)
    log_path = f"{stage}/slime.log"
    pod = pods[0]
    try:
        _start_ray(pods, cfg, stage, remote)
        env = _launch_env(cfg, stage, run_tag, 1, debug_rollout_only)
        exports = " ".join(
            f"export {key}={shlex.quote(value)};" for key, value in env.items())
        result = _run_ray_job(pod,
            f"{exports} {shlex.quote(stage + '/launch_slime.sh')} > {shlex.quote(stage + '/submission.log')} 2>&1",
            stage=stage, python=cfg["env_prefix"] + "/bin/python",
            submission_id=env["ENVOPT_RL_SUBMISSION_ID"], out_dir=out_dir, remote=remote)
        if Path(log_path).is_file():
            remote.pull_file(pod, log_path, out_dir / "slime.log")
        if result["status"] != "SUCCEEDED":
            raise RuntimeError(f"Slime job {result['status']}; see {out_dir / 'slime.log'}")
        if debug_rollout_only:
            return {"checkpoint_path": "", "records": records, "mode": "slime_rollout_only"}
        final_id = int(cfg["_rollout_end"]) - 1
        local_checkpoint = Path(f"{stage}/hf/rollout_{final_id}")
        checkpoint = Path(f"{cfg['save_root']}/{run_tag}/hf/rollout_{final_id}")
        if not (local_checkpoint / "model.safetensors.index.json").is_file():
            raise RuntimeError(f"Slime completed but did not export HF checkpoint {local_checkpoint}")
        import shutil
        shutil.rmtree(checkpoint, ignore_errors=True)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_checkpoint, checkpoint)
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        missing = sorted({v for v in index["weight_map"].values() if not (checkpoint / v).is_file()})
        if missing or not (checkpoint / "config.json").is_file():
            raise RuntimeError(f"Incomplete HF checkpoint at {checkpoint}: {missing}")
        _measure_update(pod, cfg, str(checkpoint), out_dir, remote)
        from .checkpoint_manifest import capture
        training_checkpoint = f"{cfg['save_root']}/{run_tag}/torch_dist"
        capture(pod, str(checkpoint), training_checkpoint, out_dir,
                run_tag=run_tag, task_sha256=cfg['_task_sha256'],
                python=cfg['env_prefix'] + '/bin/python', remote=remote)
        return {"checkpoint_path": str(checkpoint), "records": records,
                "training_checkpoint_path": training_checkpoint, "mode": "slime"}
    finally:
        remote.remote_run(pod, shlex.quote(cfg['env_prefix'] + '/bin/ray') + " stop --force", timeout=120)
        stage_root = Path(stage)
        if (stage_root / "reward_groups.jsonl").is_file():
            remote.pull_file(pod, str(stage_root / "reward_groups.jsonl"), out_dir / "reward-groups-node-00.jsonl")
        if (stage_root / "rollouts").is_dir():
            remote.remote_run(pod, f"tar -czf {shlex.quote(str(out_dir / 'rollouts-node-00.tar.gz'))} "
                              f"-C {shlex.quote(str(stage_root / 'rollouts'))} .", timeout=1800)
        from .audit import write_audit
        write_audit(out_dir)
