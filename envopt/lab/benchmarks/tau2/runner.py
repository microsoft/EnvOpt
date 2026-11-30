"""tau2-bench runner — invoke tau2 CLI via subprocess in the tau2-bench conda env.

Called by infra_shim._run_tau2_eval. Launches tau2 CLI once per domain,
collects results, computes overall metrics.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

_CONDA_ENVS = os.environ.get("ENVOPT_CONDA_ENVS_DIR", str(Path.home() / "miniconda3" / "envs"))
_TAU2_PYTHON_DEFAULT = os.environ.get(
    "TAU2_PYTHON", str(Path(_CONDA_ENVS) / "tau2-bench" / "bin" / "python"))
_TAU2_HOME = Path(os.environ.get(
    "TAU2_UPSTREAM_ROOT", str(Path.home() / "benchmark-sources" / "tau2-bench")))
_TAU2_DATA_DIR = str(_TAU2_HOME / "data")


def run_tau2_bench(server, output_dir: Path, log_dir: Path,
                   cfg_overrides: dict) -> dict:
    """Run tau2-bench for each configured domain and aggregate results.

    Args:
        server: VLLMServer instance (provides .base_url, .served_model_name)
        output_dir: where to save per-domain results
        log_dir: where to store logs
        cfg_overrides: dict with keys like domains, num_trials, max_concurrency,
                       llm_user, llm_args_user, task_split_name, max_steps, etc.

    Returns:
        {"metrics": {"airline": X, "retail": Y, ..., "overall": Z},
         "simulations": {...per domain results...},
         "totals": {"evaluated": N, "passed": M}}
    """
    output_dir = Path(output_dir).resolve()
    log_dir = Path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    domains = cfg_overrides.get("domains", ["airline"])
    num_trials = cfg_overrides.get("num_trials", 1)
    max_concurrency = cfg_overrides.get("max_concurrency", 16)
    max_steps = cfg_overrides.get("max_steps", 200)
    task_split_name = cfg_overrides.get("task_split_name", "base")
    retrieval_config = cfg_overrides.get("retrieval_config")
    task_ids = cfg_overrides.get("task_ids")
    task_ids_by_domain = cfg_overrides.get("task_ids_by_domain") or {}
    num_tasks = cfg_overrides.get("num_tasks")
    tau2_python = cfg_overrides.get("tau2_python", _TAU2_PYTHON_DEFAULT)
    tau2_data_dir = cfg_overrides.get("tau2_data_dir", _TAU2_DATA_DIR)

    # temperature 0.7 / top_p 0.8 / top_k 20). Greedy decoding (the previous
    agent_llm = f"openai/{server.served_model_name}"
    agent_llm_args_dict = {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "max_tokens": 8192,
    }
    agent_llm_args_dict.update(cfg_overrides.get("llm_args_agent", {}) or {})
    agent_llm_args_dict.update({
        "api_base": server.base_url + "/v1",
        "api_key": "EMPTY",
    })
    agent_llm_args = json.dumps(agent_llm_args_dict)

    hosted_base = os.environ.get("ENVOPT_HOSTED_API_BASE", "http://127.0.0.1:8812/v1")
    user_llm = cfg_overrides.get("llm_user", "openai/gpt-6.1-terra")
    user_llm_args_dict = cfg_overrides.get("llm_args_user", {
        "temperature": 0.0,
        "reasoning_effort": "none",
        "api_base": hosted_base,
        "api_key": "local",
        "max_completion_tokens": 8192,
    })
    user_llm_args = json.dumps(user_llm_args_dict)

    all_results = {}
    total_evaluated = 0
    total_passed = 0

    def run_one(domain: str) -> tuple[str, dict]:
        log.info("Running tau2-bench domain=%s", domain)
        domain_dir = output_dir / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        save_to = str(domain_dir / "results")

        native = cfg_overrides.get("native_entrypoint")
        entrypoint = [tau2_python, str(native or Path(__file__).with_name("native.py"))]
        cmd = [
            *entrypoint, "run",
            "--domain", domain,
            "--num-trials", str(num_trials),
            "--agent-llm", agent_llm,
            "--agent-llm-args", agent_llm_args,
            "--user", "user_simulator",
            "--user-llm", user_llm,
            "--user-llm-args", user_llm_args,
            "--task-split-name", task_split_name,
            "--max-steps", str(max_steps),
            "--max-concurrency", str(max_concurrency),
            "--save-to", save_to,
            "--log-level", "INFO",
            "--auto-resume",
        ]
        if task_ids_by_domain.get(domain):
            domain_task_ids = task_ids_by_domain[domain]
            cmd.extend(["--task-ids", *[str(tid) for tid in domain_task_ids]])
        elif task_ids:
            cmd.extend(["--task-ids", *[str(tid) for tid in task_ids]])
        if num_tasks is not None:
            cmd.extend(["--num-tasks", str(num_tasks)])
        if domain == "banking_knowledge" and retrieval_config:
            cmd.extend(["--retrieval-config", str(retrieval_config)])

        env = os.environ.copy()
        native_libs = env.get('ENVOPT_NATIVE_LIB_DIR')
        if native_libs:
            if not Path(native_libs).is_dir():
                raise RuntimeError('The configured native benchmark libraries are missing')
            env['LD_LIBRARY_PATH'] = native_libs + os.pathsep + env.get('LD_LIBRARY_PATH', '')
        for key in ("ENVOPT_API_KEY", "ENVOPT_LAB_TOKEN"):
            env.pop(key, None)
        env["TAU2_DATA_DIR"] = tau2_data_dir
        env["ENVOPT_TAU2_REPLAY_PROTOCOL"] = cfg_overrides.get("replay_protocol", "legacy")
        env["ENVOPT_TAU2_MESSAGE_PROTOCOL"] = cfg_overrides.get("message_protocol", "legacy")
        env["TAU2_UPSTREAM_ROOT"] = str(cfg_overrides.get("tau2_upstream_root", _TAU2_HOME))
        source = Path(env["TAU2_UPSTREAM_ROOT"]) / "src"
        if not (source / "tau2" / "__init__.py").is_file():
            raise RuntimeError("The configured Tau2 source is missing")
        env["PYTHONPATH"] = str(source) + os.pathsep + env.get("PYTHONPATH", "")
        env["OPENAI_API_KEY"] = "EMPTY"
        env["OPENAI_BASE_URL"] = hosted_base
        env["OPENAI_API_BASE"] = env["OPENAI_BASE_URL"]
        if domain == "banking_knowledge" and cfg_overrides.get("embedding"):
            env["ENVOPT_TAU3_EMBEDDING_SETTINGS"] = json.dumps(cfg_overrides["embedding"])
            if cfg_overrides.get("embedding_cache_dir"):
                env["ENVOPT_TAU3_EMBEDDING_CACHE_DIR"] = str(cfg_overrides["embedding_cache_dir"])
        if domain == "banking_knowledge" and native and cfg_overrides.get("llm_grader"):
            env["ENVOPT_TAU3_NL_GRADER_SETTINGS"] = json.dumps({
                "model": cfg_overrides["llm_grader"],
                "llm_args": cfg_overrides.get("llm_args_grader", {}),
            })
        if domain == "banking_knowledge" and retrieval_config in ("alltools", "openai_embeddings"):
            embedding_url = os.environ.get("ENVOPT_TAU3_EMBEDDING_BASE_URL", "")
            embedding_key = os.environ.get("ENVOPT_TAU3_EMBEDDING_API_KEY", "")
            if not embedding_url or not embedding_key:
                raise RuntimeError("Tau3 dense retrieval needs ENVOPT_TAU3_EMBEDDING_BASE_URL "
                                   "and ENVOPT_TAU3_EMBEDDING_API_KEY for text-embedding-3-large")
            env["OPENAI_BASE_URL"] = embedding_url
            env["OPENAI_API_BASE"] = embedding_url
            env["OPENAI_API_KEY"] = embedding_key
        scratch = None
        if domain == "banking_knowledge":
            sandbox_bin = os.environ.get("TAU3_SANDBOX_BIN", "")
            if sandbox_bin:
                env["PATH"] = sandbox_bin + os.pathsep + env.get("PATH", "")
            scratch = tempfile.TemporaryDirectory(prefix="envopt-tau3-", dir="/tmp")
            env["TMPDIR"] = scratch.name
        if not native:
            grader_model = cfg_overrides.get("llm_grader", user_llm)
            grader_args = {
                "temperature": 0.0, "reasoning_effort": "none",
                "max_completion_tokens": 8192,
                "api_base": hosted_base, "api_key": "local",
                **cfg_overrides.get("llm_args_grader", {}),
            }
            for purpose in ("NL_ASSERTIONS", "ENV_INTERFACE"):
                env[f"TAU2_DEFAULT_LLM_{purpose}_MODEL"] = grader_model
                env[f"TAU2_DEFAULT_LLM_{purpose}_ARGS_JSON"] = json.dumps(grader_args)

        domain_log = log_dir / f"tau2_{domain}.log"
        start = time.monotonic()
        log.info("CMD: %s", " ".join(cmd))

        try:
            with domain_log.open("w") as fp:
                proc = subprocess.run(
                    cmd, env=env, cwd=domain_dir, stdout=fp, stderr=subprocess.STDOUT,
                    timeout=7200,  # 2h max per domain
                )
        finally:
            if scratch is not None:
                scratch.cleanup()

        duration = time.monotonic() - start
        log.info("tau2 %s: rc=%d, %.0fs", domain, proc.returncode, duration)

        results_file = Path(save_to) / "results.json"
        if not results_file.exists():
            for candidate in [
                Path(f"{save_to}.json"),
                domain_dir / "results.json",
                Path(save_to),
                Path(tau2_data_dir) / "simulations" / save_to / "results.json",
                Path(tau2_data_dir) / "simulations" / f"{save_to}.json",
            ]:
                if candidate.exists() and candidate.is_file():
                    results_file = candidate
                    break

        domain_result = _parse_results(results_file, domain)

        standard_path = output_dir / domain / "results.json"
        if results_file.exists() and results_file != standard_path:
            standard_path.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(results_file, standard_path)
        return domain, domain_result

    with ThreadPoolExecutor(max_workers=max(1, len(domains))) as pool:
        for domain, domain_result in pool.map(run_one, domains):
            all_results[domain] = domain_result
            total_evaluated += domain_result.get("total", 0)
            total_passed += domain_result.get("passed", 0)

    metrics = {}
    for domain, res in all_results.items():
        if res["total"] > 0:
            metrics[domain] = res["passed"] / res["total"]
        else:
            metrics[domain] = 0.0

    if total_evaluated > 0:
        metrics["overall"] = total_passed / total_evaluated
    else:
        metrics["overall"] = 0.0

    summary = {
        "metrics": metrics,
        "simulations": all_results,
        "totals": {"evaluated": total_evaluated, "passed": total_passed},
    }

    (output_dir / "eval_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))

    log.info("tau2-bench complete: %s", metrics)
    return summary


def _parse_results(results_file: Path, domain: str) -> dict:
    """Parse tau2 results.json to extract pass counts."""
    if not results_file.exists():
        log.warning("Results file not found: %s", results_file)
        return {"domain": domain, "total": 0, "passed": 0, "simulations": []}

    try:
        data = json.loads(results_file.read_text())
    except (json.JSONDecodeError, OSError) as e:
        log.warning("Failed to read results %s: %s", results_file, e)
        return {"domain": domain, "total": 0, "passed": 0, "simulations": []}

    simulations = data.get("simulations", [])
    total = len(simulations)
    passed = 0

    for sim in simulations:
        reward_info = sim.get("reward_info")
        if reward_info and isinstance(reward_info, dict):
            reward = float(reward_info.get("reward", 0.0) or 0.0)
        elif reward_info and hasattr(reward_info, "reward"):
            reward = float(getattr(reward_info, "reward", 0.0) or 0.0)
        else:
            reward = 0.0
        if reward >= 1.0 - 1e-6:
            passed += 1

    return {
        "domain": domain,
        "total": total,
        "passed": passed,
        "pass_rate": passed / total if total > 0 else 0.0,
        "simulations": simulations,
    }
