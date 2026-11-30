"""VLLMServer — context manager owning the full vLLM serve lifecycle.

Why this exists
---------------
The eval phase MUST guarantee that GPU memory is released no matter how the
inner benchmark exits. A naked subprocess.Popen leaves TP=4 worker children
behind, and Megatron / vLLM both keep KV cache around even after the main
process dies. We:

1. On the local machine, refuse unexpected existing GPU processes.
2. Launch vLLM in its own process group (`os.setsid`).
3. Poll /v1/models for readiness; abort if the proc crashes mid-wait.
4. On __exit__: killpg(SIGTERM) → grace → killpg(SIGKILL) → verify VRAM.
"""
from __future__ import annotations

import logging
import json
import os
import sys
import shlex
import signal
import subprocess
import textwrap
import time
from pathlib import Path
from typing import Optional

import requests
import yaml

from .exceptions import VLLMStartupTimeout
from .gpu import assert_local_empty

log = logging.getLogger(__name__)

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _resolve_conda_prefix(cfg: dict, env: dict) -> str:
    """Resolve conda env prefix for vLLM serving.

    Priority:
      1. ``cfg["conda_prefix"]`` explicit YAML override
      2. ``$ENVOPT_CONDA_ENVS_DIR/<conda_env>``
      3. ``$CONDA_PREFIX`` only when no explicit runtime was configured

    Raises ``VLLMStartupTimeout`` (reused for config errors — we don't have a
    dedicated config exception class) with a clear remediation message.
    """
    if cfg.get("conda_prefix"):
        return str(cfg["conda_prefix"])
    envs_dir = env.get("ENVOPT_CONDA_ENVS_DIR")
    conda_env = cfg.get("conda_env", "envopt-lab")
    if envs_dir:
        return f"{envs_dir.rstrip('/')}/{conda_env}"
    if env.get("CONDA_PREFIX"):
        return env["CONDA_PREFIX"]
    raise VLLMStartupTimeout(
        "Cannot resolve conda env prefix for vLLM serving. "
        "Either (a) activate the conda env so $CONDA_PREFIX is set, "
        f"(b) set $ENVOPT_CONDA_ENVS_DIR to the dir containing '{conda_env}', "
        "or (c) add 'conda_prefix: /abs/path' to the serving config YAML. "
    )



def _toolchain(prefix: str, env: dict) -> dict:
    """C compilers and ptxas for Triton JIT when the host lacks a system toolchain."""
    import shutil
    roots = [Path(prefix), Path(prefix).with_name("envopt-slime")]
    def find(names):
        for name in names:
            found = shutil.which(name)
            if found:
                return found
            for root in roots:
                path = root / "bin" / name
                if path.is_file() and os.access(path, os.X_OK):
                    return str(path)
        return ""
    out = {}
    if "CC" not in env:
        cc = find(("gcc", "cc", "x86_64-conda-linux-gnu-cc"))
        if cc:
            out["CC"] = cc
    if "CXX" not in env:
        cxx = find(("g++", "c++", "x86_64-conda-linux-gnu-c++"))
        if cxx:
            out["CXX"] = cxx
    if "TRITON_PTXAS_PATH" not in env:
        ptxas = find(("ptxas",))
        if not ptxas:
            bundled = sorted(Path(prefix).glob("lib/python3*/site-packages/triton/backends/nvidia/bin/ptxas"))
            ptxas = str(bundled[0]) if bundled else ""
        if ptxas:
            out["TRITON_PTXAS_PATH"] = ptxas
    return out

class VLLMServer:
    def __init__(self, config_yaml: Path, checkpoint_path: Path, log_dir: Path):
        self.config_path = Path(config_yaml)
        self.checkpoint_path = Path(checkpoint_path)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        with self.config_path.open() as f:
            self.cfg = yaml.safe_load(f) or {}

        self.proc: Optional[subprocess.Popen] = None
        self._pgid: Optional[int] = None
        self._log_fp = None

    @property
    def served_model_name(self) -> str:
        return self.cfg["served_model_name"]

    @property
    def base_url(self) -> str:
        return f"http://{self.cfg['host']}:{self.cfg['port']}"

    def __enter__(self) -> "VLLMServer":
        self._preflight()
        try:
            self._launch()
            self._wait_healthy()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self._teardown()
        finally:
            self._verify_gpu_released()

    def _preflight(self) -> None:
        assert_local_empty(self.log_dir / "preflight.log")

    def _build_env(self) -> dict:
        env = os.environ.copy()
        conda_prefix = _resolve_conda_prefix(self.cfg, env)
        cuda_home = ""
        existing_cuda_home = env.get("CUDA_HOME") or ""
        if existing_cuda_home and (Path(existing_cuda_home) / "bin" / "nvcc").exists():
            cuda_home = existing_cuda_home
        else:
            for candidate in ("/usr/local/cuda", conda_prefix):
                if candidate and (Path(candidate) / "bin" / "nvcc").exists():
                    cuda_home = candidate
                    break
        if not cuda_home:
            cuda_home = conda_prefix
        stubs = f"{cuda_home}/targets/x86_64-linux/lib/stubs"
        cuda_libs = ":".join(
            str(p) for p in (Path(cuda_home) / "lib64", Path(cuda_home) / "lib")
            if p.exists()
        )
        env.update({
            "PATH": f"{conda_prefix}/bin:{cuda_home}/bin:{env.get('PATH', '')}",
            "CUDA_HOME": cuda_home,
            "LIBRARY_PATH": f"{stubs}:/usr/lib/x86_64-linux-gnu:{env.get('LIBRARY_PATH', '')}",
            "LD_LIBRARY_PATH": f"{cuda_libs}:/usr/lib/x86_64-linux-gnu:{env.get('LD_LIBRARY_PATH', '')}",
            "CUDA_VISIBLE_DEVICES": str(self.cfg["cuda_visible_devices"]),
            "VLLM_LOGGING_LEVEL": "INFO",
            "VLLM_USE_FLASHINFER_SAMPLER": str(
                self.cfg.get(
                    "VLLM_USE_FLASHINFER_SAMPLER",
                    self.cfg.get("vllm_use_flashinfer_sampler", "0"),
                )
            ),
        })
        env.update(_toolchain(conda_prefix, env))
        return env

    def _build_cmd(self) -> list[str]:
        cfg = self.cfg
        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(self.checkpoint_path),
            "--served-model-name", cfg["served_model_name"],
            "--host", str(cfg["host"]),
            "--port", str(cfg["port"]),
            "--dtype", cfg["dtype"],
            "--gpu-memory-utilization", str(cfg["gpu_memory_utilization"]),
            "--max-model-len", str(cfg["max_model_len"]),
            "--tensor-parallel-size", str(cfg["tp"]),
        ]
        if int(cfg.get("dp", 1) or 1) > 1:
            cmd += ["--data-parallel-size", str(int(cfg["dp"]))]
        if "enable_prefix_caching" in cfg:
            prefix_caching = cfg["enable_prefix_caching"]
            if not isinstance(prefix_caching, bool):
                raise VLLMStartupTimeout(
                    "enable_prefix_caching must be true or false when specified")
            cmd.append(
                "--enable-prefix-caching" if prefix_caching
                else "--no-enable-prefix-caching")
        if cfg.get("enforce_eager"):
            cmd.append("--enforce-eager")
        if cfg.get("enable_auto_tool_choice"):
            cmd.append("--enable-auto-tool-choice")
        if cfg.get("tool_call_parser"):
            cmd += ["--tool-call-parser", cfg["tool_call_parser"]]
        if cfg.get("tool_parser_plugin"):
            cmd += ["--tool-parser-plugin", str(_PACKAGE_ROOT / cfg["tool_parser_plugin"])]
        if cfg.get("reasoning_parser"):
            cmd += ["--reasoning-parser", cfg["reasoning_parser"]]
        if cfg.get("generation_config"):
            cmd += ["--generation-config", cfg["generation_config"]]
        if cfg.get("rope_scaling"):
            cmd += ["--hf-overrides", json.dumps({"rope_scaling": cfg["rope_scaling"]})]
        if cfg.get("language_model_only"):
            cmd.append("--language-model-only")
        if cfg.get("chat_template"):
            cmd += ["--chat-template", str(_PACKAGE_ROOT / cfg["chat_template"])]
        return cmd


    def _launch(self) -> None:
        cmd = self._build_cmd()
        env = self._build_env()
        log_path = self.log_dir / "vllm.log"
        self._log_fp = log_path.open("a")
        log.info("Launching vLLM: %s", " ".join(cmd))
        self.proc = subprocess.Popen(
            cmd, env=env,
            stdout=self._log_fp, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._pgid = self.proc.pid  # start_new_session makes the child the group leader.

    def _wait_healthy(self) -> None:
        url = self.base_url + self.cfg.get("healthcheck_url_path", "/v1/models")
        timeout = float(self.cfg.get("healthcheck_total_timeout_sec", 300))
        interval = float(self.cfg.get("healthcheck_interval_sec", 2))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rc = self.proc.poll() if self.proc else 0
            if rc is not None:
                raise VLLMStartupTimeout(
                    f"vllm crashed during startup (rc={rc}) — see {self.log_dir/'vllm.log'}"
                )
            try:
                r = requests.get(url, timeout=2)
                r.raise_for_status()
                if url.rstrip("/").endswith("/v1/models"):
                    models = r.json().get("data", [])
                    model_ids = {
                        str(model.get("id")) for model in models
                        if isinstance(model, dict) and model.get("id")
                    }
                    if self.served_model_name not in model_ids:
                        raise VLLMStartupTimeout(
                            "health endpoint belongs to a different vLLM server: "
                            f"expected {self.served_model_name!r}, got {sorted(model_ids)!r}")
                log.info("vLLM healthy at %s", url)
                return
            except Exception:
                pass
            time.sleep(interval)
        raise VLLMStartupTimeout(
            f"vllm did not become healthy within {timeout}s at {url}"
        )

    def _teardown(self) -> None:
        if self.proc is None:
            return
        if self._pgid is not None:
            try:
                os.killpg(self._pgid, signal.SIGTERM)
                time.sleep(self.cfg.get("teardown_sigterm_grace_sec", 30))
                try:
                    os.killpg(self._pgid, 0)
                except ProcessLookupError:
                    pass
                else:
                    os.killpg(self._pgid, signal.SIGKILL)
                    time.sleep(self.cfg.get("teardown_sigkill_grace_sec", 10))
            except ProcessLookupError:
                pass
        try:
            self.proc.wait(timeout=5)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass
        if self._log_fp:
            try:
                self._log_fp.close()
            except Exception:
                pass

    def _verify_gpu_released(self) -> None:
        assert_local_empty(self.log_dir / "gpu_cleanup.json")
