"""tau2 benchmark adapter and native-artifact normalization."""
from __future__ import annotations

from functools import lru_cache

import json
import os
from pathlib import Path
from typing import Any, Iterator, Optional

from ..base import BenchmarkAdapter, EvalCase, EvalResult


class Tau2Adapter(BenchmarkAdapter):
    name = "tau2_bench"

    def run_eval(self, server, checkpoint: Path, eval_dir: Path,
                 log_dir: Path, cfg: dict,
                 task_ids: Optional[dict] = None) -> EvalResult:
        from .runner import run_tau2_bench

        tau2_cfg = _tau2_cfg_with_defaults(cfg)
        if task_ids is not None:
            tau2_cfg["task_ids_by_domain"] = task_ids

        summary = run_tau2_bench(
            server=server,
            output_dir=eval_dir / "tau2_bench",
            log_dir=log_dir,
            cfg_overrides=tau2_cfg,
        )

        infra_failure = _eval_infra_failure(summary)
        totals = _normalized_totals(summary)
        return EvalResult(
            metrics=summary.get("metrics", {}),
            totals=totals,
            cases=_load_eval_cases(
                eval_dir, summary,
                retrieval_config=tau2_cfg.get("retrieval_config")),
            raw={**summary, "_infra_failure": infra_failure},
        )

    def load_or_create_split(self, splits_dir: Path, cfg: dict,
                             seed: int) -> tuple[dict, dict]:
        root = Path(splits_dir)
        eval_path = root / "eval_split.json"
        test_path = root / "test_split.json"
        meta_path = root / "tau2_split_meta.json"
        normalized = _tau2_cfg_with_defaults(cfg)
        domains = sorted(str(domain) for domain in normalized["domains"])
        data_dir = Path(normalized["tau2_data_dir"])
        from .split import SPLIT_PROTOCOL, make_split, split_fingerprint
        identity = {
            "schema_version": 2,
            "strategy": SPLIT_PROTOCOL,
            "seed": int(seed),
            "domains": domains,
            "data_dir": str(data_dir.resolve()),
            "dataset_sha256": split_fingerprint(domains, data_dir),
        }
        if eval_path.is_file() and test_path.is_file():
            if not meta_path.exists():
                return json.loads(eval_path.read_text()), json.loads(test_path.read_text())
            if json.loads(meta_path.read_text()) == identity:
                return json.loads(eval_path.read_text()), json.loads(test_path.read_text())
        eval_split, test_split = make_split(
            seed=seed, data_dir=data_dir, domains=domains)
        root.mkdir(parents=True, exist_ok=True)
        eval_path.write_text(json.dumps(eval_split, indent=2))
        test_path.write_text(json.dumps(test_split, indent=2))
        meta_path.write_text(json.dumps(identity, indent=2))
        return eval_split, test_split

    def private_paths(self, cfg: dict) -> list[Path]:
        normalized = _tau2_cfg_with_defaults(cfg)
        return [Path(normalized["tau2_data_dir"])]

    def with_private_paths(self, cfg: dict, paths: list[Path]) -> dict:
        if len(paths) != 1:
            raise ValueError("tau2_bench requires exactly one staged data directory")
        bound = dict(cfg)
        bound["tau2_data_dir"] = str(paths[0])
        return bound


def _tau2_cfg_with_defaults(cfg: dict) -> dict:
    """Apply the currently supported tau2 defaults in one adapter-owned place."""
    upstream_root = os.environ.get(
        "TAU2_UPSTREAM_ROOT", str(Path.home() / "benchmark-sources" / "tau2-bench"))
    envs_dir = os.environ.get(
        "ENVOPT_CONDA_ENVS_DIR", str(Path.home() / "miniconda3" / "envs"))
    tau2_cfg = dict(cfg or {})
    tau2_cfg.setdefault(
        "tau2_python", os.environ.get(
            "TAU2_PYTHON", str(Path(envs_dir) / "tau2-bench" / "bin" / "python")))
    tau2_cfg.setdefault("tau2_upstream_root", upstream_root)
    tau2_cfg.setdefault("tau2_data_dir", f"{upstream_root}/data")
    tau2_cfg.setdefault("domains", ["airline"])
    tau2_cfg.setdefault("num_trials", 1)
    tau2_cfg.setdefault("max_concurrency", 16)
    tau2_cfg.setdefault("llm_user", "openai/gpt-6.1-terra")
    tau2_cfg["llm_args_user"] = {
        "temperature": 0.0,
        "reasoning_effort": "none",
        "api_base": "http://127.0.0.1:8812/v1",
        "api_key": "local",
        "max_completion_tokens": 8192,
        **(tau2_cfg.get("llm_args_user") or {}),
    }
    return tau2_cfg


def _normalized_totals(summary: dict) -> dict:
    totals = summary.get("totals") or {}
    evaluated = _evaluated_count(summary) or 0
    passed_value = totals.get("passed")
    if passed_value is None:
        overall = float((summary.get("metrics") or {}).get("overall", 0.0) or 0.0)
        passed = round(overall * evaluated)
    else:
        passed = int(passed_value or 0)
    return {
        "evaluated": evaluated,
        "passed": passed,
        "failed": max(evaluated - passed, 0),
    }


def _load_eval_cases(eval_dir: Path, summary: Optional[dict] = None,
                     retrieval_config: Optional[str] = None) -> list[EvalCase]:
    """Translate every native tau2 simulation without discarding raw fields."""
    cases: list[EvalCase] = []
    result_files: list[Path] = []
    seen_files: set[Path] = set()
    for root in (Path(eval_dir) / "tau2_bench", Path(eval_dir) / "tau2"):
        for pattern in ("results/*/results.json", "*/results.json"):
            for results_file in sorted(root.glob(pattern)):
                try:
                    identity = results_file.resolve()
                except OSError:
                    identity = results_file
                if identity in seen_files:
                    continue
                seen_files.add(identity)
                result_files.append(results_file)

    for results_file in result_files:
        try:
            data = json.loads(results_file.read_text())
        except (OSError, ValueError):
            continue

        domain = results_file.parent.name
        schema_path = results_file.parent / "tool_schemas.json"
        native_tools = json.loads(schema_path.read_text()) if schema_path.is_file() else None
        system_path = results_file.parent / "agent_system_messages.json"
        native_system = json.loads(system_path.read_text()) if system_path.is_file() else None
        tasks = {
            str(task.get("id") or task.get("task_id")): task
            for task in data.get("tasks", [])
            if isinstance(task, dict) and (task.get("id") or task.get("task_id"))
        }
        for simulation in data.get("simulations", []):
            if isinstance(simulation, dict):
                task_id = str(simulation.get("task_id", ""))
                cases.append(_simulation_case(
                    domain, simulation, tasks.get(task_id, {}),
                    retrieval_config=retrieval_config, tools=native_tools, system_messages=native_system))

    if not cases and summary:
        for domain, simulation in _iter_summary_simulations(summary):
            cases.append(_simulation_case(
                domain, simulation, {}, retrieval_config=retrieval_config))
    return cases


@lru_cache(maxsize=None)
def _domain_functions(domain: str, retrieval_config: Optional[str] = None) -> tuple:
    """The tools this domain's agent was given, as the API received them.

    `info.environment_info.tool_defs` is where a run would record them and is
    null in practice, so they come from the domain the run named. Cached: the
    environment costs seconds to construct and every case of a domain shares it.
    """
    try:
        from tau2.registry import registry
        kwargs = ({"retrieval_variant": retrieval_config}
                  if domain == "banking_knowledge" and retrieval_config else {})
        environment = registry.get_env_constructor(domain)(**kwargs)
        tools = environment.get_tools() or []
    except Exception:  # noqa: BLE001 — a missing domain is not a failed case
        return ()
    out = []
    for tool in tools:
        schema = getattr(tool, "openai_schema", None)
        if callable(schema):
            schema = schema()
        if isinstance(schema, dict):
            out.append(schema)
    return tuple(out)


def _simulation_case(domain: str, simulation: dict, task: dict,
                     retrieval_config: Optional[str] = None,
                     tools: Optional[list] = None, system_messages: Optional[list] = None) -> EvalCase:
    task_id = str(simulation.get("task_id", ""))
    reward_info = simulation.get("reward_info") or {}
    if isinstance(reward_info, dict) and "reward" in reward_info:
        reward = float(reward_info.get("reward", 0.0) or 0.0)
    else:
        reward = float(simulation.get("reward", 1.0 if simulation.get("pass") else 0.0) or 0.0)
    messages = simulation.get("messages") or []
    if system_messages and messages[:len(system_messages)] != system_messages:
        messages = system_messages + messages
    native = {
        key: value for key, value in simulation.items()
        if key not in ("messages", "reward_info")
    }
    return EvalCase(
        case_id=f"{domain}:{task_id}",
        benchmark="tau2_bench",
        category=domain,
        reward=reward,
        termination=str(simulation.get("termination_reason", "")),
        trajectory=_format_trajectory(messages),
        n_messages=len(messages),
        user_request=_first_visible_user(messages) or _task_request(task),
        bench_specific={
            "reward_info": reward_info,
            "task": task,
            "tools_used": _extract_tool_names(messages),
            "native": native,
        },
        passed=reward >= 1.0 - 1e-6,
        messages=messages,
        tools=tools,
        stats={
            key: simulation[key]
            for key in ("agent_cost", "user_cost", "ticks", "trial", "seed")
            if key in simulation
        },
    )


def _task_request(task: dict) -> str:
    if not task:
        return ""
    for key in ("description", "ticket"):
        value = task.get(key)
        if value:
            return str(value)
    scenario = task.get("user_scenario")
    if isinstance(scenario, dict):
        for key in ("instructions", "reason_for_call", "description"):
            if scenario.get(key):
                return str(scenario[key])
    return ""


def _first_visible_user(messages: list) -> str:
    """The request actually shown to the agent, not hidden simulator instructions."""
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""


def _extract_tool_names(messages: list) -> list[str]:
    names: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            name = call.get("name") or function.get("name")
            if name:
                names.add(str(name))
    return sorted(names)


def _format_trajectory(messages: list) -> str:
    """Preserve the former analyzer rendering; full messages remain on EvalCase."""
    lines = []
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role", "?")
            content = message.get("content", "")
            tool_calls = message.get("tool_calls", [])
            if tool_calls:
                for call in tool_calls:
                    function = call.get("function", {})
                    lines.append(
                        f"[{role}] TOOL_CALL: {function.get('name', '?')}"
                        f"({function.get('arguments', '')})")
            elif content:
                lines.append(f"[{role}] {str(content)[:300]}")
        else:
            lines.append(str(message)[:200])
    return "\n".join(lines[-30:])


_INFRA_ERROR_MARKERS = (
    "authenticationerror", "permissiondenied", "unauthorized", "forbidden",
    "apiconnectionerror", "connectionerror", "timeouterror",
    "apitimeouterror", "apierror", "internalservererror",
    "serviceunavailable", "servererror", "endpointconnectionerror",
    "ratelimiterror",
)


def _eval_infra_failure(summary: dict) -> Optional[dict]:
    simulations = list(_iter_summary_simulations(summary))
    evaluated = _evaluated_count(summary)
    examples = []
    infra_errors = 0
    for domain, simulation in simulations:
        termination = simulation.get("termination_reason")
        error_type = _simulation_error_type(simulation)
        if (_is_infra_termination(termination)
                or simulation.get("infra_error") is True
                or _is_infra_error_type(error_type)):
            infra_errors += 1
            if len(examples) < 5:
                examples.append(_failure_example(domain, simulation, error_type))

    if infra_errors == 0 and evaluated is not None and evaluated != 0:
        return None
    if not examples and simulations:
        domain, simulation = simulations[0]
        examples = [_failure_example(domain, simulation, None)]
    return {
        "phase": "EVAL",
        "reason": "tau2_infrastructure_error",
        "infra_errors": infra_errors,
        "evaluated": evaluated if evaluated is not None else 0,
        "examples": examples,
    }


def _iter_summary_simulations(summary: dict) -> Iterator[tuple[str, dict]]:
    seen_ids: set[int] = set()
    seen_rows: set[tuple[str, str, str, str]] = set()

    def emit(node: Any, domain: Optional[str] = None) -> Iterator[tuple[str, dict]]:
        for row_domain, simulation in _iter_simulations_inner(
                node, domain, seen_ids):
            key = (
                str(simulation.get("domain") or row_domain or "unknown"),
                str(simulation.get("task_id", "unknown")),
                str(simulation.get("termination_reason", "")),
                str(_simulation_error_type(simulation) or ""),
            )
            if key in seen_rows:
                continue
            seen_rows.add(key)
            yield row_domain, simulation

    yield from emit(summary.get("simulations"))
    yield from emit(summary.get("rows"))
    yield from _iter_metrics_rows(summary.get("metrics"), emit)
    native = summary.get("native_tau_eval")
    if isinstance(native, dict):
        yield from emit(native.get("simulations"))
        yield from emit(native.get("rows"))
        yield from _iter_metrics_rows(native.get("metrics"), emit)


def _iter_metrics_rows(metrics: Any, emit) -> Iterator[tuple[str, dict]]:
    if not isinstance(metrics, dict):
        return
    yield from emit(metrics.get("rows"))
    domains = metrics.get("domains")
    if not isinstance(domains, dict):
        return
    for domain, domain_metrics in domains.items():
        if isinstance(domain_metrics, dict):
            yield from emit(domain_metrics.get("rows"), str(domain))
        elif isinstance(domain_metrics, list):
            yield from emit(domain_metrics, str(domain))


def _iter_simulations_inner(node: Any, domain: Optional[str],
                            seen: set[int]) -> Iterator[tuple[str, dict]]:
    if isinstance(node, list):
        for item in node:
            yield from _iter_simulations_inner(item, domain, seen)
        return
    if not isinstance(node, dict):
        return
    if "simulations" in node:
        yield from _iter_simulations_inner(node["simulations"], domain, seen)
    if _looks_like_simulation(node):
        identity = id(node)
        if identity not in seen:
            seen.add(identity)
            yield str(node.get("domain") or domain or "unknown"), node
        return
    for key, value in node.items():
        if key == "simulations" or not isinstance(value, (dict, list)):
            continue
        next_domain = domain
        if domain is None and key not in {"metrics", "totals", "info"}:
            next_domain = str(key)
        yield from _iter_simulations_inner(value, next_domain, seen)


def _looks_like_simulation(node: dict) -> bool:
    return any(key in node for key in (
        "task_id", "termination_reason", "infra_error", "infra_error_type")) \
        or ("reward" in node and "pass" in node)


def _simulation_error_type(simulation: dict) -> Optional[str]:
    value = simulation.get("infra_error_type")
    if value is not None:
        return str(value)
    info = simulation.get("info")
    if not isinstance(info, dict) or info.get("error_type") is None:
        return None
    return str(info["error_type"])


def _is_infra_termination(value: Any) -> bool:
    text = str(value or "").lower()
    return "infrastructure_error" in text or text.endswith("infrastructure_error")


def _is_infra_error_type(value: Optional[str]) -> bool:
    if not value:
        return False
    text = value.lower()
    return _is_infra_termination(text) or any(
        marker in text for marker in _INFRA_ERROR_MARKERS)


def _evaluated_count(summary: dict) -> Optional[int]:
    totals = summary.get("totals")
    if isinstance(totals, dict):
        evaluated = _coerce_count(totals.get("evaluated"))
        if evaluated is not None:
            return evaluated
    evaluated = _metrics_evaluated_count(summary.get("metrics"))
    if evaluated is not None:
        return evaluated
    native = summary.get("native_tau_eval")
    if isinstance(native, dict):
        return _metrics_evaluated_count(native.get("metrics"))
    return None


def _metrics_evaluated_count(metrics: Any) -> Optional[int]:
    if not isinstance(metrics, dict):
        return None
    for container in (metrics.get("aggregate"), metrics):
        if not isinstance(container, dict):
            continue
        for key in ("evaluated", "simulation_count", "task_count"):
            count = _coerce_count(container.get(key))
            if count is not None:
                return count
    domains = metrics.get("domains")
    if not isinstance(domains, dict):
        return None
    counts = []
    for domain_metrics in domains.values():
        if not isinstance(domain_metrics, dict):
            continue
        for key in ("evaluated", "simulation_count", "task_count"):
            count = _coerce_count(domain_metrics.get(key))
            if count is not None:
                counts.append(count)
                break
    return sum(counts) if counts else None


def _coerce_count(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None


def _failure_example(domain: str, simulation: dict,
                     error_type: Optional[str]) -> dict:
    task_id = simulation.get("task_id")
    return {
        "domain": str(domain or "unknown"),
        "task_id": str(task_id if task_id is not None else "unknown"),
        "error_type": error_type or "unknown",
    }
