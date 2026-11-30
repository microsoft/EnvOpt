"""Benchmark evaluation with a local vLLM server."""
from __future__ import annotations

import ast
import json
import logging
import os
import shlex
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)


def run_eval_phase(checkpoint_path: Path, iteration_dir: Path, cfg: dict,
                   *, mode: str = "mock", mock_eval_results: Optional[dict] = None,
                   benchmark: Optional[str] = None,
                   completed_repeats: tuple[int, ...] = ()) -> dict:
    """Run mock evaluation or dispatch a named adapter through one path."""
    iteration_dir = Path(iteration_dir)
    eval_dir = iteration_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    name = benchmark or mode

    if name == "mock":
        results = mock_eval_results or {"cases": [], "totals": {}}
        metrics = results.get("metrics") or {"mock": {"pass_rate": 1.0}}
        (eval_dir / "eval_results.json").write_text(json.dumps(results, indent=2))
        return {"metrics": metrics, "eval_results": results}

    raw_repeats = cfg.get("num_repeats", 1)
    if isinstance(raw_repeats, bool):
        raise ValueError("eval.num_repeats must be an integer >= 1")
    try:
        num_repeats = int(raw_repeats)
    except (TypeError, ValueError) as exc:
        raise ValueError("eval.num_repeats must be an integer >= 1") from exc
    if num_repeats < 1 or str(num_repeats) != str(raw_repeats).strip():
        raise ValueError("eval.num_repeats must be an integer >= 1")
    if (len(set(completed_repeats)) != len(completed_repeats)
            or any(type(i) is not int or not 0 <= i < num_repeats for i in completed_repeats)):
        raise ValueError("completed_repeats must contain distinct in-range repeat indices")
    if completed_repeats and num_repeats == 1:
        raise ValueError("Partial-repeat recovery requires repeated evaluation")
    for i in completed_repeats:
        _read_completed_repeat(name, eval_dir / f"repeat_{i:03d}", cfg)
    if num_repeats == 1:
        return _run_adapter_eval(name, checkpoint_path, eval_dir, cfg)
    reuse = cfg.get("reuse_serving_across_repeats", False)
    if type(reuse) is not bool:
        raise ValueError("eval.reuse_serving_across_repeats must be a boolean")
    if reuse:
        return _run_repeated_with_serving(name, checkpoint_path, eval_dir, cfg, num_repeats,
                                          completed_repeats=completed_repeats)
    return _run_repeated_eval(
        name, checkpoint_path, eval_dir, cfg, num_repeats,
        completed_repeats=completed_repeats)


def _run_adapter_eval(name: str, checkpoint_path: Path, eval_dir: Path,
                      cfg: dict, *, server=None) -> dict:
    """Run one adapter eval and fail closed on incomplete infrastructure output."""
    from .runtime.serving import VLLMServer
    from .benchmarks import get_adapter
    from .benchmarks.base import write_eval_cases

    serving_config = Path(cfg["serving_config"])
    log_dir = eval_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    adapter = get_adapter(name)
    bench_cfg = dict(cfg.get(name, {}) or {})
    if "task_ids_by_domain" in bench_cfg:
        task_ids = bench_cfg.pop("task_ids_by_domain")
    elif "task_ids_by_domain" in cfg:
        task_ids = cfg["task_ids_by_domain"]
    else:
        task_ids = None
    if task_ids is not None:
        if not isinstance(task_ids, dict) or not task_ids:
            raise RuntimeError(f"{name}_empty_task_selection")
        empty_groups = sorted(
            str(group) for group, ids in task_ids.items()
            if not isinstance(ids, list) or not ids)
        if empty_groups:
            raise RuntimeError(
                f"{name}_empty_task_groups: {', '.join(empty_groups)}")

    try:
        scope = nullcontext(server) if server is not None else VLLMServer(serving_config, Path(checkpoint_path), log_dir)
        with scope as server:
            result = _run_adapter_with_infra_retries(
                adapter, server, checkpoint_path, eval_dir, log_dir,
                bench_cfg, task_ids, int(cfg.get("infra_retries", 2)))
    except Exception as e:  # benchmark subprocess / serving crashed -> infra fail
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "eval_infra_failure.json").write_text(json.dumps({
            "phase": "EVAL", "reason": f"{name}_infrastructure_error",
            "error": str(e), "error_type": type(e).__name__,
        }, indent=2, ensure_ascii=False))
        from .runtime.exceptions import EvaluationProtocolError
        if isinstance(e, EvaluationProtocolError):
            raise
        raise RuntimeError(f"{name}_infrastructure_error") from e

    infra_failure = (result.raw or {}).get("_infra_failure")
    evaluated = _coerce_count((result.totals or {}).get("evaluated"))
    for case in result.cases:
        if not case.record_id:
            case.record_id = case.case_id
    case_ids = [case.case_id for case in result.cases]
    validation_error = None
    if infra_failure is not None:
        validation_error = infra_failure
    elif evaluated == 0:
        validation_error = {"error": "benchmark evaluated 0 cases", "evaluated": 0}
    elif evaluated != len(result.cases):
        validation_error = {
            "error": "normalized all-case count does not match benchmark total",
            "evaluated": evaluated,
            "normalized_cases": len(result.cases),
        }
    elif len(case_ids) != len(set(case_ids)):
        validation_error = {"error": "duplicate normalized case_id"}
    elif task_ids is not None:
        expected_case_ids = {
            f"{group}:{case_id}"
            for group, ids in task_ids.items()
            for case_id in ids
        }
        actual_case_ids = set(case_ids)
        if actual_case_ids != expected_case_ids:
            validation_error = {
                "error": "normalized case IDs do not match requested split",
                "missing_case_ids": sorted(expected_case_ids - actual_case_ids),
                "unexpected_case_ids": sorted(actual_case_ids - expected_case_ids),
            }

    if validation_error is not None:
        reason = str(validation_error.get(
            "reason", f"{name}_infrastructure_error"))
        failure = {"phase": "EVAL", **validation_error, "reason": reason}
        (eval_dir / "eval_infra_failure.json").write_text(
            json.dumps(failure, indent=2, ensure_ascii=False))
        raise RuntimeError(reason)

    stale_failure = eval_dir / "eval_infra_failure.json"
    if stale_failure.exists():
        stale_failure.unlink()
    results_dict = result.to_dict()
    (eval_dir / "eval_results.json").write_text(
        json.dumps(results_dict, indent=2, ensure_ascii=False, default=str))
    write_eval_cases(eval_dir, result.cases)
    return {"metrics": result.metrics, "eval_results": results_dict}


def _run_adapter_with_infra_retries(adapter, server, checkpoint_path: Path,
                                    eval_dir: Path, log_dir: Path, bench_cfg: dict,
                                    task_ids, retries: int):
    """Retry only incomplete/infra attempts while keeping the model server live.

    A benchmark-native failure is a scored case. A refused port-forward,
    provider timeout, or missing result row is not. Each retry gets a fresh
    native artifact directory so harness auto-resume cannot mistake an
    infrastructure-error row for completed work.
    """
    from .runtime.exceptions import EvaluationProtocolError
    attempts = max(0, int(retries)) + 1
    last_error = None
    attempt_cfg = dict(bench_cfg)
    if bench_cfg.get('reuse_completed_cases'):
        attempt_cfg['_attempt_group_dir'] = str(Path(eval_dir).resolve())
    for index in range(attempts):
        attempt_dir = (Path(eval_dir) if index == 0
                       else Path(eval_dir) / f"infra_retry_{index:02d}")
        attempt_log = (Path(log_dir) if index == 0
                       else Path(log_dir) / f"infra_retry_{index:02d}")
        attempt_dir.mkdir(parents=True, exist_ok=True)
        attempt_log.mkdir(parents=True, exist_ok=True)
        try:
            result = adapter.run_eval(
                server=server, checkpoint=Path(checkpoint_path),
                eval_dir=attempt_dir, log_dir=attempt_log,
                cfg=dict(attempt_cfg), task_ids=task_ids)
            failure = (result.raw or {}).get("_infra_failure")
            if failure is None:
                return result
            last_error = RuntimeError(str(failure))
        except EvaluationProtocolError:
            raise  # Preserve the defect; do not retry a whole split hoping it disappears.
        except Exception as exc:  # transport/native harness failure
            last_error = exc
        if index + 1 < attempts:
            log.warning("benchmark infra attempt %d/%d failed: %s; retrying",
                        index + 1, attempts, last_error)
    assert last_error is not None
    raise last_error


def _shard_task_ids(task_ids: dict, n: int) -> list:
    """Round-robin split {group: [ids]} into up to n non-empty shards."""
    shards = [dict() for _ in range(n)]
    for group, ids in task_ids.items():
        ids = list(ids)
        for i in range(n):
            part = ids[i::n]
            if part:
                shards[i][group] = part
    return [s for s in shards if s]


def _metrics_from_cases(cases: list, aggregation: str = "task_weighted") -> dict:
    if not cases:
        return {"overall": 0.0}
    metrics = {
        "overall": sum(1 for c in cases if c.passed) / len(cases),
        "mean_reward": sum(float(c.reward) for c in cases) / len(cases),
    }
    by_cat: dict = {}
    for c in cases:
        by_cat.setdefault(c.category or "unknown", []).append(1 if c.passed else 0)
    for cat, vals in by_cat.items():
        metrics[cat] = sum(vals) / len(vals)
        rewards = [float(c.reward) for c in cases
                   if (c.category or "unknown") == cat]
        metrics[f"mean_reward_{cat}"] = sum(rewards) / len(rewards)
    if aggregation == "domain_macro":
        metrics["task_weighted"] = metrics["overall"]
        metrics["overall"] = sum(metrics[cat] for cat in by_cat) / len(by_cat)
    elif aggregation != "task_weighted":
        raise ValueError(f"Unsupported overall aggregation: {aggregation}")
    return metrics


def _read_completed_repeat(name, repeat_dir, cfg):
    """Read only a validated complete repeat; never reuse partial native output."""
    from .benchmarks.base import read_eval_cases
    import math

    if (repeat_dir / 'eval_infra_failure.json').exists():
        raise ValueError(f"Cannot reuse failed repeat: {repeat_dir.name}")
    result = json.loads((repeat_dir / 'eval_results.json').read_text())
    rows = read_eval_cases(repeat_dir) or []
    ids = [str(row.get('case_id', '')) for row in rows]
    selection = cfg.get(name, {}).get('task_ids_by_domain', cfg.get('task_ids_by_domain'))
    expected = {f'{group}:{case}' for group, cases in selection.items() for case in cases} if selection else None
    metrics = result.get('metrics', {})
    if (not rows or '' in ids or len(set(ids)) != len(ids)
            or _coerce_count(result.get('totals', {}).get('evaluated')) != len(rows)
            or (expected is not None and set(ids) != expected)
            or not metrics or any(not math.isfinite(float(v)) for v in metrics.values())):
        raise ValueError(f"Incomplete retained repeat: {repeat_dir.name}")
    return {'metrics': metrics, 'eval_results': result}


def _run_repeated_with_serving(name, checkpoint_path, eval_dir, cfg, num_repeats,
                               *, completed_repeats=()):
    """Keep weights live; task state, adapter invocation and artifacts remain per repeat."""
    from .runtime.serving import VLLMServer

    log_dir = eval_dir / "serving"
    log_dir.mkdir(parents=True, exist_ok=True)
    scope = VLLMServer(Path(cfg["serving_config"]), Path(checkpoint_path), log_dir)
    record = {"protocol": "shared_checkpoint_repeats_v1", "checkpoint": str(checkpoint_path),
              "repeats": num_repeats, "logs": "serving", "state": "starting"}
    marker = eval_dir / "serving.json"
    marker.write_text(json.dumps(record, indent=2))
    try:
        with scope as server:
            record.update(state="running", pods=getattr(server, "pod_count", 1))
            marker.write_text(json.dumps(record, indent=2))
            result = _run_repeated_eval(name, checkpoint_path, eval_dir, cfg, num_repeats, server=server,
                                        completed_repeats=completed_repeats)
        record["state"] = "closed"
        return result
    except BaseException:
        record["state"] = "failed"
        raise
    finally:
        marker.write_text(json.dumps(record, indent=2))


def _run_repeated_eval(name: str, checkpoint_path: Path, eval_dir: Path,
                       cfg: dict, num_repeats: int, *, server=None,
                       completed_repeats: tuple[int, ...] = ()) -> dict:
    from .benchmarks.base import read_eval_cases, write_eval_cases

    attempts: list[dict] = []
    repeat_results: list[dict] = []
    expected_case_ids: set[str] | None = None
    expected_metric_keys: set[str] | None = None

    for repeat_index in range(num_repeats):
        repeat_dir = eval_dir / f"repeat_{repeat_index:03d}"
        try:
            output = (_read_completed_repeat(name, repeat_dir, cfg) if repeat_index in completed_repeats
                      else _run_adapter_eval(name, checkpoint_path, repeat_dir, cfg, server=server))
        except Exception as error:
            _write_repeat_failure(eval_dir, repeat_index, str(error))
            raise

        rows = read_eval_cases(repeat_dir) or []
        case_ids = {str(row.get("case_id", "")) for row in rows}
        metric_keys = set(output["metrics"])
        if (not rows or len(case_ids) != len(rows)
                or (expected_case_ids is not None and case_ids != expected_case_ids)
                or (expected_metric_keys is not None
                    and metric_keys != expected_metric_keys)):
            _write_repeat_failure(
                eval_dir, repeat_index,
                "repeat case IDs or metric keys differ from repeat_000")
            raise RuntimeError(f"{name}_repeat_incomplete")
        expected_case_ids = case_ids
        expected_metric_keys = metric_keys

        for row in rows:
            attempt = dict(row)
            attempt["repeat_index"] = repeat_index
            attempt["record_id"] = (
                f"repeat_{repeat_index:03d}:{attempt['case_id']}")
            attempts.append(attempt)
        repeat_results.append({
            "repeat_index": repeat_index,
            "path": repeat_dir.name,
            "metrics": output["metrics"],
            "totals": output["eval_results"].get("totals", {}),
        })

    metric_stats = _aggregate_metrics(
        [repeat["metrics"] for repeat in repeat_results])
    metrics = {key: stats["mean"] for key, stats in metric_stats.items()}
    groups = _group_attempts(attempts)
    stable_pass = sum(group["status"] == "stable_pass" for group in groups)
    stable_fail = sum(group["status"] == "stable_fail" for group in groups)
    unstable = sum(group["status"] == "unstable" for group in groups)
    totals = {
        "evaluated": len(groups),
        "passed": stable_pass,
        "failed": stable_fail + unstable,
        "attempts": len(attempts),
        "stable_pass": stable_pass,
        "stable_fail": stable_fail,
        "unstable": unstable,
    }
    aggregate = {
        "metrics": metrics,
        "metric_stats": metric_stats,
        "totals": totals,
        "repeats": repeat_results,
        "case_groups": groups,
    }
    (eval_dir / "eval_results.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False, default=str))
    write_eval_cases(eval_dir, attempts)
    (eval_dir / "case_groups.json").write_text(
        json.dumps(groups, indent=2, ensure_ascii=False))
    return {
        "metrics": metrics,
        "metric_stats": metric_stats,
        "eval_results": aggregate,
    }


def _aggregate_metrics(repeats: list[dict]) -> dict:
    aggregate = {}
    for key in repeats[0]:
        values = [float(metrics[key]) for metrics in repeats]
        aggregate[key] = {
            "values": values,
            "mean": statistics.mean(values),
            "std": statistics.pstdev(values),
            "min": min(values),
            "max": max(values),
            "n": len(values),
        }
    return aggregate


def _group_attempts(attempts: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for attempt in attempts:
        grouped.setdefault(str(attempt["case_id"]), []).append(attempt)

    groups = []
    for case_id, rows in grouped.items():
        passed = [
            bool(row.get("passed")) if row.get("passed") is not None
            else float(row.get("reward", 0.0) or 0.0) >= 1.0 - 1e-6
            for row in rows
        ]
        pass_count = sum(passed)
        status = ("stable_pass" if pass_count == len(rows)
                  else "stable_fail" if pass_count == 0 else "unstable")
        groups.append({
            "case_id": case_id,
            "benchmark": rows[0].get("benchmark", ""),
            "category": rows[0].get("category", ""),
            "record_ids": [row["record_id"] for row in rows],
            "pass_count": pass_count,
            "fail_count": len(rows) - pass_count,
            "status": status,
        })
    return groups


def _write_repeat_failure(eval_dir: Path, repeat_index: int, error: str) -> None:
    (eval_dir / "eval_infra_failure.json").write_text(json.dumps({
        "phase": "EVAL",
        "reason": "repeat_eval_infrastructure_error",
        "repeat_index": repeat_index,
        "error": error,
    }, indent=2, ensure_ascii=False))


def _coerce_count(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None
