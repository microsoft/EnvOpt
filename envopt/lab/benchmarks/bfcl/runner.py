"""BFCL v4 benchmark runner.

Invokes the vendored ``bfcl_eval`` CLI (in the ``bfcl`` conda env) via
subprocess against an already-running vLLM OpenAI-compatible endpoint, then
parses the score output into metrics + failed cases. Adapted from the proven
BFCL v3 integration pattern (generate -> evaluate -> parse score JSONL).

Self-contained: the bfcl source is vendored at benchmarks/bfcl/upstream and
editable-installed into the ``bfcl`` env; this wrapper only shells out to it.
All output is redirected under ``eval_dir`` via ``BFCL_PROJECT_ROOT`` so the
vendored tree is never written to.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from ...runtime.exceptions import BFCLFailed

log = logging.getLogger(__name__)

_BFCL_UPSTREAM = Path(os.environ.get(
    "BFCL_HOME", str(Path.home() / "benchmark-sources" / "bfcl")))


def _resolve_bfcl_python(cfg: Optional[dict] = None) -> str:
    """Python that runs bfcl_eval: config override, else ENVOPT_CONDA_ENVS_DIR/bfcl."""
    if cfg and cfg.get("bfcl_python"):
        return str(cfg["bfcl_python"])
    return str(Path(os.environ.get("ENVOPT_CONDA_ENVS_DIR", "")) / "bfcl" / "bin" / "python")


def _build_env(server, cfg: dict, project_root: Path) -> dict:
    """Env for both generate and evaluate: point BFCL at our vLLM + redirect IO."""
    env = os.environ.copy()
    env["BFCL_HOME"] = str(_BFCL_UPSTREAM.resolve())
    env["PYTHONPATH"] = str(_BFCL_UPSTREAM.resolve())
    base_url = server.base_url
    if not base_url.rstrip("/").endswith("/v1"):
        base_url = base_url.rstrip("/") + "/v1"
    env.update({
        "REMOTE_OPENAI_BASE_URL": base_url,
        "OPENAI_BASE_URL": base_url,
        "REMOTE_OPENAI_MODEL_NAME": server.served_model_name,
        "REMOTE_OPENAI_API_KEY": "EMPTY",
        "OPENAI_API_KEY": "EMPTY",
        "LOCAL_SERVER_ENDPOINT": "127.0.0.1",
        "LOCAL_SERVER_PORT": _port_from_url(base_url),
        "BFCL_PROJECT_ROOT": str(project_root),
        "BFCL_MAX_INPUT_TOKENS": str(cfg.get("max_input_tokens", 24576)),
        "BFCL_MAX_TOKENS": str(cfg.get("max_output_tokens", 8192)),
    })
    tok = cfg.get("tokenizer_path")
    if cfg.get('policy_request'):
        env['ENVOPT_BFCL_POLICY_REQUEST'] = json.dumps(cfg['policy_request'])
    if tok:
        env["REMOTE_OPENAI_TOKENIZER_PATH"] = str(tok)
    data_root = cfg.get("data_root")
    if data_root:
        env["BFCL_DATA_ROOT"] = str(data_root)
    return env


def _port_from_url(url: str) -> str:
    try:
        return url.split(":")[2].split("/")[0]
    except Exception:
        return "10199"


def run_bfcl(server, output_dir: Path, log_dir: Path, cfg: dict,
             categories: list[str], case_ids: Optional[dict] = None) -> dict:
    """Run BFCL v4 generate + evaluate for the given categories.

    Returns {"metrics": {<cat>: acc, "overall": Z}, "cases": [...], "totals": {...}}.
    """
    output_dir = Path(output_dir).resolve(); output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(log_dir).resolve(); log_dir.mkdir(parents=True, exist_ok=True)
    project_root = output_dir
    for native_dir in (project_root / "result", project_root / "score"):
        if native_dir.exists():
            shutil.rmtree(native_dir)
        native_dir.mkdir(parents=True)

    bfcl_python = _resolve_bfcl_python(cfg)
    model = server.served_model_name
    cats_cli = ",".join(categories)
    env = _build_env(server, cfg, project_root)

    run_ids_flag = []
    if case_ids:
        ids_file = project_root / "test_case_ids_to_generate.json"
        ids_file.write_text(json.dumps(
            {c: list(case_ids.get(c, [])) for c in categories}, indent=2))
        run_ids_flag = ["--run-ids"]

    gen_log = log_dir / "bfcl_generate.log"
    gen_cmd = [
        bfcl_python, str(Path(__file__).with_name("native.py")), "generate",
        "--model", model,
        "--test-category", cats_cli,
        "--skip-server-setup",
        "--num-threads", str(int(cfg.get("num_threads", 16))),
        "--temperature", str(cfg.get("temperature", 0.0)),
        "--allow-overwrite",
        *run_ids_flag,
    ]
    _run(gen_cmd, env, gen_log, "generate")

    eval_log = log_dir / "bfcl_evaluate.log"
    eval_cmd = [
        bfcl_python, str(Path(__file__).with_name("native.py")), "evaluate",
        "--model", model,
        "--test-category", cats_cli,
        "--partial-eval",
    ]
    _run(eval_cmd, env, eval_log, "evaluate")

    data_root = Path(cfg["data_root"]) if cfg.get("data_root") else None
    metrics, cases, totals = _parse_score(
        project_root / "score", project_root / "result", data_root)
    import hashlib
    for case in cases:
        captured = project_root / "agent_inputs" / (hashlib.sha256(str(case["id"]).encode()).hexdigest() + ".json")
        if captured.exists():
            case["agent_recording"] = json.loads(captured.read_text())
    return {"metrics": metrics, "cases": cases, "totals": totals}


def _run(cmd: list, env: dict, log_file: Path, phase: str) -> None:
    with log_file.open("a") as fp:
        cp = subprocess.run(cmd, cwd=str(_BFCL_UPSTREAM), env=env,
                            stdout=fp, stderr=subprocess.STDOUT, check=False)
    if cp.returncode != 0:
        raise BFCLFailed(f"bfcl {phase} rc={cp.returncode}, see {log_file}")


def _jsonl(path: Path) -> list:
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _parse_score(score_dir: Path, result_dir: Path,
                 data_root: Path | None = None) -> tuple:
    """Parse BFCL native artifacts into metrics, all cases, and totals.

    Result JSONL files contain every evaluated case. Score JSONL files contain
    summaries plus failed-case details. Joining both by ``(category, id)`` keeps
    every model trajectory while preserving the richer failure diagnostics.
    """
    cases: list[dict] = []
    case_index: dict[tuple[str, str], int] = {}
    for result_file in sorted(result_dir.glob("**/BFCL_v*_*_result.json")):
        category = _artifact_category(result_file.stem, "result")
        metadata = _load_case_metadata(data_root, category)
        for row in _jsonl(result_file):
            source = metadata.get(str(row.get("id", "")), {})
            case = {
                "id": row.get("id", ""),
                "category": category,
                "expected": source.get("expected"),
                "question": source.get("question"),
                "functions": source.get("functions"),
                "gold": source.get("gold"),
                "actual": row.get("result"),
                "passed": True,
                "error": "",
                "error_type": "",
                "inference_log": row.get("inference_log") or [],
                "stats": {
                    key: row[key]
                    for key in ("input_token_count", "output_token_count", "latency")
                    if key in row
                },
                "native_result": row,
            }
            key = (category, str(case["id"]))
            case_index[key] = len(cases)
            cases.append(case)

    metrics: dict = {}
    correct_total = 0
    total_total = 0
    for score_file in sorted(score_dir.glob("**/BFCL_v*_*_score.json")):
        category = _artifact_category(score_file.stem, "score")
        rows = _jsonl(score_file)
        if not rows:
            continue
        summary, failures = rows[0], rows[1:]
        if "accuracy" in summary:
            try:
                metrics[category] = float(summary["accuracy"])
            except (TypeError, ValueError):
                pass
        try:
            correct_total += int(summary.get("correct_count", 0))
            total_total += int(summary.get("total_count", 0))
        except (TypeError, ValueError):
            pass

        for row in failures:
            failure = _bfcl_failure_row(row, category)
            key = (failure["category"], str(failure["id"]))
            index = case_index.get(key)
            if index is None:
                case_index[key] = len(cases)
                cases.append(failure)
            else:
                result_case = cases[index]
                failure["native_result"] = result_case.get("native_result")
                failure["stats"] = result_case.get("stats", {})
                for field in ("expected", "question", "functions", "gold"):
                    if failure.get(field) is None:
                        failure[field] = result_case.get(field)
                if not failure["inference_log"]:
                    failure["inference_log"] = result_case.get("inference_log", [])
                cases[index] = failure

    if total_total > 0:
        metrics["overall"] = correct_total / total_total
    totals = {
        "evaluated": int(total_total),
        "passed": int(correct_total),
        "failed": max(int(total_total) - int(correct_total), 0),
    }
    return metrics, cases, totals


def _load_case_metadata(data_root: Path | None, category: str) -> dict[str, dict]:
    """Load BFCL question/gold rows so passing cases retain their inputs."""
    if data_root is None:
        return {}
    questions = _jsonl(data_root / f"BFCL_v4_{category}.json") \
        if (data_root / f"BFCL_v4_{category}.json").is_file() else []
    gold_path = data_root / "possible_answer" / f"BFCL_v4_{category}.json"
    gold = _jsonl(gold_path) if gold_path.is_file() else []
    gold_by_id = {str(row.get("id", "")): row.get("ground_truth") for row in gold}
    return {
        str(row.get("id", "")): {
            "expected": row,
            "question": row.get("question"),
            "functions": row.get("function"),
            "gold": gold_by_id.get(str(row.get("id", ""))),
        }
        for row in questions
    }


def _artifact_category(stem: str, suffix: str) -> str:
    ending = f"_{suffix}"
    for prefix in ("BFCL_v4_", "BFCL_v3_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    return stem[:-len(ending)] if stem.endswith(ending) else stem


def _bfcl_failure_row(row: dict, fallback_category: str) -> dict:
    error = row.get("error", "") or ""
    if isinstance(error, list):
        error = "; ".join(str(item) for item in error)
    elif isinstance(error, dict):
        error = error.get("error_message") or str(error)
    prompt = row.get("prompt", {}) or {}
    actual = (row.get("model_result_decoded")
              or row.get("model_result_raw")
              or row.get("model_result")
              or row.get("response", ""))
    return {
        "id": row.get("id", ""),
        "category": row.get("test_category", fallback_category),
        "expected": prompt,
        "question": prompt.get("question") if isinstance(prompt, dict) else None,
        "functions": prompt.get("function") if isinstance(prompt, dict) else None,
        "gold": row.get("possible_answer"),
        "actual": actual,
        "passed": bool(row.get("valid", False)),
        "error": str(error),
        "error_type": row.get("error_type", ""),
        "inference_log": row.get("inference_log") or [],
        "stats": {},
        "native_score": row,
    }
