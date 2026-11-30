"""Resumable baseline collection; never exposed to the Evolver."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import shutil
import socket
import time
import uuid

from . import service

log = logging.getLogger(__name__)
BENCHMARKS = ("tau2", "bfcl", "appworld")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def validate(directory: Path, config: dict) -> dict:
    expected = {f"{domain}:{task}" for domain, ids in config["task_ids_by_domain"].items()
                for task in ids}
    root = directory / "evaluation/eval"
    result = json.loads((root / "eval_results.json").read_text())
    repeats = int(config["num_repeats"])
    if len(result.get("repeats", [])) != repeats:
        raise RuntimeError("Baseline has incomplete repeats")
    hashes = {}
    per_repeat = []
    environment_protocol = None
    for i in range(repeats):
        path = root / f"repeat_{i:03d}/eval_cases.json"
        rows = json.loads(path.read_text())
        if len(rows) != len(expected) or {r["case_id"] for r in rows} != expected:
            raise RuntimeError(f"Repeat {i} case IDs do not match fixed split")
        if not all(isinstance(r.get("passed"), bool) for r in rows):
            raise RuntimeError(f"Repeat {i} is missing verdicts")
        aggregation = config.get("overall_aggregation", "task_weighted")
        if aggregation == "domain_macro":
            categories = {r["category"] for r in rows}
            score = sum(sum(r["passed"] for r in rows if r["category"] == c) /
                        sum(r["category"] == c for r in rows) for c in categories) / len(categories)
        elif aggregation == "task_weighted":
            score = sum(r["passed"] for r in rows) / len(rows)
        else:
            raise ValueError(f"Unsupported overall aggregation: {aggregation}")
        if not math.isclose(score, result["repeats"][i]["metrics"]["overall"], abs_tol=1e-10):
            raise RuntimeError(f"Repeat {i} score disagrees with per-task verdicts")
        per_repeat.append(score)
        hashes[str(path.relative_to(directory))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not math.isclose(sum(per_repeat) / repeats, result["metrics"]["overall"], abs_tol=1e-10):
        raise RuntimeError("Aggregate score disagrees with actual repeat scores")
    aggregate_cases = json.loads((root / "eval_cases.json").read_text())
    if (len(aggregate_cases) != len(expected) * repeats
            or {(r["repeat_index"], r["case_id"]) for r in aggregate_cases}
            != {(i, key) for i in range(repeats) for key in expected}):
        raise RuntimeError("Aggregate trajectories do not cover each case × repeat")
    return {"tasks": len(expected), "repeats": repeats, "attempts": len(expected) * repeats,
            "metrics": result["metrics"], "metric_stats": result["metric_stats"],
            "trajectory_sha256": hashes, "results": str(root),
            **({"environment_protocol": environment_protocol} if environment_protocol else {})}


def summarize(root: Path) -> None:
    records = []
    paths = [path for split in ("dev", "sealed")
             for path in (root / split).glob("*/status.json")]
    for path in sorted(paths):
        record = json.loads(path.read_text())
        records.append(record)
    write_json(root / "summary.json", records)
    lines = ["# Policy baseline collection", "",
             "Only dev feedback may be imported into evolution runs.",
             "Sealed tasks/trajectories must remain outside the Evolver workspace.", "",
             "| Benchmark | Split | State | Tasks × repeats | Main score |",
             "|---|---|---|---:|---:|"]
    for r in records:
        check = r.get("validation", {})
        metric = check.get("metrics", {}).get("overall")
        score = f"{metric:.4%}" if metric is not None else "—"
        state = r['state'] + (" / " + r['quality']['state'] if r.get('quality') else "")
        lines.append(f"| {r['benchmark']} | {r['split']} | {state} | "
                     f"{check.get('tasks', '—')} × {check.get('repeats', '—')} | {score} |")
    lines += ["", "Native trajectories, resolved configuration and normalized cases are retained per split.",
              "Scores are mean per-repeat success rates, not pass@3.",
              "BFCL covers the four multi-turn categories."]
    (root / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--splits", nargs="+", choices=("dev", "test"), default=["dev", "test"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pods", type=int, default=1, help=argparse.SUPPRESS)
    from .models import PROFILES, profile
    parser.add_argument("--model-profile", choices=PROFILES)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint or profile(args.model_profile)['model_dir']
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(root / "driver.log"), logging.StreamHandler()])
    service._lab_env()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    failures = []
    for benchmark in args.benchmarks:
        for split in args.splits:
            directory = root / ("dev" if split == "dev" else "sealed") / benchmark
            record = {"benchmark": benchmark, "split": split, "checkpoint": args.checkpoint,
                      "pods": args.pods, "state": "queued"}
            try:
                with service._benchmark_environment(benchmark):
                    if shutil.disk_usage(root).free < 5 * 1024**3:
                        raise RuntimeError("Insufficient host disk for baseline evaluation; need at least 5 GiB free")
                    config = service._eval_config(benchmark, split=split, model_profile=args.model_profile)
                    if config["num_repeats"] != 3:
                        raise ValueError("Baseline protocol requires exactly three repeats")
                    other = service._eval_config(benchmark, split="test" if split == "dev" else "dev", model_profile=args.model_profile)
                    for domain, ids in config["task_ids_by_domain"].items():
                        if set(ids) & set(other["task_ids_by_domain"].get(domain, [])):
                            raise ValueError("Dev and test overlap")
                    identity = {"config": config, "checkpoint": args.checkpoint}
                    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                    previous = directory / "status.json"
                    if previous.exists():
                        old = json.loads(previous.read_text())
                        if old.get("state") == "done" and old.get("protocol_sha256") == digest:
                            validate(directory, config)
                            log.info("Already verified: %s/%s", benchmark, split)
                            continue
                        archive = root / "attempts" / f"{benchmark}-{split}-{uuid.uuid4().hex[:8]}"
                        archive.parent.mkdir(exist_ok=True)
                        directory.rename(archive)
                    record["protocol_sha256"] = digest
                    write_json(directory / "protocol.json", identity)
                    write_json(directory / "status.json", record)
                    service._preflight(benchmark)
                    job = {"id": f"baseline-{benchmark}-{split}-{uuid.uuid4().hex[:8]}",
                           "operation": "evaluate", "trainer": None, "benchmark": benchmark,
                           "eval_split": split, "pods": args.pods, "run": str(root),
                           "out": str(directory / "evaluation"), "checkpoint": args.checkpoint,
                           "model_profile": args.model_profile}
                    record["job"] = job
                    while True:
                        try:
                            record.update(state="running", updated_at=time.time())
                            write_json(directory / "status.json", record)
                            summarize(root)
                            service._run(job)
                            break
                        except RuntimeError as exc:
                            if not str(exc).startswith("could not lease "):
                                raise
                            record.update(state="waiting_for_pods", updated_at=time.time())
                            write_json(directory / "status.json", record)
                            log.info("Waiting for %s pods: %s/%s", args.pods, benchmark, split)
                            time.sleep(30)
                    record.update(state="done", job=job, validation=validate(directory, config))
                    log.info("Verified %s/%s: %s", benchmark, split, record["validation"]["metrics"])
            except KeyboardInterrupt:
                record.update(state="interrupted", updated_at=time.time())
                write_json(directory / "status.json", record)
                summarize(root)
                raise
            except Exception as exc:
                from .runtime.exceptions import EvaluationProtocolError
                record.update(state="failed", error=f"{type(exc).__name__}: {exc}",
                              non_retryable=isinstance(exc, EvaluationProtocolError))
                failures.append(f"{benchmark}/{split}")
                log.exception("Baseline failed: %s/%s", benchmark, split)
            record["updated_at"] = time.time()
            write_json(directory / "status.json", record)
            summarize(root)
            if record.get('non_retryable'):
                log.error('Stopping this benchmark after a protocol defect; repair before evaluating another split')
                break
    if failures:
        raise SystemExit("Incomplete baselines: " + ", ".join(failures))


if __name__ == "__main__":
    main()
