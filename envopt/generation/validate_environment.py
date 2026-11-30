"""One isolated construction check; no student, teacher or whole-trajectory judge."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import traceback

from .environment import bank_hash, fingerprint, load, Task
from .rubric import Rubric, PLANNED
from .outcome_rubric import PROTOCOL as OUTCOME, validate_plan
from .final_verifier import PROTOCOL as BINARY, FinalJudge, validate_plan as validate_final_plan


def _initial_score(task, score):
    if isinstance(score, FinalJudge):
        low, high = score.bounds()
        if high.passed:
            raise ValueError('Initial final-verifier evidence must be an unfinished attempt')
        return {'semantic_pending': True, 'lower': low.written(), 'upper': high.written()}
    if isinstance(score, Rubric):
        if task.sampling.get('scoring_mode') not in (PLANNED, OUTCOME):
            raise ValueError('Final semantic Tasks require the explicit Planner rubric contract')
        low, high = score.bounds()
        if high.passed:
            raise ValueError('Initial goal needs an unfinished programmatic effect/deliverable guard, even with semantic judging')
        return {'semantic_pending': True, 'lower': low.written(), 'upper': high.written()}
    if score.passed:
        raise ValueError('Task is already fully complete at reset; partial initial credit is allowed')
    return score.written()


def _mutable_ids(value):
    pending, seen, result = [value], set(), set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, (list, dict)):
            result.add(id(item))
            pending.extend(item.values() if isinstance(item, dict) else item)
        elif isinstance(item, tuple):
            pending.extend(item)
    return result


def verify_dataset(bank, tasks, output, *, mechanical_only=False):
    """Reconstruct the exact accepted, possibly multi-version dataset in CPU isolation."""
    rows = [json.loads(line) for line in Path(tasks).read_text().splitlines() if line]
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Final dataset must contain distinct Task IDs')
    for row in rows:
        task = Task.read(row['spec'])
        if row['id'] != task.id:
            raise ValueError('Dataset row and Task identity differ')
        env = load(bank, task.environment)
        episode = env.reset(task)
        try:
            trace = {'messages': [{'role': 'system', 'content': episode.instructions},
                                  {'role': 'user', 'content': task.request}], 'calls': [], 'events': [], 'answer': ''}
            score = env.assess(task, episode, trace)
            if not mechanical_only:
                _initial_score(task, score)
        finally:
            episode.close()
    result = {'state': 'ready', 'accepted': len(rows), 'reset_verified': True,
              'task_sha256': hashlib.sha256(Path(tasks).read_bytes()).hexdigest(),
              'frozen_versions': len({row['spec']['environment']['sha256'] for row in rows}),
              **({'validation_mode': 'mechanical_only'} if mechanical_only else {})}
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / 'quality.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def produce(bank: Path, plan: list[dict], output: Path, *, seed: int, concurrency=8, programmatic_only=False,
            interaction_checks=False, user_end_protocol='legacy', mechanical_only=False) -> dict:
    if mechanical_only and interaction_checks:
        raise ValueError('Mechanical-only construction cannot require interaction witnesses')
    if output.exists() and any(output.iterdir()):
        raise ValueError("Construction output must be a fresh directory")
    output.mkdir(parents=True, exist_ok=True)
    revision = bank_hash(bank)
    if not plan or len({item["environment"] for item in plan}) != len(plan):
        raise ValueError("One sampling allocation per environment is required")
    if any(type(item.get("count")) is not int or item["count"] <= 0 for item in plan):
        raise ValueError("Task allocations must be positive integers")
    behavior_errors = []
    for item in ([] if mechanical_only else plan):
        reference = {"id": item["environment"], "sha256": revision}
        try:
            load(bank, reference).validate(reference)
        except Exception as error:
            behavior_errors.append({"phase": "tool_behavior", "environment": reference["id"],
                                    "error": f"{type(error).__name__}: {error}",
                                    "traceback": traceback.format_exc(limit=8)})
    if behavior_errors:
        report = {"state": "defect", "bank_sha256": revision, "accepted": 0,
                  "defects": behavior_errors,
                  "teacher_episodes": 0, "student_episodes": 0}
        (output / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    work = [(item, index) for item in plan for index in range(item["count"])]

    def one(pair):
        item, index = pair
        reference = {"id": item["environment"], "sha256": revision}
        identity = fingerprint([seed, reference, index, item.get("parameters", {})])
        sample_seed = int(fingerprint([seed, reference["id"], index, item.get("parameters", {})])[:16], 16)
        record = {"id": identity, "environment": reference["id"], "state": "checking"}
        try:
            environment = load(bank, reference)
            task = environment.sample(identity, reference, sample_seed, item.get("parameters", {}))
            if item.get('verifier_contract') == BINARY:
                verification = validate_final_plan(item.get('verification'))
                if 'rubric' in item or (programmatic_only and verification['method'] == 'llm'):
                    raise ValueError('Final verifier contract conflicts with construction mode')
                task = Task.read({**task.written(), 'sampling': {**task.sampling,
                    'scoring_mode': BINARY, 'verification': verification}})
            elif 'rubric' in item:
                protocol = item.get('verifier_contract', PLANNED)
                rubric = validate_plan(item['rubric'], protocol)
                semantic = bool(rubric['criteria'] or rubric['guards'])
                if programmatic_only and semantic:
                    raise ValueError('Programmatic-only construction cannot enable a semantic rubric')
                task = Task.read({**task.written(), 'sampling': {**task.sampling,
                    'scoring_mode': protocol if semantic else 'programmatic', 'rubric': rubric}})
            elif programmatic_only:
                task = Task.read({**task.written(), "sampling": {**task.sampling, "scoring_mode": "programmatic"}})
            restored = Task.read(json.loads(json.dumps(task.written())))
            first, second = environment.reset(restored), environment.reset(restored)
            try:
                if first is second or _mutable_ids(first.state) & _mutable_ids(second.state):
                    raise ValueError("Independent rollouts share mutable state")
                trace = {"messages": [{"role": "system", "content": second.instructions},
                                      {"role": "user", "content": task.request}],
                         "calls": [], "events": [], "answer": ""}
                score = environment.assess(restored, second, trace)
                if programmatic_only and isinstance(score, (Rubric, FinalJudge)):
                    raise ValueError("This cohort accepts only bool/Score verifiers, not semantic Rubric")
                initial = (None if mechanical_only else
                           _initial_score(restored, score) if programmatic_only or 'rubric' in item or 'verification' in item
                           else None if isinstance(score, Rubric) else score.written())
                record.update(state="ready", initial_score=initial,
                              semantic_criteria=score.criteria if isinstance(score, Rubric) else {},
                              semantic_guards={k: v for k, v in score.guards.items() if isinstance(v, str)} if isinstance(score, Rubric) else {},
                              initial_observation={"instructions": second.instructions,
                                  "agent_tools": second.tools("agent"), "user_tools": second.tools("user"),
                                  "user_context": second.user_context(trace["messages"])},
                              initial_state=second.snapshot(),
                              row={"id": identity, "spec": restored.written()})
            finally:
                first.close()
                second.close()
            if interaction_checks and index in {0, item['count']//2, item['count']-1}:
                from .interaction_checks import run as check_interaction
                record['interaction_checks'] = check_interaction(environment, restored, user_end_protocol=user_end_protocol)
        except Exception as error:
            record.update(state="defect", error=f"{type(error).__name__}: {error}",
                          traceback=traceback.format_exc(limit=8))
            if hasattr(error, 'interaction_evidence'):
                record['interaction_checks'] = error.interaction_evidence
        (output / f"{identity}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        checked = list(pool.map(one, work))
    rows = [r["row"] for r in checked if r["state"] == "ready"]
    tasks = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (output / "tasks.jsonl").write_text(tasks)
    report = {"state": "ready" if len(rows) == len(work) else "defect", "bank_sha256": revision,
              "task_sha256": hashlib.sha256(tasks.encode()).hexdigest(), "requested": len(work), "accepted": len(rows),
              "defects": [{k: v for k, v in r.items() if k != "row"} for r in checked if r["state"] != "ready"],
              "teacher_episodes": 0, "student_episodes": 0,
              "author_tool_assertions": "not_required" if mechanical_only else "passed",
              **({'validation_mode': 'mechanical_only'} if mechanical_only else {}),
              "interaction_checked_tasks": sum('interaction_checks' in r for r in checked),
              "scope": "construction, information/reset identity, state isolation and pure verifier evaluation; not a solvability proof"}
    (output / "quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument('--tasks', type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--programmatic-only", action="store_true")
    parser.add_argument("--interaction-checks", action="store_true")
    parser.add_argument('--mechanical-only', action='store_true')
    parser.add_argument('--user-end-protocol', choices=['legacy', 'tool_v1', 'dialogue_v2'], default='legacy')
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("concurrency must be positive")
    if bool(args.plan) == bool(args.tasks):
        parser.error('Choose exactly one of --plan or --tasks')
    if args.tasks:
        print(json.dumps(verify_dataset(args.bank, args.tasks, args.out, mechanical_only=args.mechanical_only)))
        return
    result = produce(args.bank, json.loads(args.plan.read_text()), args.out, seed=args.seed, concurrency=args.concurrency,
                     programmatic_only=args.programmatic_only, interaction_checks=args.interaction_checks,
                     user_end_protocol=args.user_end_protocol, mechanical_only=args.mechanical_only)
    print(json.dumps(result))
    raise SystemExit(0 if result["state"] == "ready" else 1)


if __name__ == "__main__":
    main()
