"""Complete-traj analysis -> persistent planning -> bounded generation -> RL/eval."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from . import planning_context, planner, versioning, iteration_state, resume
from .environment_generation import Generator
from .workspace import HERE, begin_round, copy_inputs, lab_service, new, now, open_, write_json

PROTOCOL = "persistent_environment_v5"


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def disk_check(root, *, minimum_gib=5):
    free = shutil.disk_usage(root).free
    if free < minimum_gib * 1024**3:
        raise RuntimeError(f"Host disk has {free/1024**3:.2f} GiB free; preserve the checkpoint and free storage before continuing")
    return free


@contextmanager
def controller_lock(run):
    with (run.root / ".service/api_controller.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()))
        stream.flush()
        yield


def save_boundary(run):
    state = run.meta["evolution"]
    revision = versioning.revision(run.root, clean=True)
    directory = run.root / ".service/boundaries" / f"{state['completed']:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    experience = run.root / "evolve_context/experience.md"
    copy_inputs(experience, directory / "experience.md")
    capabilities = run.root / "evolve_context/capabilities.json"
    copy_inputs(capabilities, directory / "capabilities.json")
    boundary = {"revision": revision, "evolution": deepcopy(state), "active_round": run.meta.get("active_round"),
                "profile_sha256": sha(run.root / ".service/experiment_config.json"),
                "experience": str((directory / "experience.md").relative_to(run.root)),
                "experience_sha256": sha(experience),
                "capabilities": str((directory / "capabilities.json").relative_to(run.root)),
                "capabilities_sha256": sha(capabilities)}
    write_json(directory / "boundary.json", boundary)
    write_json(run.root / ".service/api_boundary.json", boundary)


def restore_boundary(run):
    """Resume only a complete train+eval boundary; retain unfinished work privately."""
    boundary = json.loads((run.root / ".service/api_boundary.json").read_text())
    if boundary["evolution"].get("workflow_protocol") != PROTOCOL:
        raise ValueError("This controller does not migrate historical runs")
    if any(json.loads(p.read_text()).get("state") not in ("done", "failed")
           for p in (run.root / ".service/jobs").glob("*.json")):
        raise ValueError("A training/eval job is still nonterminal; observe that job rather than restarting it")
    last_job = boundary['evolution'].get('last_job')
    last_submission = -1
    if last_job:
        saved_job = json.loads((run.root / '.service/jobs' / f'{last_job}.json').read_text())
        submission = str(saved_job.get('round_id', ''))
        if saved_job.get('state') != 'done' or not submission.isdigit():
            raise ValueError('Completed boundary does not name a completed submission')
        if boundary.get('active_round') not in (None, submission):
            raise ValueError('Completed boundary and checkpoint submission differ')
        last_submission = int(submission)
    elif boundary['evolution'].get('completed', 0):
        raise ValueError('Completed iterations require their checkpoint job')
    if any(p.stem.isdigit() and int(p.stem) >= boundary['evolution']['completed']
           for p in (run.root / '.service/iteration_commits').glob('*.json')):
        raise ValueError('A completed iteration awaits reconciliation; use --resume, not rollback')
    for path in (run.root / '.service/jobs').glob('*.json'):
        job = json.loads(path.read_text())
        submission = str(job.get('round_id', ''))
        if submission.isdigit() and int(submission) > last_submission and job.get('training_completed'):
            raise ValueError('Uncommitted trained weights exist; resume evaluation/finalization before rollback')
    if sha(run.root / ".service/experiment_config.json") != boundary["profile_sha256"]:
        raise ValueError("Resume does not silently change saved experiment settings")
    for name in ("experience", "capabilities"):
        if sha(run.root / boundary[name]) != boundary[name + "_sha256"]:
            raise ValueError(f"Completed-boundary {name} snapshot changed")
    disk_check(run.root)
    archive = run.root / ".service/resume_archive" / str(time.time_ns())
    archive.mkdir(parents=True)
    write_json(archive / "state.json", run.meta)
    write_json(archive / "boundary.json", boundary)
    experience = run.root / "evolve_context/experience.md"
    copy_inputs(experience, archive / "experience.md")
    copy_inputs(run.root / "evolve_context/capabilities.json", archive / "capabilities.json")
    for name in ("code", "env", "config", "notes", "examples"):
        path = run.root / name
        if path.exists():
            shutil.move(str(path), str(archive / name))
    for path in list(run.out.iterdir()):
        if path.name == "generation":
            for candidate in list(path.iterdir()):
                if candidate.name.isdigit() and int(candidate.name) >= boundary["evolution"]["completed"]:
                    target = archive / "out/generation" / candidate.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(candidate), str(target))
        else:
            (archive / "out").mkdir(exist_ok=True)
            shutil.move(str(path), str(archive / "out" / path.name))
    cutoffs = {'rounds': last_submission + 1,
               'evolve_context/iterations': boundary['evolution']['completed']}
    for section, first_unfinished in cutoffs.items():
        for path in list((run.root / section).iterdir()):
            if path.name.isdigit() and int(path.name) >= first_unfinished:
                target = archive / section / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(target))
    tracked = versioning.git(run.root, "ls-tree", "--name-only", boundary["revision"], "--",
                             "code", "env", "config", "notes", "examples").stdout.splitlines()
    versioning.git(run.root, "restore", "--source", boundary["revision"], "--staged", "--worktree", "--", *tracked)
    for name in ("code", "env", "config", "notes", "examples", "out"):
        (run.root / name).mkdir(exist_ok=True)
    (run.env / "bank").mkdir(exist_ok=True)
    copy_inputs(run.root / boundary["experience"], experience)
    copy_inputs(run.root / boundary["capabilities"], run.root / "evolve_context/capabilities.json")
    state = deepcopy(boundary["evolution"])
    failed = run.root / "evolve_context/iterations" / ("interrupted_" + archive.name)
    failed.mkdir(parents=True)
    findings = []
    for path in (archive / "out/generation").glob("*/*/result.json"):
        record = json.loads(path.read_text())
        findings.append({key: record.get(key) for key in ("environment", "state", "attempts", "change", "review", "history")})
    for path in (archive / "evolve_context/iterations").glob("*/plan.json"):
        copy_inputs(path, failed / (path.parent.name + "_plan.json"))
    write_json(failed / "failure.json", {"promoted_checkpoint": False, "findings": findings,
        "meaning": "These planned/generated changes did not complete a training/evaluation iteration."})
    archived_plans = sorted(path.name for path in failed.glob("*_plan.json"))
    plan_note = ("Saved plans: " + ", ".join(f"iterations/{failed.name}/{name}" for name in archived_plans) + "."
                 if archived_plans else "No plan was saved in this attempt; there is no historical plan to retrieve.")
    state["issues"] = [*state.get("issues", []), f"Unfinished attempt archived; read iterations/{failed.name}/failure.json. {plan_note} Archived plans are not completed training results."]
    run.note(evolution=state, active_round=boundary["active_round"], phase="idle")
    iteration_state.clean_context(run)
    versioning.commit(run.root, "Restore complete iteration; unfinished files archived")
    save_boundary(run)
    return archive


def _api(run, *, concurrency=None, timeout=1200, max_tokens=None):
    from lab.configuration import experiment_config
    from evolution.api import API, APIConfig
    from evolution.request_cache import RequestCache
    profile = experiment_config(run.root)["evolver"]
    if profile.get("mode") != "persistent_planner":
        raise ValueError("The reviewed controller requires its persistent-planner profile")
    return RequestCache(API(run.logs / "api_requests", APIConfig(model=profile["model"],
        reasoning=profile["reasoning_effort"], concurrency=profile["concurrency"] if concurrency is None else concurrency,
        max_tokens=profile["max_tokens"] if max_tokens is None else max_tokens, timeout=timeout,
        stream_json=profile.get("stream_json", True)), minimum_free_gib=5), run.logs / "authoring_cache")


def initialize(run, *, baseline, budget, pods, corpus=None, model_profile=None, method='envopt', targets=None):
    from lab.configuration import experiment_config
    from lab.models import EIGHT_B_PROFILES
    from evolution.trajectories import load
    from lab import eval_suite
    if targets:
        from .targets import prepare_baseline
        baseline = prepare_baseline(run, targets, model_profile)
    baseline = Path(baseline)
    status = json.loads((baseline / "status.json").read_text())
    protocol = json.loads((baseline / "protocol.json").read_text())
    benchmark = run.meta["seed_benchmark"]
    if status.get("state") != "done" or status.get("split") != "dev" or status.get("benchmark") != benchmark or protocol["config"].get("split") != "dev":
        raise ValueError("Use a completed dev baseline for the same benchmark")
    if (status.get("quality") or {}).get("state") in ("degraded", "invalid"):
        raise ValueError("Baseline has unresolved evaluation defects")
    allowed = {f"{domain}:{task}" for domain, tasks in protocol["config"]["task_ids_by_domain"].items() for task in tasks}
    source = baseline / "evaluation/eval/eval_cases.json"
    rows, mappings = load(source, benchmark=list(targets) if targets else benchmark, allowed_cases=allowed)
    from collections import Counter
    if Counter((m['case_id'], m.get('repeat_index') or 0) for m in mappings) != Counter({pair: 1 for pair in eval_suite.expected_pairs(protocol['config'])}):
        raise ValueError("Baseline must contain every dev task at every fixed repeat")
    destination = run.root / ".service/baseline"
    copy_inputs(source, destination / "eval_cases.json")
    copy_inputs(baseline / "protocol.json", destination / "protocol.json")
    results = json.loads((baseline / "evaluation/eval/eval_results.json").read_text())
    write_json(destination / "results.json", results)
    catalog = [{"id": p.stem, "description": "Explicit optional seed environment", "source_sha256": sha(p), "parent": None}
               for p in sorted((run.env / "bank").glob("*.py"))]
    write_json(run.env / "catalog.json", catalog)
    corpus_path = None
    if corpus:
        corpus_path = run.root / ".service/grounding.jsonl"
        copy_inputs(Path(corpus), corpus_path)
    state = {"workflow_protocol": PROTOCOL, "completed": 0, "last_job": None, "phase": "ready",
        "started_epoch": time.time(), "analysis_checkpoint": None, "analysis_name": None, "materials": [],
        "corpus": str(corpus_path) if corpus_path else None,
        "setting": {"benchmark": benchmark, "trainer": "rl", "budget": budget, "pods": pods,
                    "max_policy_turns": 32 if model_profile in EIGHT_B_PROFILES else 64,
                    "model_profile": model_profile or "qwen3_4b_instruct"},
        "baseline_metrics": results["metrics"], "baseline_source": str(baseline.resolve()),
        "baseline_source_sha256": sha(source), "issues": []}
    if targets:
        state['setting']['targets'] = list(targets)
    run.note(evolution=state, phase="idle")
    from evolution.components import METHODS
    experiment_config(run.root, initialize=True)
    path = run.root / '.service/experiment_config.json'
    saved = json.loads(path.read_text())
    saved['evolver']['method'] = method
    if method == 'vanilla':
        saved['evolver']['feedback_contract'] = None
        saved['evolver']['world_agent'].pop('target_review', None)
        saved['evolver']['construction_budget']['minimum_tasks'] = 1
    write_json(path, saved)
    state['setting']['method'] = method
    state['setting']['components'] = dict(METHODS[method])
    run.note(evolution=state)
    profile = experiment_config(run.root)
    state['setting']['max_policy_turns'] = profile['rl']['max_policy_turns']
    run.note(evolution=state)
    if profile["evolver"].get("mode") != "persistent_planner":
        raise ValueError("Initialize this workflow with the reviewed persistent-planner profile")
    actual = profile["eval"]
    saved_eval = eval_suite.semantic_config(protocol['config'])
    current_eval = eval_suite.semantic_config(actual)
    if saved_eval != current_eval:
        raise ValueError("Baseline and experiment evaluation protocols differ")
    if protocol.get("checkpoint") != profile["rl"]["model_dir"]:
        raise ValueError("Baseline policy differs from the experiment's initial model")
    planning_context.initialize(run)
    versioning.commit(run.root, "Initialize reviewed evolution study; optional seed provenance preserved")
    save_boundary(run)


def _train_eval(run, tasks, state):
    from evolution import labclient
    from . import stage_budget
    fixed_budget = stage_budget.fixed(run)
    with lab_service(run) as url:
        labclient.LAB = url
        names = ("ENVOPT_LAB_TOKEN", "ENVOPT_RUN_ID", "ENVOPT_RUN_ROOT")
        previous_env = {name: os.environ.get(name) for name in names}
        os.environ.update(ENVOPT_LAB_TOKEN=(run.root / ".service/token").read_text().strip(),
                          ENVOPT_RUN_ID=run.root.name, ENVOPT_RUN_ROOT=str(run.root))
        try:
            handle = labclient.rl_train_eval(str(tasks), benchmark=state["setting"]["benchmark"],
                pods=state["setting"]["pods"], resume_job=state["last_job"] or "", wait=False)
            state["active_job"] = handle["id"]
            run.note(evolution=state)
            last = None
            observation_failed_at = None
            while True:
                try:
                    job = labclient.poll(handle["id"])
                except labclient.LabError as error:
                    if fixed_budget:
                        if observation_failed_at is None:
                            observation_failed_at = time.monotonic()
                        if time.monotonic() - observation_failed_at >= 600:
                            raise stage_budget.StageBudgetExhausted(
                                'Lab observation unavailable for 10 minutes; retain the existing job, never resubmit blindly') from error
                    print(f"Observation failed for existing job {handle['id']}: {error}; re-polling that job", flush=True)
                    time.sleep(20)
                    continue
                observation_failed_at = None
                if fixed_budget:
                    stage_budget.check_lab_queue(run, handle['id'])
                if job.get("state") != last:
                    last = job.get("state")
                    print(f"LAB {handle['id']}: {last}", flush=True)
                if last in ("done", "failed"):
                    if last == "failed":
                        raise RuntimeError(f"Lab job failed: {job.get('error')}")
                    saved = iteration_state.read(run.root / '.service/jobs' / f"{handle['id']}.json", {})
                    if saved.get('state') != 'done':
                        time.sleep(1)
                        continue
                    return job
                time.sleep(20)
        finally:
            for name, value in previous_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def run_loop(run, *, iterations, resume_analysis=False):
    from evolution.trajectory_analysis import MergeConfig
    from evolution.grounding import Corpus
    from lab.configuration import experiment_config
    state = run.meta["evolution"]
    if state.get("workflow_protocol") != PROTOCOL:
        raise ValueError("Historical study: use its original controller, do not silently migrate it")
    boundary = json.loads((run.root / ".service/api_boundary.json").read_text())
    saved_profile = experiment_config(run.root)
    strict_distribution = saved_profile['evolver'].get('distribution_contract') == 'target_distribution_v1'
    construction_resume = (strict_distribution and state['phase'] == 'generation_paused'
        and (run.out / 'generation' / f"{state['completed']:03d}" / 'construction.json').is_file())
    if not construction_resume and (state["phase"] != "ready" or versioning.revision(run.root, clean=True) != boundary["revision"]):
        raise ValueError("Resume from a complete iteration, using --restart-incomplete to archive unfinished work")
    if sha(run.root / ".service/experiment_config.json") != boundary["profile_sha256"] or (not construction_resume and sha(run.root / "evolve_context/experience.md") != boundary["experience_sha256"]):
        raise ValueError("Saved settings/experience differ from the completed boundary")
    api = _api(run, timeout=600)
    review_api = _api(run, timeout=600, max_tokens=32768)
    profile = experiment_config(run.root)
    evolver = profile["evolver"]
    from evolution.components import from_profile
    components = from_profile(profile)
    if state['setting'].get('components') is not None and state['setting']['components'] != components:
        raise ValueError('Research components changed; start a fresh run and Planner session')
    analysis_config = MergeConfig(
        trajectory_concurrency=evolver.get("trajectory_concurrency", evolver["concurrency"]),
        merge_concurrency=evolver.get("merge_concurrency", evolver["concurrency"]),
        max_skipped_trajectories=evolver.get("analysis_max_skipped_trajectories", 2),
        **evolver.get('analysis_merge', {}))
    analysis_api = _api(run, concurrency=max(analysis_config.trajectory_concurrency, analysis_config.merge_concurrency))
    corpus = Corpus(Path(state["corpus"])) if state.get("corpus") else None
    protocol = json.loads((run.root / ".service/baseline/protocol.json").read_text())
    allowed = {f"{d}:{t}" for d, ids in protocol["config"]["task_ids_by_domain"].items() for t in ids}
    state["target_iterations"] = iterations
    state["controller_revision"] = versioning.git(HERE, "rev-parse", "HEAD", check=False).stdout.strip() or "unknown"
    state.pop("finished_epoch", None)
    while state["completed"] < iterations:
        disk_check(run.root)
        index = state['completed']
        retained_construction = strict_distribution and (run.out / 'generation' / f'{index:03d}' / 'construction.json').is_file()
        started = state.get('iteration_started_epoch', time.time()) if retained_construction or resume_analysis else time.time()
        resume_analysis = False
        state.update(phase="analyzing", iteration_started_epoch=started)
        run.note(evolution=state, phase="editing")
        from .analysis_stage import prepare
        report = prepare(run, state, analysis_api, analysis_config, allowed, enabled=components['merge_analysis'])
        if state["last_job"] and state.get("feedback_checkpoint") != state["last_job"]:
            job = json.loads((run.root / ".service/jobs" / f"{state['last_job']}.json").read_text())
            _, material = planning_context.training(run, job, iteration=index-1)
            versioning.commit(run.root, "Record environment pool RL feedback")
            state["materials"] += material
            state["feedback_checkpoint"] = state["last_job"]
        iteration_state.publish_context(run, state, analysis_name=state["analysis_name"], materials=state["materials"])
        state["phase"] = "planning"
        run.note(evolution=state)
        catalog = json.loads((run.env / "catalog.json").read_text())
        if strict_distribution:
            from .distribution import construct
            from .planning_feedback import previous_plan
            generated, changes, plan_output = construct(run, state, report, api, review_api, profile, corpus=corpus)
            plan = previous_plan(run.root, index)
        else:
            plan, experience, plan_output = planner.plan(run, iteration=index, budget=state["setting"]["budget"],
                catalog=catalog, report=report, materials=state["materials"], timeout=profile["evolver"]["session_timeout_seconds"],
                environment_budget=evolver.get("environment_budget", 10),
                feedback_contract=evolver.get('feedback_contract'), experience_max_words=evolver.get('experience_max_words', 1500))
            planning_context.publish_plan(run, plan, experience, plan_output, iteration=index)
            disk_check(run.root)
            state["phase"] = "generating"
            run.note(evolution=state)
            generated, changes = Generator(run, api, report, experience, corpus=corpus, review_api=review_api,
                                          task_concurrency=profile["generation"]["task_concurrency"]).run_plan(
                plan, iteration=index, budget=state["setting"]["budget"], batch_size=profile["rl"]["rollout_batch_size"])
        directory = run.root / "evolve_context/iterations" / f"{index:03d}"
        write_json(directory / "changes.json", changes)
        selection = json.loads((run.out / "generation" / f"{index:03d}" / "selection.json").read_text())
        if strict_distribution:
            from .distribution import construction_limits
            journal = json.loads((run.out / 'generation' / f'{index:03d}' / 'construction.json').read_text())
            minimum = construction_limits(profile, journal).get('minimum_tasks', 96)
            if selection.get('minimum_tasks', 96) != minimum or not minimum <= selection['selected'] <= 96:
                raise RuntimeError('Refusing a target-distribution iteration outside its saved acceptance range')
        write_json(directory / "generation_summary.json", selection)
        state["issues"] = [f"Candidate {row['environment']}: {row['state']}; see iterations/{index:03d}/changes.json."
                           for row in changes if row["state"] not in ("ready", "paused")]
        write_json(run.root / "config/plan.json", {**plan, "training_selection": selection})
        manifest = begin_round(run, note=f"Reviewed environment evolution iteration {index}", iteration=index)
        round_root = run.root / "rounds" / manifest["id"]
        copy_inputs(generated, round_root / "data/constructed")
        tasks = round_root / "data/constructed/tasks.jsonl"
        write_json(tasks.with_name("config.json"), {"max_turns": state["setting"]["max_policy_turns"],
            "max_tokens": profile["rl"]["rollout_max_response_len"],
            "output_budget_protocol": profile['rl'].get('output_budget_protocol', 'legacy'),
            "user_end_protocol": profile['rl'].get('user_end_protocol', 'legacy'),
            **({'stop_on_output_limit': bool(profile['rl'].get('stop_on_output_limit',
                profile['rl'].get('enable_thinking')))} if strict_distribution else {}),
            "user_model": profile['rl'].get('user_model', 'gpt-6.1-terra'),
            "user_reasoning": profile['rl'].get('user_reasoning_effort', 'none'),
            "user_temperature": profile['rl'].get('user_temperature', 0.0),
            "judge_model": profile['generation'].get('judge_model', 'gpt-6.1-terra'),
            "judge_reasoning": profile['generation'].get('judge_reasoning', 'none'),
            "judge_temperature": profile['generation'].get('judge_temperature', 0.0)})
        disk_check(run.root)
        state["phase"] = "training"
        run.note(evolution=state, phase="training")
        trained = _train_eval(run, tasks, state)
        seconds = time.time()-started
        outcome = {"round": manifest["id"], "input_revision": manifest["revision"], "job": trained["id"],
            "metrics": trained.get("metrics"), "previous_metrics": state.get("last_metrics", state["baseline_metrics"]),
            "seconds": seconds, "iteration_seconds": seconds, "completed_at": now(),
            "rl_audit": trained.get("rl_audit"), "planner_seconds": json.loads((plan_output / "session.json").read_text())["seconds"]}
        if strict_distribution:
            construction_state = json.loads((run.out / 'generation' / f'{index:03d}' / 'construction.json').read_text())
            outcome['planner_seconds'] = construction_state.get('planner_seconds', outcome['planner_seconds'])
        private_job = iteration_state.read(run.root / '.service/jobs' / f"{trained['id']}.json")
        iteration_state.finalize(run, private_job, iteration=index, outcome=outcome)
        state = run.meta['evolution']
        print(f"ITERATION {index} COMPLETE: {json.dumps(outcome['metrics'])}; {seconds/60:.1f} min", flush=True)
    if state["last_job"] and state.get("feedback_checkpoint") != state["last_job"]:
        job = json.loads((run.root / ".service/jobs" / f"{state['last_job']}.json").read_text())
        _, material = planning_context.training(run, job, iteration=state["completed"]-1)
        versioning.commit(run.root, "Record final environment pool RL feedback")
        state["materials"] += material
        state["feedback_checkpoint"] = state["last_job"]
    state["finished_epoch"] = time.time()
    run.note(evolution=state, phase="done")
    iteration_state.clean_context(run)
    planning_context.current(run, state, analysis_name=state["analysis_name"], materials=state["materials"])
    save_boundary(run)


def main():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    parser_ = argparse.ArgumentParser(description=__doc__)
    parser_.add_argument("--run")
    parser_.add_argument("--restart-incomplete", action="store_true", help="Alias for --resume; preserve unfinished work")
    parser_.add_argument("--resume", action="store_true", help="Reconcile and continue the existing stage without resetting work")
    parser_.add_argument("--inspect-resume", action="store_true", help="Read-only recovery plan; do not launch services")
    parser_.add_argument("--rollback-incomplete", action="store_true", help="Explicitly archive unfinished work and restore the completed boundary")
    parser_.add_argument("--benchmark", choices=("bfcl", "tau2", "appworld"))
    parser_.add_argument("--baseline", type=Path)
    parser_.add_argument('--targets', type=Path, help='New joint run: YAML targets mapping of benchmark -> {baseline: path}')
    from lab.models import PROFILES
    parser_.add_argument("--model-profile", choices=PROFILES)
    parser_.add_argument("--seed-bank", type=Path, help="Optional explicit seed; default is an empty environment bank")
    parser_.add_argument("--corpus", type=Path)
    parser_.add_argument("--budget", type=int, help="Fresh Task budget per iteration, default 96")
    parser_.add_argument("--pods", type=int, help=argparse.SUPPRESS)
    parser_.add_argument("--iterations", type=int, help="Cumulative target; resume preserves the saved target, new studies default to 10")
    parser_.add_argument("--note", default="")
    parser_.add_argument('--method', choices=('envopt', 'vanilla'), default=None,
                         help='envopt (full) or vanilla Codex construction; fixed for the run')
    args = parser_.parse_args()
    if sum((args.resume or args.restart_incomplete, args.inspect_resume, args.rollback_incomplete)) > 1:
        parser_.error('Choose one resume/inspect/rollback operation')
    if not args.run and any((args.resume, args.restart_incomplete, args.inspect_resume, args.rollback_incomplete)):
        parser_.error('Recovery operations require --run')
    if (args.iterations is not None and args.iterations < 1) or (args.budget is not None and args.budget < 1) or (args.pods is not None and args.pods < 1):
        parser_.error("Iteration, Task and pod budgets must be positive")
    if args.run:
        if args.targets is not None:
            parser_.error('Joint targets are frozen at initialization; resume uses the saved target set')
        if args.method is not None:
            parser_.error('The method is fixed when a run is created')
        run = open_(args.run)
        for key in ("budget", "pods", "benchmark"):
            value = getattr(args, key)
            if value is not None and value != run.meta["evolution"]["setting"][key]:
                parser_.error(f"Resume preserves {key}; do not silently change saved settings")
        if args.model_profile and args.model_profile != run.meta['evolution']['setting'].get('model_profile', 'qwen3_4b_instruct'):
            parser_.error('Resume preserves the saved model profile')
    else:
        targets = None
        if args.targets:
            if args.benchmark or args.baseline:
                parser_.error('Choose --targets or --benchmark/--baseline, not both')
            from .targets import read_spec
            targets = read_spec(args.targets)
            args.benchmark = '_'.join(targets)
        elif not args.benchmark or not args.baseline:
            parser_.error("New studies need --targets or --benchmark and a completed dev --baseline")
        disk_check(HERE)
        run = new(args.benchmark, note=args.note, benchmark=args.benchmark,
                  environments=args.seed_bank, empty_bank=args.seed_bank is None)
        initialize(run, baseline=args.baseline, budget=args.budget or 96, pods=args.pods or 1,
                   corpus=args.corpus, model_profile=args.model_profile,
                   targets=targets, method=args.method or 'envopt')
    print(f"Run: {run.root}", flush=True)
    if args.inspect_resume:
        print(json.dumps(resume.inspect(run), ensure_ascii=False), flush=True)
        return
    with controller_lock(run):
        try:
            from . import service_recovery
            recovery = {}
            if args.resume or args.restart_incomplete:
                recovery = resume.execute(run)
                print(f"Resume: {json.dumps(recovery)}", flush=True)
            elif args.rollback_incomplete:
                resume.require_quiescent(run)
                print(f"Archived unfinished work: {restore_boundary(run)}", flush=True)
            target = args.iterations if args.iterations is not None else run.meta['evolution'].get('target_iterations', 10)
            while True:
                try:
                    run_loop(run, iterations=target, resume_analysis=recovery.get('action') == 'continue_analysis')
                    break
                except Exception as error:
                    if not service_recovery.retryable_failure(run, error):
                        raise
                    write_json(run.root / '.service/service_failures' / f'{time.time_ns()}.json',
                               {'at': now(), 'error_type': type(error).__name__, 'error': str(error),
                                'iteration': run.meta['evolution']['completed'], 'action': 'wait_then_retry_same_stage'})
                    resume.require_quiescent(run)
                    waiting = service_recovery.wait(run, error)
                    receipt = service_recovery.grant_time(run, waiting)
                    recovery = resume.execute(run)
                    print(f'SERVICE_RESUME {json.dumps(recovery)} receipt={receipt}', flush=True)
        except BaseException as error:
            write_json(run.root / ".service/controller_failure.json", {"at": now(), "phase": run.meta.get("evolution", {}).get("phase"),
                "error_type": type(error).__name__, "error": str(error)})
            run.note(phase="paused")
            raise
