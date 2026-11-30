"""Publish planning feedback and read-only dev cases; keep evaluator internals private."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from .workspace import copy_inputs, write_json
from . import capabilities, versioning


def group_metrics(name, records):
    values = [reward for group in records for reward in group['rewards']]
    complete = [g for g in records if g['stratum'] != 'aborted_or_incomplete']
    episodes = [e for g in records for e in g['source_episodes'] if not e['error'] and type(e.get('passed')) is bool]
    tokens = [e['policy_tokens'] for g in records for e in g['source_episodes'] if type(e.get('policy_tokens')) is int and e['policy_tokens'] >= 0]
    seconds = sorted(e['execution_seconds'] for g in records for e in g['source_episodes']
                     if type(e.get('execution_seconds')) in (int, float) and 0 <= e['execution_seconds'] < float('inf'))
    return {'environment': name, 'tasks': len({g['task_id'] for g in records}), 'groups': len(records),
        'episodes': sum(g['episodes'] for g in records), 'aborted_episodes': sum(g['aborted'] for g in records),
        'mean_reward': statistics.mean(values) if values else None,
        'mean_policy_tokens': statistics.mean(tokens) if tokens else None,
        'p90_execution_seconds': seconds[max(0, math.ceil(0.9*len(seconds))-1)] if seconds else None,
        'time_budget_episodes': sum(e.get('termination') == 'time_budget' for e in episodes),
        'success_rate': sum(e['passed'] for e in episodes)/len(episodes) if episodes else None,
        'mixed_group_fraction': sum(g['stratum'] == 'mixed' for g in complete)/len(complete) if complete else None,
        'mean_within_group_variance': statistics.mean(statistics.pvariance(g['rewards']) for g in complete) if complete else None,
        'group_outcomes': dict(Counter(g['stratum'] for g in records)),
        'per_group': [{'task_id': g['task_id'], 'group_index': g['group_index'], 'rewards': g['rewards'],
                       'variance': statistics.pvariance(g['rewards']) if g['stratum'] != 'aborted_or_incomplete' else None,
                       'outcome': g['stratum']} for g in records]}


def _request_text(row):
    messages = row["messages"]
    phases = (row.get("bench_specific", {}).get("policy_input_format") or {}).get("phases", [])
    for phase in phases:
        if phase.get("name") == "execution":
            start, count = phase["start_message"], phase["initial_context_messages"]
            if not (type(start) is int and type(count) is int and 0 <= start < start + count <= len(messages)):
                raise ValueError("Invalid recorded execution-context boundary")
            messages = list(reversed(messages[start:start + count]))
            break
    request = next((m.get("content") for m in messages if m["role"] == "user" and m.get("content")), "")
    return request if isinstance(request, str) else json.dumps(request, ensure_ascii=False)


def initialize(run):
    root = run.root / "evolve_context"
    for name in ("iterations", "analysis", "evaluation", "training"):
        (root / name).mkdir(parents=True, exist_ok=True)
    experience = root / "experience.md"
    if not experience.exists():
        experience.write_text("# Experience\n\nNo completed interventions yet. Initial coverage and difficulty are hypotheses, not measured learning results.\n")
    if not (root / "capabilities.json").exists():
        write_json(root / "capabilities.json", capabilities.empty())


def publish_analysis(run, source, name):
    source = Path(source)
    report = json.loads((source / "merge_report.json").read_text())
    if report.get("state") not in ("ready", "ready_with_unavailable"):
        raise ValueError("Cannot publish incomplete trajectory analysis to the planner")
    destination = run.root / "evolve_context/analysis" / name
    destination.mkdir(parents=True, exist_ok=True)
    from .analysis_sources import project, markdown
    report, sources = project(report, json.loads((source / 'merge/lineage.json').read_text()), name)
    write_json(destination / 'merge_report.json', report)
    write_json(destination / 'sources.json', sources)
    (destination / 'report.md').write_text(markdown(report))
    for benchmark, entry in report.get('benchmarks', {}).items():
        child = {**report, 'domains': [d for d in report['domains'] if d.get('benchmark') == benchmark],
                 'coverage': entry['coverage'], 'benchmark': benchmark}
        child.pop('benchmarks', None)
        write_json(destination / 'benchmarks' / benchmark / 'merge_report.json', child)
        (destination / 'benchmarks' / benchmark / 'report.md').write_text(markdown(child))
    return report


def evaluation(run, state):
    """Export the existing public trajectory protocol, never raw evaluator records."""
    from evolution.trajectories import load
    protocol = json.loads((run.root / ".service/baseline/protocol.json").read_text())
    if protocol["config"].get("split") != "dev":
        raise ValueError("Planner cases must come from the fixed dev protocol")
    allowed = {f"{domain}:{task}" for domain, tasks in protocol["config"]["task_ids_by_domain"].items() for task in tasks}
    sources = [("baseline", run.root / ".service/baseline/eval_cases.json", state["baseline_metrics"])]
    if state.get("last_job"):
        job = json.loads((run.root / ".service/jobs" / (state["last_job"] + ".json")).read_text())
        if job["state"] != "done" or state["completed"] < 1:
            raise ValueError("Planner cases require a completed evaluation")
        outcome = json.loads((run.root / "evolve_context/iterations" / f"{state['completed']-1:03d}" / "outcome.json").read_text())
        if outcome["job"] != job["id"]:
            raise ValueError("Dev cases and saved iteration outcome differ")
        sources.append((f"round_{state['completed']-1:03d}",
                        run.root / ".service/evaluations" / job["id"] / "eval/eval_cases.json", outcome["metrics"]))
    for name, source, metrics in sources:
        if source.is_symlink() or not source.resolve().is_relative_to(run.root.resolve()):
            raise ValueError("Dev cases must be ordinary files belonging to this run")
        with source.open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        destination = run.root / "evolve_context/evaluation" / name
        index_path = destination / "index.json"
        if index_path.exists():
            saved = json.loads(index_path.read_text())
            if saved.get("format") == "envopt.planner_dev_cases.v1" and saved.get("source_sha256") == source_hash:
                continue
        rows, mappings = load(source, benchmark=state['setting'].get('targets', state['setting']['benchmark']), allowed_cases=allowed)
        from lab.eval_suite import expected_pairs
        counts = Counter((m['case_id'], m.get('repeat_index') or 0) for m in mappings)
        if counts != Counter({pair: 1 for pair in expected_pairs(protocol['config'])}):
            raise ValueError("Planner dev export must include every fixed case and repeat")
        cases, categories = [], defaultdict(Counter)
        for row, mapping in zip(rows, mappings):
            filename = "cases/" + row["id"] + ".json"
            write_json(destination / filename, row)
            preview = _request_text(row)
            cases.append({"id": row["id"], "case_id": mapping["case_id"], "category": row["category"], 'benchmark': row['benchmark'],
                          "passed": row["passed"], "reward": row["reward"], "termination": row["termination"],
                          "messages": len(row["messages"]), "request_preview": preview[:240], "path": filename})
            category = categories[row["category"]]
            category["total"] += 1
            category["passed" if row["passed"] is True else "failed" if row["passed"] is False else "ungraded"] += 1
        write_json(index_path, {"format": "envopt.planner_dev_cases.v1", "split": "dev", "checkpoint": name,
            "benchmark": state["setting"]["benchmark"], "source_sha256": source_hash, "metrics": metrics,
            "categories": dict(categories), "cases": cases,
            "note": "Each record is one complete agent-visible trajectory, not a summary. Match id across checkpoints for the same evaluated repeat; case_id groups repeats. Previews are only for selection. Private simulator state, gold answers and evaluator internals are excluded."})


def training(run, job, *, iteration):
    from evolution.components import for_run
    linked = for_run(run.root)['linked_feedback']
    from evolution.rl_evidence import collect
    private = run.root / ".service/rl_diagnostics" / job["id"]
    _, ledger = collect(run.root, job, private, max_tasks=0, selection="ledger_only")
    groups = defaultdict(list)
    for group in ledger["groups"]:
        groups[group["environment"]].append(group)
    environments = [group_metrics(name, records) for name, records in sorted(groups.items())]
    from .rl_feedback import compact_environment, publish_index, markdown
    publish_index(run.root, ledger, iteration=iteration, job_id=job['id'])
    summary = {"iteration": iteration, "environments": [compact_environment(e) for e in environments],
        "total_groups": ledger["total_groups"], "total_episodes": ledger["total_episodes"],
        "unobserved_tasks": ledger["unobserved_tasks"],
        "sampling_update_range": ledger["sampling_update_range"],
        "training_diagnostics": {key: job.get("rl_audit", {}).get(key) for key in
            ("finite_training_metrics", "nonzero_gradient_observed", "weights_changed")},
        "group_index": f"training/{iteration:03d}/index.json",
        "interpretation": "Online groups span multiple updates. Compare fixed dev metrics across rounds; changing training reward is not a policy improvement measure. Private user/state data is author context, not agent knowledge."}
    write_json(run.root / "evolve_context/iterations" / f"{iteration:03d}" / "training_summary.json", summary)
    (run.root / 'evolve_context/iterations' / f'{iteration:03d}' / 'training_summary.md').write_text(markdown(summary, iteration))
    catalog_path = run.env / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    by_name = {item["environment"]: item for item in environments}
    task_specs = [json.loads(line)["spec"] for line in Path(job["data"]).read_text().splitlines() if line]
    specifications = {task['id']: task for task in task_specs}
    for entry in catalog:
        if entry["id"] in by_name:
            actual = [task for task in task_specs if task["environment"]["id"] == entry["id"]]
            variants = defaultdict(list)
            for group in groups[entry['id']]:
                task = specifications[group['task_id']]
                variants[(task['environment']['sha256'], json.dumps(task['sampling']['parameters'], sort_keys=True))].append(group)
            observations = []
            for (bank_version, parameters), records in variants.items():
                frozen = f"env/versions/{bank_version}/{entry['id']}.py"
                path = frozen if versioning.git(run.root, 'cat-file', '-e', f"{job['revision']}:{frozen}", check=False).returncode == 0 else f"env/bank/{entry['id']}.py"
                source = versioning.git(run.root, 'show', f"{job['revision']}:{path}", text=False).stdout
                metric = group_metrics(entry['id'], records)
                observations.append({'iteration': iteration, 'job': job['id'], 'input_revision': job.get('revision'),
                    'source_sha256': hashlib.sha256(source).hexdigest(), 'bank_sha256': bank_version,
                    'parameters': json.loads(parameters), 'policy_initialization': ledger['policy_initialization'],
                    **{k: metric[k] for k in ('tasks', 'episodes', 'aborted_episodes', 'success_rate',
                        'mean_reward', 'mixed_group_fraction', 'group_outcomes', 'mean_policy_tokens', 'p90_execution_seconds', 'time_budget_episodes')}})
            entry['last_rl_variants'] = observations
            matching = [row for row in observations if row['source_sha256'] == entry['source_sha256']
                        and row['parameters'] == entry.get('sampling', {}).get('parameters')]
            entry['last_rl'] = (matching or observations)[-1]
    write_json(catalog_path, catalog)
    provenance_path = run.root / 'evolve_context/iterations' / f'{iteration:03d}' / 'task_provenance.json'
    if provenance_path.is_file():
        provenance = {row['task_id']: row for row in json.loads(provenance_path.read_text())}
        if set(provenance) != set(specifications):
            raise ValueError('Task provenance does not match the actual training dataset')
        index_path = run.root / 'evolve_context/training' / f'{iteration:03d}' / 'index.json'
        group_index = json.loads(index_path.read_text())
        for group in group_index['groups']:
            origin = provenance[group['task_id']]
            if origin['environment'] != specifications[group['task_id']]['environment']:
                raise ValueError('RL provenance disagrees with the Task environment version')
            group.update(environment_version=origin['environment'], parameters=origin['parameters'],
                         construction_pass=origin['construction_pass'])
            if linked:
                group['capabilities'] = origin['capabilities']
        write_json(index_path, group_index)
        write_json(run.root / 'evolve_context/iterations' / f'{iteration:03d}' / 'rl_variants.json', {
            'environments': [{'environment': e['id'], 'observations': e.get('last_rl_variants', [])}
                             for e in catalog if e['id'] in by_name],
            'note': 'Version and sampler specific online observations; not final-checkpoint probes.'})
        from .exposure import publish as publish_exposure
        publish_exposure(run, iteration)
    materials = [{"source": job["data"], "target": f"{job['id']}/tasks.jsonl"}]
    for path in sorted(Path(job["out"]).glob("rollouts-node-*.tar.gz")):
        materials.append({"source": str(path), "target": f"{job['id']}/{path.name}"})
    budget = Path(job["out"]) / "training_budget.json"
    materials.append({"source": str(budget), "target": f"{job['id']}/training_budget.json"})
    return summary, materials


def current(run, state, *, analysis_name, materials):
    initialize(run)
    evaluation(run, state)
    from .current_brief import publish
    publish(run, state, analysis_name)


def publish_plan(run, plan, experience, output, *, iteration, pass_index=0):
    destination = run.root / "evolve_context/iterations" / f"{iteration:03d}"
    if pass_index:
        destination /= f'refills/{pass_index:02d}'
    destination.mkdir(parents=True, exist_ok=True)
    from evolution.components import linked_contract
    if linked_contract(run.root):
        definitions = capabilities.prepare(run.root, plan.get("capability_updates", []))
        capabilities.publish(run.root, definitions, iteration=iteration)
        write_json(destination / 'capabilities.json', definitions)
        write_json(destination / 'capabilities_at_plan.json', definitions)
    write_json(destination / "plan.json", plan)
    before = run.root / "evolve_context/experience.md"
    if not (destination / "experience_before.md").exists():
        copy_inputs(before, destination / "experience_before.md")
    (destination / "experience.md").write_text(experience)
    before.write_text(experience)
    copy_inputs(output / "session.json", destination / "planning_session.json")
    copy_inputs(output / "final.md", destination / "planning_summary.md")
