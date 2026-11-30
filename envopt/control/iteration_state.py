"""Successful iterations are facts; submissions and Planner views are projections.

Only a newly started controller calls this module. It does not alter Lab, policy,
evaluation or run-local agent code, and never rewrites model checkpoints.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import time

from . import versioning
from .workspace import copy_inputs, now, write_json


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def completed(run):
    """Validate the canonical chain, never infer iteration from a directory number."""
    state = run.meta['evolution']
    rows, previous = [], ''
    for index in range(state['completed']):
        outcome = read(run.root / 'evolve_context/iterations' / f'{index:03d}/outcome.json')
        if not outcome:
            raise ValueError(f'Missing completed iteration {index}; reconcile before planning')
        job = read(run.root / '.service/jobs' / f"{outcome['job']}.json", {})
        if (job.get('state') != 'done' or job.get('round_id') != outcome['round']
                or job.get('metrics') != outcome['metrics'] or (job.get('resume_job') or '') != previous):
            raise ValueError(f'Iteration {index} disagrees with its completed job/lineage')
        rows.append((index, outcome, job))
        previous = job['id']
    if (state.get('last_job') or '') != previous:
        raise ValueError('Last checkpoint disagrees with the successful iteration chain')
    return rows


def clean_context(run):
    """Archive uncommitted derived feedback, preserving current construction evidence."""
    rows = completed(run)
    count = run.meta['evolution']['completed']
    root = run.root / 'evolve_context'
    allowed = {'baseline', *(f'round_{i:03d}' for i, _, _ in rows)}
    stale = []
    for section in ('analysis', 'evaluation', 'training'):
        for path in (root / section).iterdir():
            valid = path.name in allowed if section != 'training' else (
                path.name.isdigit() and int(path.name) < count)
            if not valid:
                stale.append(path)
    stale += [p for p in (root / 'iterations').iterdir()
              if p.name.isdigit() and int(p.name) > count]
    if not count and (root / 'previous_review.json').exists():
        stale.append(root / 'previous_review.json')
    if stale:
        archive = run.root / '.service/context_archive' / str(time.time_ns())
        for path in stale:
            target = archive / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))
    return rows


def publish_context(run, state, *, analysis_name, materials):
    from . import planning_context
    rows = clean_context(run)
    allowed_jobs = {job['id'] for _, _, job in rows}
    if any(item['target'].split('/')[0] not in allowed_jobs for item in materials):
        raise ValueError('Planner material references an uncommitted training job')
    expected = f"round_{state['completed']-1:03d}" if rows else 'baseline'
    from evolution.components import for_run
    components = for_run(run.root)
    if analysis_name != (expected if components['merge_analysis'] else None):
        raise ValueError('Planner analysis does not describe the latest completed iteration')
    if (state.get('analysis_checkpoint') != (state.get('last_job') or 'baseline')
            or (rows and state.get('feedback_checkpoint') != state.get('last_job'))):
        raise ValueError('Planner analysis/RL feedback checkpoint pointers disagree')
    for index, outcome, job in rows:
        training = read(run.root / 'evolve_context/training' / f'{index:03d}/index.json', {})
        if training.get('iteration') != index or training.get('task_file') != f"training/{job['id']}/tasks.jsonl":
            raise ValueError('Planner RL feedback references another iteration/job')
        path = run.root / 'evolve_context/evaluation' / f'round_{index:03d}/index.json'
        if path.is_file():
            index_value = read(path)
            source = run.root / '.service/evaluations' / job['id'] / 'eval/eval_cases.json'
            if index_value.get('source_sha256') != sha(source) or index_value.get('metrics') != outcome['metrics']:
                raise ValueError('Published historical Dev evidence differs from its committed source')
        elif index < state['completed'] - 1:
            raise ValueError('Missing historical Planner Dev index')
    planning_context.current(run, state, analysis_name=analysis_name, materials=materials)
    history_path = run.root / 'evolve_context/history.json'
    history = read(history_path)
    history['available_plans'] = [str(p.relative_to(run.root / 'evolve_context'))
        for p in sorted((run.root / 'evolve_context/iterations').rglob('plan.json'))
        if p.relative_to(run.root / 'evolve_context/iterations').parts[0].isdigit()]
    write_json(history_path, history)
    path = run.root / 'evolve_context/current.md'
    clarification = '\n## Iteration identity\n\n'
    clarification += (f"This is logical iteration {state['completed']} (zero-based), not a submission number. "
                      'Retries do not add training iterations. Restored completed files take precedence over abandoned intentions in this session. ')
    if rows and components['linked_feedback']:
        clarification += (f"Previous completed training coverage: `iterations/{state['completed']-1:03d}/coverage_execution.json`. "
                          '`coverage_execution.json` may describe the current untrained construction; read its iteration before comparing. ')
    clarification += 'An interrupted plan/probe is diagnostic evidence, never a completed RL intervention.\n'
    path.write_text(path.read_text() + clarification)


def _same_or_absent(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f'Refusing to replace conflicting completed artifact: {path.name}')


def _artifacts(run, job):
    from .resume import _checkpoint
    evaluation = run.root / '.service/evaluations' / job['id'] / 'eval'
    return {'data_sha256': sha(job['data']), 'eval_cases_sha256': sha(evaluation / 'eval_cases.json'),
            'eval_results_sha256': sha(evaluation / 'eval_results.json'), 'checkpoint': job['checkpoint'],
            'checkpoint_index_sha256': _checkpoint(job),
            'training_checkpoint': job['training_checkpoint']}


def finalize(run, job, *, iteration, outcome=None):
    """Commit once, then idempotently project outcomes/state/boundary.

    The private commit record is written only after all referenced evidence and
    immutable boundary snapshots exist. An interruption after that point needs
    only another finalize, never another train/eval. No failure handler here
    downgrades a successfully completed Lab job.
    """
    marker = run.root / '.service/iteration_commits' / f'{iteration:03d}.json'
    record = read(marker)
    state = run.meta['evolution']
    if record is None:
        source_state = state
        if state['completed'] == iteration + 1:
            previous = read(run.root / '.service/api_boundary.json', {}).get('evolution', {})
            if (state['phase'] != 'ready' or state.get('last_job') != job['id']
                    or previous.get('completed') != iteration or outcome is None):
                raise ValueError('Ambiguous legacy partial completion')
            source_state = {**state, 'completed': iteration, 'last_job': previous.get('last_job'),
                            'last_metrics': previous.get('last_metrics', previous.get('baseline_metrics'))}
        if source_state['completed'] != iteration or job.get('state') != 'done' or not job.get('training_completed'):
            raise ValueError('Finalize requires the current iteration and a completed train/eval job')
        if (job.get('run') != str(run.root) or job.get('resume_job', '') != (source_state.get('last_job') or '')
                or job.get('round_id') != run.meta.get('active_round')):
            raise ValueError('Finalize job identity/initialization does not match this iteration')
        revision = versioning.revision(run.root, clean=True)
        manifest = read(run.root / '.service/rounds' / f"{job['round_id']}.json")
        if revision != job['revision'] or manifest['revision'] != revision:
            raise ValueError('Completed job input revision changed')
        from .resume import validate_evaluation, _checkpoint
        _checkpoint(job)
        validate_evaluation(run, job)
        directory = run.root / 'evolve_context/iterations' / f'{iteration:03d}'
        if outcome is None:
            construction = read(run.out / 'generation' / f'{iteration:03d}/construction.json', {})
            session = read(directory / 'planning_session.json', {})
            seconds = time.time() - state['iteration_started_epoch']
            outcome = {'round': job['round_id'], 'input_revision': revision, 'job': job['id'],
                       'metrics': job['metrics'], 'previous_metrics': state.get('last_metrics', state['baseline_metrics']),
                       'seconds': seconds, 'iteration_seconds': seconds, 'completed_at': now(),
                       'rl_audit': job.get('rl_audit'),
                       'planner_seconds': construction.get('planner_seconds', session.get('seconds', 0))}
        if outcome['job'] != job['id'] or outcome['metrics'] != job['metrics'] or outcome['round'] != job['round_id']:
            raise ValueError('Outcome differs from the finished job')
        _same_or_absent(directory / 'outcome.json', outcome)
        _same_or_absent(run.root / 'rounds' / job['round_id'] / 'analysis/outcome.json', outcome)
        next_state = deepcopy(source_state)
        next_state.update(completed=iteration + 1, last_job=job['id'], last_metrics=job['metrics'], phase='ready')
        next_state.pop('active_job', None)
        snapshot = marker.parent / f'{iteration:03d}_snapshots'
        boundary = {'revision': revision, 'evolution': next_state, 'active_round': job['round_id'],
                    'profile_sha256': sha(run.root / '.service/experiment_config.json')}
        for name, suffix in [('experience', '.md'), ('capabilities', '.json')]:
            source = run.root / 'evolve_context' / (name + suffix)
            digest = sha(source)
            target = snapshot / (name + '_' + digest + suffix)
            if not target.exists():
                copy_inputs(source, target)
            if sha(target) != digest:
                raise ValueError('Boundary snapshot differs from its content address')
            boundary[name] = str(target.relative_to(run.root))
            boundary[name + '_sha256'] = digest
        from lab.service import _public_job
        record = {'format': 'envopt.iteration_commit.v1', 'iteration': iteration,
                  'job': job['id'], 'outcome': outcome, 'boundary': boundary,
                  'training_result': _public_job(job), 'artifacts': _artifacts(run, job)}
        write_json(marker, record)
    if record['job'] != job['id'] or record['iteration'] != iteration:
        raise ValueError('Iteration already committed with another job')
    if state['completed'] > iteration + 1:
        return record['outcome']  # Never rewind a subsequent iteration.
    if state['completed'] not in (iteration, iteration + 1):
        raise ValueError('Commit is outside the current recovery boundary')
    if (job.get('state') != 'done' or job.get('revision') != record['outcome']['input_revision']
            or job.get('round_id') != record['outcome']['round'] or job.get('metrics') != record['outcome']['metrics']):
        raise ValueError('Committed job metadata changed')
    if _artifacts(run, job) != record['artifacts']:
        raise ValueError('Committed training/evaluation artifacts changed')
    if state['completed'] == iteration + 1 and state.get('last_job') != job['id']:
        raise ValueError('Committed checkpoint and current state disagree')
    boundary = record['boundary']
    if sha(run.root / '.service/experiment_config.json') != boundary['profile_sha256']:
        raise ValueError('Saved experiment settings changed during finalization')
    for name in ('experience', 'capabilities'):
        if sha(run.root / boundary[name]) != boundary[name + '_sha256']:
            raise ValueError('Committed boundary snapshot changed')
    current_boundary = read(run.root / '.service/api_boundary.json', {})
    recorded_state = current_boundary.get('evolution', {})
    if (recorded_state.get('completed', -1) > iteration + 1
            or (recorded_state.get('completed') == iteration + 1 and recorded_state.get('last_job') != job['id'])):
        raise ValueError('A different completed boundary is already authoritative')
    directory = run.root / 'evolve_context/iterations' / f'{iteration:03d}'
    destinations = [(directory / 'outcome.json', record['outcome']),
                    (run.root / 'rounds' / record['outcome']['round'] / 'analysis/outcome.json', record['outcome']),
                    (directory / 'training_result.json', record['training_result'])]
    for path, value in destinations:
        _same_or_absent(path, value)
    for path, value in destinations:
        if not path.exists():
            write_json(path, value)
    if state['completed'] == iteration:
        run.note(evolution=boundary['evolution'], active_round=boundary['active_round'], phase='idle')
    if current_boundary.get('evolution', {}).get('completed', -1) < iteration + 1:
        write_json(run.root / '.service/boundaries' / f'{iteration+1:03d}/boundary.json', boundary)
        write_json(run.root / '.service/api_boundary.json', boundary)
    return record['outcome']
