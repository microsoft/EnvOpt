"""Read-only training counts from native step receipts, separate from targets.

No inference from the requested rollout count is labelled actual training.
Only logged completed train steps with matching finite-tail batches are counted.
Failed and resumed submissions remain separate attempts in the report.
"""
import json
from pathlib import Path
import time

from .workspace import now, write_json


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def attempt_counts(run, job):
    from lab.rl.audit import training_steps_from_text
    output = Path(job['out'])
    if not output.resolve().is_relative_to(run.resolve()):
        raise ValueError('Training evidence must belong to this run')
    budget = read(output / 'training_budget.json', {})
    audit = read(output / 'rollout_audit.json', {})
    steps = list(audit.get('training_steps', []))
    for name in ('slime.log', 'slime_live.log'):
        path = output / name
        if path.is_file():
            steps += training_steps_from_text(path.read_text(errors='replace'))
    by_id, problems = {}, []
    for step in steps:
        if 'step' not in step or 'global_batch_size' not in step:
            continue
        index, batch = step['step'], step['global_batch_size']
        if int(index) != index or int(batch) != batch or batch <= 0:
            problems.append('Invalid train step/batch count')
            continue
        index, batch = int(index), int(batch)
        if index in by_id and by_id[index] != batch:
            problems.append(f'Conflicting train batch for step{index}')
        by_id[index] = batch
    tasks, episodes = budget.get('tasks_per_update', []), budget.get('episodes_per_update', [])
    start = budget.get('rollout_start')
    actual_tasks = actual_episodes = None
    if start is not None and tasks and len(tasks) == len(episodes):
        actual_tasks = actual_episodes = 0
        for step, batch in by_id.items():
            offset = step - start
            if not 0 <= offset < len(tasks) or episodes[offset] != batch:
                problems.append(f'Observed train step{step} disagrees with dataset batch receipt')
                continue
            actual_tasks += tasks[offset]
            actual_episodes += batch
        if problems:
            actual_tasks = actual_episodes = None
    result = {'job': job['id'], 'submission': job.get('round_id'), 'state': job['state'],
              'training_completed': bool(job.get('training_completed')),
              'dataset_tasks': budget.get('records'), 'rollout_n': budget.get('samples_per_prompt'),
              'planned_updates': len(tasks) if tasks else None,
              'planned_episodes': budget.get('requested_episodes'),
              'observed_update_steps': sorted(by_id), 'actual_updates': len(by_id) if budget else None,
              'actual_trained_tasks': actual_tasks, 'actual_training_episodes': actual_episodes,
              'recorded_rollout_tasks': audit.get('unique_tasks'),
              'recorded_rollout_episodes': audit.get('recorded_episodes'),
              'aborted_rollout_episodes': audit.get('aborted_episodes'),
              'evidence_directory': str(output), 'problems': problems}
    if job.get('training_completed') and (actual_episodes is None or actual_episodes != budget.get('requested_episodes')):
        problems.append('Completed training count not yet verified against requested episodes')
    return result


def snapshot_cohort(cohort_path):
    cohort_path = Path(cohort_path)
    cohort = read(cohort_path)
    destination = cohort_path.parent / 'training_samples.json'
    prior = read(destination, {})
    previous = {row['run']: row for row in prior.get('runs', [])}
    entries, alerts = [], []
    for row in cohort['runs']:
        run = Path(row['run'])
        state = read(run / 'run.json')['evolution']
        current = state['completed']
        journal = read(run / f'out/generation/{current:03d}/construction.json', {})
        accepted = len(journal.get('tasks', []))
        old = previous.get(str(run), {})
        changed_at = old.get('last_task_growth_epoch', time.time())
        if old.get('iteration_index') != current or accepted > old.get('accepted_tasks', 0):
            changed_at = time.time()
        construction_started = None
        if journal.get('deadline_epoch') is not None:
            profile = read(run / '.service/experiment_config.json')
            construction_started = (journal['deadline_epoch']
                                    - profile['evolver']['construction_budget']['timeout_seconds'])
            changed_at = max(changed_at, construction_started)
        item = {'benchmark': row['benchmark'], 'run': str(run), 'completed_iterations': current,
                'iteration_index': current, 'phase': state['phase'], 'accepted_tasks': accepted,
                'final_selected_tasks': accepted if journal.get('state') == 'ready' else None,
                'withdrawn_tasks': sum(len(x.get('tasks', [])) for x in journal.get('invalidations', [])),
                'candidate_starts': journal.get('candidate_starts', 0),
                'construction_deadline_epoch': journal.get('deadline_epoch'),
                'construction_started_epoch': construction_started,
                'last_task_growth_epoch': changed_at, 'rounds': []}
        jobs = [read(path) for path in (run / '.service/jobs').glob('*.json')]
        indices = {current} | {int(p.parent.name) for p in (run / 'out/generation').glob('*/construction.json')}
        for index in sorted(indices):
            construction = read(run / f'out/generation/{index:03d}/construction.json', {})
            iteration = {'round': index + 1, 'accepted_tasks': len(construction.get('tasks', [])),
                         'final_selected_tasks': len(construction.get('tasks', [])) if construction.get('state') == 'ready' else None,
                         'attempts': []}
            for job in jobs:
                manifest = read(run / f'.service/rounds/{job["round_id"]}.json', {})
                if manifest.get('iteration') == index:
                    attempt = attempt_counts(run, job)
                    iteration['attempts'].append(attempt)
                    if attempt['problems']:
                        alerts.append(f'{row["benchmark"]} round{index+1} job{job["id"]}: training count evidence needs diagnosis')
            if construction.get('state') == 'ready' and len(construction.get('tasks', [])) < 40:
                alerts.append(f'{row["benchmark"]} round{index+1}: final-selected Tasks below40')
            item['rounds'].append(iteration)
        if journal.get('state') not in (None, 'ready') and time.time() - changed_at >= 3600:
            alerts.append(f'{row["benchmark"]} round{current+1}: no accepted Task growth for60min')
        entries.append(item)
    record = {'protocol': 'observed_training_samples_v1', 'at': now(),
              'definition': 'Actual training counts use unique completed train step IDs and their verified global batch sizes; generated rollouts are separate; missing evidence stays null; attempts are never silently summed.',
              'runs': entries, 'alerts': alerts}
    write_json(destination, record)
    lines = ['# Actual training samples', '', f'Updated: {record["at"]}', '',
             '| Benchmark | Round | Job | Final Tasks | Dataset Tasks | Trained Tasks | Training Episodes | Updates | Recorded Rollouts |',
             '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    cell = lambda value: '' if value is None else str(value)
    for run in entries:
        for iteration in run['rounds']:
            attempts = iteration['attempts'] or [{}]
            for attempt in attempts:
                values = [run['benchmark'], iteration['round'], attempt.get('job'), iteration['final_selected_tasks'],
                          attempt.get('dataset_tasks'), attempt.get('actual_trained_tasks'),
                          attempt.get('actual_training_episodes'), attempt.get('actual_updates'),
                          attempt.get('recorded_rollout_episodes')]
                lines.append('| ' + ' | '.join(cell(v) for v in values) + ' |')
    lines += ['', record['definition'], '']
    if alerts:
        lines += ['Alerts:', *['- ' + alert for alert in alerts], '']
    temporary = destination.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines))
    temporary.replace(destination.with_suffix('.md'))
    return {'state': 'updated', 'report': str(destination), 'alerts': alerts}
