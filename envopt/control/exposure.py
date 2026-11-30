"""Compact planned/accepted/observed coverage; semantic labels remain hypotheses."""
from collections import Counter
import json

from . import capabilities
from .workspace import write_json


def _read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def publish(run, iteration, *, accepted=None):
    from evolution.components import for_run
    if not for_run(run.root)['linked_feedback']:
        return None  # Raw plans, accepted Task provenance and RL records remain available.
    directory = run.root / 'evolve_context/iterations' / f'{iteration:03d}'
    if accepted is None:
        accepted = _read(directory / 'task_provenance.json', [])
    plans = [_read(directory / 'plan.json', {})]
    plans += [_read(path, {}) for path in sorted((directory / 'refills').glob('*/plan.json'))]
    groups = _read(run.root / 'evolve_context/training' / f'{iteration:03d}' / 'index.json', {}).get('groups', [])
    catalog = _read(run.env / 'catalog.json', [])
    pairs, planned = set(), Counter()
    for plan in plans:
        for item in plan.get('items', []):
            for capability in item.get('target', {}).get('capabilities', []):
                key = (capability, item['environment'])
                pairs.add(key)
                planned[key] += item['sampling']['count']
    for env in catalog:
        pairs |= {(capability, env['id']) for capability in env.get('capability_ids', [])}
    for row in accepted:
        pairs |= {(capability, row['environment']['id']) for capability in row['capabilities']}
    names = {row['id'] for row in catalog}
    definitions = capabilities.load(run.root)['capabilities']
    rows = []
    for definition in definitions:
        identity = definition['id']
        environments = sorted(env for cap, env in pairs if cap == identity)
        for env in environments or [None]:
            instances = [row for row in accepted if env and row['environment']['id'] == env and identity in row['capabilities']]
            task_ids = {row['task_id'] for row in instances}
            observed = [group for group in groups if group['task_id'] in task_ids]
            complete = [g for g in observed if g['outcome'] != 'aborted_or_incomplete']
            attempts = planned[(identity, env)]
            phase = ('trained' if complete else 'rl_incomplete' if observed else 'awaiting_rl' if instances
                     else 'not_realized' if attempts else 'not_sampled' if env in names else 'not_designed')
            rows.append({'capability': identity, 'environment': env, 'state': phase,
                'candidate_tasks': attempts, 'accepted_tasks': len(task_ids),
                'observed_tasks': len({g['task_id'] for g in observed}),
                'trained_tasks': len({g['task_id'] for g in complete}),
                'mixed_groups': sum(g['outcome'] == 'mixed' for g in complete), 'complete_groups': len(complete),
                'versions': len({r['environment']['sha256'] for r in instances})})
    result = {'iteration': iteration, 'rows': rows,
        'note': 'Labels are evidence-linked planning hypotheses, not automatic proof that every trajectory exercised a mechanism. '
                'Trained means a complete RL group in published completed-job feedback, not mastery. '
                'Requirements overlap; do not sum their Task counts. Inspect actual cases/rollouts for semantic confirmation.'}
    write_json(directory / 'coverage_execution.json', result)
    write_json(run.root / 'evolve_context/coverage_execution.json', result)
    return result
