"""Compact decision facts; full history and source integrity remain indexed."""
from collections import Counter
import json
from pathlib import Path

from . import capabilities
from .workspace import write_json


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def rate(value):
    if type(value) not in (int, float):
        return '—'
    return f'{value:.2%}' if 0 <= value <= 1 else f'{value:.4g}'


def pool_summary(catalog):
    result = []
    for entry in catalog:
        measured = entry.get('last_rl') or {}
        matches = bool(measured and measured.get('source_sha256') and measured.get('source_sha256') == entry.get('source_sha256')
                       and measured.get('parameters') == entry.get('sampling', {}).get('parameters'))
        result.append({'environment': entry['id'], 'enabled': entry.get('sampling_enabled', True),
                       'capabilities': entry.get('capability_ids', []),
                       'measurement': 'matching_version' if matches else 'old_version' if measured else 'unmeasured',
                       'measured_iteration': measured.get('iteration'),
                       'mean_reward': measured.get('mean_reward'), 'groups': measured.get('group_outcomes', {}),
                       **{k: measured[k] for k in ('mean_policy_tokens', 'p90_execution_seconds', 'time_budget_episodes') if measured.get(k) is not None}})
    return result


def publish(run, state, analysis_name):
    from evolution.components import for_run, native, LINKED_VIEWS
    components = for_run(run.root)
    linked = components['linked_feedback']
    root = run.root / 'evolve_context'
    if not linked and any((root / name).exists() for name in LINKED_VIEWS):
        raise ValueError('Disabled linked feedback has stale views; do not switch an existing research session')
    completed = state['completed']
    checkpoint = f'round_{completed-1:03d}' if state.get('last_job') else 'baseline'
    outcomes = [(p.parent.name, read(p)) for p in sorted((root / 'iterations').glob('*/outcome.json'))
                if p.parent.name.isdigit() and int(p.parent.name) < completed]
    baseline = state['baseline_metrics']
    latest = outcomes[-1][1].get('metrics', {}) if outcomes else baseline
    previous = outcomes[-2][1].get('metrics', {}) if len(outcomes) > 1 else baseline
    history = [{'iteration': name, 'metrics': value.get('metrics', {}), 'path': f'iterations/{name}'}
               for name, value in outcomes]
    write_json(root / 'history.json', {'completed': history,
        'available_plans': [str(p.relative_to(root)) for p in sorted((root / 'iterations').glob('*/*plan.json'))],
        'eval_checkpoints': sorted(p.parent.name for p in (root / 'evaluation').glob('*/index.json'))})
    catalog = read(run.env / 'catalog.json', [])
    coverage = None
    if linked:
        coverage = capabilities.view(run.root, checkpoint, catalog)
        write_json(root / 'capability_view.json', coverage)
        write_json(root / 'capability_summary.json', {
            'mapped_tasks': coverage['mapped_tasks'], 'total_tasks': coverage['total_tasks'],
            'unmapped_by_category': dict(Counter(t.split(':', 1)[0] for t in coverage['unmapped_task_ids'])),
            'capabilities': [{'id': r['id'], 'domain': r['domain'], 'requirement': r['requirement'],
                              'tasks': r['task_count'], 'baseline': r['baseline']['success_rate'], 'current': r['current']['success_rate'],
                              'environments': [e['id'] for e in r['environments']]} for r in coverage['capabilities']],
            'note': 'Overlapping task memberships, not isolated capability measurements. Exact memberships remain available in capabilities.json.'})
    pool = pool_summary(catalog)
    if not linked:
        for entry in pool:
            entry.pop('capabilities', None)
    write_json(root / 'pool_summary.json', {'environments': pool,
        'note': 'These are historical online rewards at the recorded version and iteration, not fresh measurements of the final checkpoint.'})
    if native(run.root) and not linked:
        paths = ['experience.md', 'history.json', 'pool_summary.json',
                 f'evaluation/{checkpoint}/index.json', 'iterations/', 'training/']
        if components['merge_analysis']:
            paths.append(f'analysis/{analysis_name}/report.md')
        execution = read(run.root / '.service/experiment_config.json', {}).get('rl', {})
        limits = {k: execution.get(k) for k in ('max_policy_turns', 'episode_timeout_sec',
            'rollout_max_response_len', 'rollout_max_context_len', 'rollout_batch_size', 'n_samples_per_prompt',
            'user_end_protocol', 'output_budget_protocol') if k in execution}
        (root / 'current.md').write_text('# Current experiment\n\n' +
            f"Benchmark: {state['setting']['benchmark']}. Policy: {state['setting'].get('model_profile', 'qwen3_4b_instruct')}.\n" +
            f'Completed iterations: {completed}. Current iteration: {completed} (zero-based).\n' +
            f"Task target: {state['setting']['budget']}; actual positive mechanical-valid delivery trains.\n" +
            'Enabled modules: ' + json.dumps(components, sort_keys=True) + '\n\n' +
            (('Dev benchmarks representing the task capabilities to improve: ' + ', '.join(state['setting']['targets']) + '. One shared Task budget and policy; metrics remain per benchmark, with no automatic task quotas.\n\n') if state['setting'].get('targets') else '') +
            'Fixed Dev metrics (not Test):\n' + json.dumps({'baseline': baseline, 'previous': previous, 'current': latest}, indent=2) +
            '\n\nAvailable files relative to evolve_context/:\n\n' + '\n'.join('- ' + p for p in paths) +
            '\n\nRuntime limits:\n' + json.dumps(limits, indent=2) +
            '\n\nCurrent recorded issues:\n' + json.dumps(state.get('issues', [])) + '\n')
        return
    profile = state['setting'].get('model_profile', 'qwen3_4b_instruct')
    models = {'qwen3_4b_instruct': 'Qwen3-4B-Instruct-2507', 'qwen3_8b_thinking': 'Qwen3-8B (thinking)',
              'qwen3_8b_nothinking': 'Qwen3-8B (non-thinking)'}
    lines = ['# Current planning brief', '',
             f"Benchmark: {state['setting']['benchmark']}. Policy: {models.get(profile, profile)}. "
             f"Completed iterations: {completed}. Plan iteration: {completed} (zero-based). Task budget: {state['setting']['budget']}.",
             '', '## Fixed dev results', '',
             '| Metric / subset | Baseline | Previous | Current | Change from previous |',
             '|---|---:|---:|---:|---:|']
    execution = read(run.root / '.service/experiment_config.json', {}).get('rl', {})
    merge_policy = read(run.root / '.service/experiment_config.json', {}).get('evolver', {}).get('analysis_merge', {})
    if merge_policy.get('scope') == 'per_benchmark':
        lines[3:3] = ['BM merges each benchmark independently; read the separate target sections/reports. The shared Planner may relate mechanisms across targets, without interpreting separately named domains as distinct measured capabilities. Historical analysis may use the earlier joint scope; do not infer gains from changed grouping or counts.', '']
    if execution:
        lines[3:3] = [f"Training limits: {state['setting'].get('max_policy_turns', '—')} agent turns; "
            f"{execution.get('rollout_max_response_len', '—')} output tokens per response (including reasoning); "
            f"{execution.get('rollout_max_context_len', '—')} context tokens; "
            f"{execution.get('rollout_batch_size', '—')} Tasks/update × {execution.get('n_samples_per_prompt', '—')} fresh episodes.", '']
        if execution.get('episode_budget_protocol') == 'completed_turns_v1':
            lines[5:5] = [f"Interaction budget: {execution['episode_timeout_sec']} seconds per episode after admission; " +
                ('completed outputs remain trainable but any time/turn/output cutoff receives zero reward. '
                 if execution.get('output_budget_protocol') == 'cutoff_zero_v1' else
                 'completed outputs retain their actual-state reward at cutoff. ')
                + 'API/environment/judge failures are excluded, not scored as policy failure.', '']
    if state['setting'].get('targets'):
        keys = sorted(set(latest) | set(baseline))
        lines[3:3] = ['Dev benchmarks representing the task capabilities to improve: ' + ', '.join(state['setting']['targets']) + '. One shared environment bank, Task budget and policy; compare each benchmark separately. No pooled score or mandatory per-benchmark Task quota. Seek improvements in the represented capabilities; use Dev feedback to assess gains and regressions.', '']
    else:
        keys = ['overall'] + sorted(k for k in set(latest) | set(baseline) if k not in {'overall', 'task_weighted', 'task_goal_completion'})
    if execution.get('output_budget_protocol') == 'unfinished_zero_v1':
        lines[5:5] = ['Output budget: a genuinely length-truncated unfinished episode receives zero reward; completed tokens remain trainable. This is not a forced negative advantage or an infrastructure error.', '']
    for key in keys:
        now, before = latest.get(key), previous.get(key)
        delta = (f'{100*(now-before):+.2f} pp' if type(now) in (int, float) and type(before) in (int, float)
                 and 0 <= now <= 1 and 0 <= before <= 1 else '—')
        lines.append(f'| {key} | {rate(baseline.get(key))} | {rate(before)} | {rate(now)} | {delta} |')
    lines += ['', 'Compare subsets and concrete cases before attributing a change to an intervention. Historical comparisons are in `history.json`.',
              '', '## Training and environment pool', '']
    if linked:
        lines += [f"Pool: {len(pool)} environments, {sum(e['enabled'] for e in pool)} enabled. "
                  f"Documented task-requirement memberships cover {coverage['mapped_tasks']}/{coverage['total_tasks']} dev tasks. "
                  'Membership coverage is not proof of complete capability coverage or isolated skill mastery.',
                  '`pool_summary.json` contains environment reward/version summaries; `capability_summary.json` links requirement groups and environments. Read relevant source or parameters when needed.']
    else:
        lines += [f"Pool: {len(pool)} environments, {sum(e['enabled'] for e in pool)} enabled. ",
                  '`pool_summary.json` contains environment reward/version summaries. Read relevant source or parameters when needed.']
    if (root / 'coverage_execution.json').is_file():
        lines += ['`coverage_execution.json` distinguishes planned, accepted and actually observed/trained Tasks. '
                  'Use `python inspect_context.py coverage --capability ID` to locate a specific gap; labels alone do not prove mechanism exposure.']
    if completed:
        path = root / 'iterations' / f'{completed-1:03d}'
        summary = read(path / 'training_summary.json', {})
        from .planning_feedback import previous_plan
        plan = previous_plan(run.root, completed-1)
        selection = read(path / 'generation_summary.json', {})
        changes = read(path / 'changes.json', [])
        allocations = {r['environment']: r for r in selection.get('per_environment', [])}
        training = {r['environment']: r for r in summary.get('environments', [])}
        implemented = {r['environment']: r for r in changes}
        accepted_changes = {r['environment']: r for r in changes if r['state'] == 'ready'}
        origins = read(path / 'task_provenance.json', [])
        variant_feedback = {r['environment']: r['observations'] for r in read(path / 'rl_variants.json', {}).get('environments', [])}
        review = []
        for item in plan.get('items', []) if linked else []:
            name = item['environment']; actual = allocations.get(name, {}); observed = training.get(name)
            if not item.get('expected_effect') and item.get('action') not in ('create', 'revise', 'pause') and actual.get('planned') == actual.get('actual'):
                continue
            review.append({'environment': name, 'action': item['action'], 'expected_effect': item.get('expected_effect'),
                'planned_tasks': item.get('sampling', {}).get('count'), 'selected_tasks': actual.get('actual'),
                'last_candidate_state': actual.get('state'), 'change': accepted_changes.get(name, {}).get('change'),
                'reported_limitations': accepted_changes.get(name, implemented.get(name, {})).get('limitations', []),
                'training': {k: observed.get(k) for k in ('mean_reward', 'group_outcomes')} if observed else None})
            if origins:
                review[-1]['accepted_by_construction_pass'] = dict(Counter(r['construction_pass'] for r in origins if r['environment']['id'] == name))
                review[-1]['training_variants'] = [{k: row[k] for k in ('parameters', 'tasks', 'mean_reward', 'group_outcomes')}
                                                   for row in variant_feedback.get(name, [])]
        if linked:
            write_json(root / 'previous_review.json', {'iteration': completed-1, 'interventions': review,
                'detail_directory': f'iterations/{path.name}',
                'note': 'Read observed training against the actually selected implementation. No observation is not a measured failure; subset metrics alone do not establish causality.'})
        counts = Counter()
        for env in summary.get('environments', []):
            counts.update(env.get('group_outcomes', {}))
        if summary:
            lines += ['', f"Last training: {summary.get('total_groups', '—')} groups / {summary.get('total_episodes', '—')} episodes; "
                      f"varying reward {counts['mixed']}, all-one {counts['all_success']}, all-zero {counts['all_failure']}, "
                      f"constant-partial {counts['constant_partial']}, incomplete/error {counts['aborted_or_incomplete']}.",
                      f'Per-environment details: `iterations/{path.name}/training_summary.' + ('md' if (path / 'training_summary.md').exists() else 'json') + '`.']
            if summary.get('unobserved_tasks'):
                lines.append(f"Unobserved Tasks: {len(summary['unobserved_tasks'])}; investigate the training summary before attributing an effect.")
        if selection:
            lines += ['', '## Previous plan execution', '',
                      f"Target {selection.get('target', '—')} Tasks; candidate allocations {selection['planned']} "
                      f"(including refills when present); selected {selection['selected']} from {selection.get('ready_environments', '—')} ready environments."]
            differences = [r for r in selection.get('per_environment', []) if r['planned'] != r['actual']]
            lines += [f"- {r['environment']}: {r['planned']} → {r['actual']} Tasks ({r['state']})." for r in differences]
            if not differences:
                lines.append('All planned Task allocations were selected; RL observations are summarized above.')
        if linked:
            lines += ['', 'Review `previous_review.json` for prior expectations, actual selections/changes and matching RL observations. Open its detail directory only when needed.']
        else:
            lines += ['', f'Original plans, changes, Task selection, RL summaries and outcomes: `iterations/{path.name}/`.']
    else:
        lines += ['', 'No completed RL intervention exists yet. Initial environment difficulty and transfer are hypotheses.']
    if state.get('issues'):
        lines += ['', '## Current issues', '', *['- ' + str(issue) for issue in state['issues']]]
    lines += ['', '## Read next', '',
              '- `experience.md`: reusable conditional lessons; revise, merge or remove stale conclusions.',
              *([f'- `analysis/{analysis_name}/report.md`: latest task/environment/failure patterns; use concrete cases to verify important claims.']
                if components['merge_analysis'] else ['- No automatic analysis report is supplied; the complete public cases below remain available.']),
              f'- `evaluation/{checkpoint}/index.json`: current dev case index; query/filter it, then read selected complete cases.',
              '- `history.json`: older outcomes, available plans and checkpoint indexes when a historical comparison is needed.',
              '', 'Only fixed dev feedback is available here. Reasoning text, private evaluator materials and sealed tests are not planning evidence.', '']
    if not all(components.values()):
        lines += ['## Available research components', '', json.dumps(components, sort_keys=True), '',
                  'Optional generated views are listed above only when available. Their absence is not a missing-result error. '
                  'Original records remain available for your own inspection, comparison and reasoning.']
    if not components['merge_analysis']:
        lines += ['There is no supplied merge-domain vocabulary. Use concrete domain names grounded in the public cases; '
                  'the same Task IDs and public evidence references remain valid.']
    if native(run.root):
        lines += ['Construction is autonomous native authoring with ordinary self-debugging. '
                  'There is no framework Probe, Reviewer, semantic admission or refill. '
                  'The actual mechanically valid delivery trains (minimum one); see guide.md for the interface.']
    elif not components['iterative_refine']:
        lines += ['Construction is one wave: one submitted candidate per selected environment, one independent acceptance, '
                  'no within-iteration repair/refill or second distribution decision. All accepted Tasks train (minimum one); '
                  'rejected work is recorded for the next outer iteration, not repaired before this training pass.']
    (root / 'current.md').write_text('\n'.join(lines))
