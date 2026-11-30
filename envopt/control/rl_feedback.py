"""Compact RL summaries and complete addressable group membership."""
from .workspace import write_json


def publish_index(root, ledger, *, iteration, job_id):
    groups = []
    archives = {}
    for i, group in enumerate(ledger['groups']):
        episodes = []
        for j, episode in enumerate(group['source_episodes']):
            archives[episode['archive']] = f"training/{job_id}/{episode['archive']}"
            episodes.append({'id': f'g{i}.e{j}', 'reward': episode['reward'], 'passed': episode['passed'],
                             'error': bool(episode['error']), 'session': episode['session'],
                             'termination': episode.get('termination'),
                             'archive': episode['archive'], 'member': episode['member']})
        groups.append({'id': f'g{i}', 'task_id': group['task_id'], 'environment': group['environment'],
                       'outcome': group['stratum'], 'rewards': group['rewards'], 'episodes': episodes})
    index = {'format': 'envopt.rl_group_index.v1', 'iteration': iteration, 'groups': groups,
             'archives': archives, 'task_file': f'training/{job_id}/tasks.jsonl',
             'sampling_update_range': ledger['sampling_update_range'],
             'policy_initialization': ledger['policy_initialization'],
             'unobserved_tasks': ledger['unobserved_tasks'],
             'note': 'All recorded groups are addressable. Rewards were measured online during training, not by re-evaluating the final checkpoint.'}
    write_json(root / 'evolve_context/training' / f'{iteration:03d}' / 'index.json', index)
    return index


def compact_environment(value):
    counts = value['group_outcomes']
    complete = sum(counts.get(k, 0) for k in ('mixed', 'all_success', 'all_failure', 'constant_partial'))
    result = {'environment': value['environment'], 'mean_reward': value['mean_reward'],
              'mixed_groups': counts.get('mixed', 0), 'complete_groups': complete,
              'group_outcomes': {k: counts.get(k, 0) for k in ('mixed', 'all_success', 'all_failure', 'constant_partial')}}
    for key in ('mean_policy_tokens', 'p90_execution_seconds'):
        if value.get(key) is not None:
            result[key] = value[key]
    if counts.get('aborted_or_incomplete'):
        result['group_outcomes']['aborted_or_incomplete'] = counts['aborted_or_incomplete']
    if value.get('time_budget_episodes'):
        result['time_budget_episodes'] = value['time_budget_episodes']
    return result


def markdown(summary, iteration):
    lines = ['# Online RL reward summary', '',
             '| Environment | Mean reward | Varying / complete groups | All-one | All-zero | Constant partial |',
             '|---|---:|---:|---:|---:|---:|']
    for e in summary['environments']:
        counts = e['group_outcomes']; mean = '—' if e['mean_reward'] is None else f"{e['mean_reward']:.3f}"
        lines.append(f"| {e['environment']} | {mean} | {e['mixed_groups']}/{e['complete_groups']} | {counts['all_success']} | {counts['all_failure']} | {counts['constant_partial']} |")
    exceptions = [(e['environment'], e['group_outcomes']['aborted_or_incomplete']) for e in summary['environments'] if e['group_outcomes'].get('aborted_or_incomplete')]
    if exceptions:
        lines += ['', 'Incomplete/error groups (not scored as zero): ' + '; '.join(f'{name}: {n}' for name, n in exceptions)]
    if summary.get('unobserved_tasks'):
        lines += ['', f"Unobserved Tasks: {len(summary['unobserved_tasks'])}; inspect the group index for identities."]
    cutoffs = [f"{e['environment']}: {e['time_budget_episodes']}" for e in summary['environments'] if e.get('time_budget_episodes')]
    if cutoffs:
        lines += ['', 'Budget-ended episodes with retained training output: ' + '; '.join(cutoffs) + '.',
                  'Inspect their indexed trajectories to distinguish capability gaps, excessive workload and repetition; a cutoff is not itself an environment bug.']
    slow = sorted((e for e in summary['environments'] if e.get('p90_execution_seconds') is not None),
                  key=lambda e: e['p90_execution_seconds'], reverse=True)[:3]
    if slow:
        lines += ['', 'Largest execution tails: ' + '; '.join(f"{e['environment']} p90 {e['p90_execution_seconds']:.0f}s, "
                    f"mean {e.get('mean_policy_tokens', 0):.0f} policy tokens/episode" for e in slow) + '.',
                  'Inspect those rollouts for unnecessary workload, invalid interactions or policy repetition; cost is not a reason to remove the target decision.']
    lines += ['', f'Inspect any group with `python inspect_context.py rl-groups --iteration {iteration} --environment ENV`.',
              'These are online measurements at the recorded version and update range, not fresh final-checkpoint rewards. Full traces remain in the original archives.', '']
    return '\n'.join(lines)
