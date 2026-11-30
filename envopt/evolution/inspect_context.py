"""Read-only browsing of published dev evidence; no model calls or private evaluator access."""
import argparse
from pathlib import Path
import json
import math
import tarfile
from collections import Counter
import re
import statistics


class Context:
    def __init__(self, root):
        self.root = Path(root).resolve() / 'evolve_context'

    def read(self, relative):
        path = self.root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(self.root):
            raise ValueError('Only ordinary published-context files may be read')
        return json.loads(path.read_text())

    def checkpoint(self, name):
        history = self.read('history.json')
        if name not in history['eval_checkpoints']:
            raise ValueError('Choose a published dev checkpoint from history')
        index = self.read(f'evaluation/{name}/index.json')
        if index.get('split') != 'dev':
            raise ValueError('Only fixed dev evidence is available')
        return index

    def sources(self, checkpoint, identity, outcome, offset, limit):
        index = self.checkpoint(checkpoint)
        report = self.read(f'analysis/{checkpoint}/merge_report.json')
        mapping = self.read(f'analysis/{checkpoint}/sources.json')
        membership = mapping['items'][identity]
        by_id = {r['id']: r for r in index['cases']}
        if not set(membership['trajectory_ids']) <= by_id.keys():
            raise ValueError('A summary references an unpublished case')
        rows = [by_id[key] for key in membership['trajectory_ids']]
        if outcome != 'any':
            rows = [r for r in rows if r['passed'] is (outcome == 'success')]
        item = next(item for d in report['domains'] for kind in ('environment', 'task_behavior', 'failure_behavior')
                    for item in d[kind] if item['id'] == identity)
        return {'checkpoint': checkpoint, 'summary': item, 'domain': membership['domain'], 'kind': membership['kind'],
                'total_matching': len(rows), 'offset': offset, 'has_more': offset+limit < len(rows),
                'cases': [{k: r[k] for k in ('id', 'category', 'passed', 'reward', 'request_preview')} for r in rows[offset:offset+limit]]}

    def case(self, checkpoint, identity, start=None, count=None, no_tools=False):
        index = self.checkpoint(checkpoint)
        row = next((r for r in index['cases'] if r['id'] == identity), None)
        if row is None:
            raise ValueError('Unknown trajectory ID in this checkpoint')
        result = self.read(f"evaluation/{checkpoint}/{row['path']}")
        if result['id'] != identity:
            raise ValueError('Case index and trajectory disagree')
        result['case_reference'] = {'checkpoint': checkpoint, 'id': identity, 'case_id': row['case_id']}
        if no_tools:
            result.pop('tools', None)
            result['tools_omitted_for_reading'] = True
        if start is not None or count is not None:
            start = start or 0; end = start+count if count is not None else len(result['messages'])
            result['reading_page'] = {'start': start, 'end': min(end, len(result['messages'])),
                                      'total_messages': len(result['messages']), 'has_more': end < len(result['messages'])}
            result['messages'] = result['messages'][start:end]
        return result

    def history(self, identity=None):
        history = self.read('history.json')
        if identity is None:
            return history
        rows = []
        for checkpoint in history['eval_checkpoints']:
            row = next((r for r in self.checkpoint(checkpoint)['cases'] if r['id'] == identity), None)
            if row:
                rows.append({'checkpoint': checkpoint, **{k: row[k] for k in ('passed', 'reward', 'messages')}})
        return {'trajectory_id': identity, 'checkpoints': rows}

    def training(self, iteration):
        if type(iteration) is not int or iteration < 0:
            raise ValueError('Use a nonnegative training iteration')
        value = self.read(f'training/{iteration:03d}/index.json')
        if value.get('format') != 'envopt.rl_group_index.v1' or value['iteration'] != iteration:
            raise ValueError('Invalid published RL index')
        return value

    def probes(self, iteration, environment=None, pass_index=None, offset=0, limit=20):
        if iteration < 0 or (pass_index is not None and pass_index < 0):
            raise ValueError('Probe iteration/pass must be nonnegative')
        index = self.read(f'iterations/{iteration:03d}/probe_index.json')
        if index.get('format') != 'envopt.probe_index.v1' or index.get('iteration') != iteration:
            raise ValueError('Invalid published probe index')
        rows = [r for r in index['candidates'] if (environment is None or r['environment'] == environment)
                and (pass_index is None or r['construction_pass'] == pass_index)]
        if pass_index is None:
            rows = list({r['environment']: r for r in rows}.values())
        result = []
        for row in rows[offset:offset+limit]:
            latest = row['probes'][-1] if row['probes'] else {}
            measured = latest.get('summary', {})
            result.append({**{k: row[k] for k in ('environment', 'construction_pass', 'state', 'selected_tasks')},
                'valid': measured.get('valid'), 'errors': measured.get('errors'),
                'rewards': dict(Counter(map(str, measured.get('rewards', [])))),
                'terminations': measured.get('terminations', {}),
                'probe_ids': [p['id'] for p in row['probes']],
                'review_issues': len(row.get('review', {}).get('issues', [])),
                'error': str(row.get('error') or '')[:300] or None})
        return {'iteration': iteration, 'total_matching': len(rows), 'offset': offset,
                'has_more': offset+limit < len(rows), 'candidates': result, 'note': index['note']}

    def probe(self, iteration, identity, episode=None, start=None, count=None):
        if iteration < 0 or (episode is not None and episode < 0):
            raise ValueError('Probe iteration/episode must be nonnegative')
        index = self.read(f'iterations/{iteration:03d}/probe_index.json')
        match = next((p for r in index['candidates'] for p in r['probes'] if p['id'] == identity), None)
        if match is None:
            raise ValueError('Unknown probe ID; select one from probe-list')
        result = self.read(match['path'])
        if result.get('id') != identity or result.get('environment') != match['environment_version'] or result.get('task_id') != match['task_id']:
            raise ValueError('Probe index and evidence disagree')
        trajectories = result.pop('trajectories', [])
        if episode is None:
            result['episodes'] = [{'index': i, **{k: r.get(k) for k in ('reward', 'passed', 'termination', 'error')}}
                                  for i, r in enumerate(trajectories)]
        else:
            if episode >= len(trajectories):
                raise ValueError('Episode index is outside this recorded probe')
            row = trajectories[episode]
            messages = row.get('messages', [])
            if start is not None or count is not None:
                start = start or 0; end = start+count if count is not None else len(messages)
                row['reading_page'] = {'start': start, 'total_messages': len(messages), 'has_more': end < len(messages)}
                row['messages'] = messages[start:end]
            result['episode'] = row
        return result

    def coverage(self, capability=None, environment=None):
        value = self.read('coverage_execution.json')
        return {**value, 'rows': [r for r in value['rows']
            if (capability is None or r['capability'] == capability)
            and (environment is None or r['environment'] == environment)]}

    def artifact(self, relative):
        path = self.root.parent / relative
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.parent / 'training'):
            raise ValueError('Only this experiment\'s mounted training artifacts may be read')
        return path

    def rl_groups(self, iteration, environment=None, outcome=None, offset=0, limit=8):
        index = self.training(iteration)
        groups = [g for g in index['groups'] if (environment is None or g['environment'] == environment)
                  and (outcome is None or g['outcome'] == outcome)]
        result = []
        for group in groups[offset:offset+limit]:
            result.append({**{k: group[k] for k in ('id', 'task_id', 'environment', 'outcome', 'rewards')},
                           **{k: group[k] for k in ('environment_version', 'parameters', 'capabilities', 'construction_pass') if k in group},
                           'episodes': [{k: e[k] for k in ('id', 'reward', 'passed', 'error', 'termination') if k in e}
                                        for e in group['episodes']]})
        return {'iteration': iteration, 'total_matching': len(groups), 'offset': offset,
                'has_more': offset+limit < len(groups), 'groups': result, 'note': index['note']}

    def rl_episode(self, iteration, identity, author_details=False, start=None, count=None):
        index = self.training(iteration)
        match = next(((g, e) for g in index['groups'] for e in g['episodes'] if e['id'] == identity), None)
        if match is None:
            raise ValueError('Unknown episode ID; select one from rl-groups')
        group, episode = match
        path = self.artifact(index['archives'][episode['archive']])
        record = None
        with tarfile.open(path, mode='r|*') as archive:
            for member in archive:
                if member.name == episode['member']:
                    if not member.isfile():
                        raise ValueError('Episode archive member is not an ordinary file')
                    record = json.load(archive.extractfile(member))
                    break
        if record is None or record['session_id'] != episode['session'] or record['task_id'] != group['task_id']:
            raise ValueError('Recorded episode does not match its index')
        messages = [{k: m[k] for k in ('role', 'content', 'tool_calls', 'tool_call_id', 'name') if m.get(k) is not None}
                    for m in record.get('messages', [])]
        result = {'iteration': iteration, 'episode': identity, 'task_id': group['task_id'], 'environment': group['environment'],
                  **{k: record.get(k) for k in ('reward', 'passed', 'termination', 'error', 'tools', 'parameters')},
                  'messages': messages, 'sampling_update_range': index['sampling_update_range']}
        result['error'] = record.get('error') or record.get('abort_reason')
        result['cost'] = {'policy_tokens': (record.get('token_capture') or {}).get('captured_tokens'),
                          'execution_seconds': (record.get('execution_timing') or {}).get('execution_seconds')}
        if type(result['reward']) not in (int, float) or not math.isfinite(result['reward']):
            result['reward'] = None
        if start is not None or count is not None:
            start = start or 0; end = start+count if count is not None else len(messages)
            result['reading_page'] = {'start': start, 'end': min(end, len(messages)), 'total_messages': len(messages), 'has_more': end < len(messages)}
            result['messages'] = messages[start:end]
        if author_details:
            spec = None
            with self.artifact(index['task_file']).open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line); value = row['spec']
                    if (value.get('id') or value.get('task', {}).get('id')) == group['task_id']:
                        spec = value; break
            if spec is None:
                raise ValueError('Episode task is absent from the recorded training data')
            result['author_details'] = {'visibility': 'Synthetic task author information; do not assume the policy knew private state or user actions.',
                'request': spec.get('request', spec.get('task', {}).get('goal')),
                'payload': spec.get('payload', spec.get('task', {}).get('data')),
                **{k: record.get(k) for k in ('final_state', 'scoring', 'calls', 'user_messages')}}
        return result

    def rl_strata(self, iteration, environment, field, offset=0, limit=8):
        """Group actual synthetic Task values, not a sampler's list of options."""
        keys = field.split('.')
        if keys[0] not in ('payload', 'sampling') or any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', k) for k in keys):
            raise ValueError('Choose one scalar Task field, e.g. payload.request_mode; inspect rl-episode --author-details first')
        index = self.training(iteration)
        groups = [g for g in index['groups'] if g['environment'] == environment]
        wanted = {g['task_id'] for g in groups}
        tasks = {}
        with self.artifact(index['task_file']).open() as stream:
            for line in stream:
                if line.strip():
                    spec = json.loads(line)['spec']
                    if spec.get('id') in wanted:
                        tasks[spec['id']] = spec
        if set(tasks) != wanted:
            raise ValueError('RL groups and recorded Task file disagree')
        strata = {}
        for group in groups:
            value, present = tasks[group['task_id']], True
            for key in keys:
                if not isinstance(value, dict) or key not in value:
                    value, present = None, False
                    break
                value = value[key]
            if isinstance(value, (list, dict)) or len(json.dumps(value)) > 200:
                raise ValueError('Choose a short scalar realized branch, not a list of sampler options or task content')
            label = json.dumps([present, value], sort_keys=True)
            row = strata.setdefault(label, {'value': value, 'present': present, 'groups': [], 'rewards': [], 'versions': set()})
            row['groups'].append(group)
            row['rewards'].extend(e['reward'] for e in group['episodes'] if not e['error'] and type(e['reward']) in (int, float) and math.isfinite(e['reward']))
            row['versions'].add(json.dumps(group.get('environment_version'), sort_keys=True))
        result = []
        for _, row in sorted(strata.items()):
            counts = Counter(g['outcome'] for g in row['groups'])
            result.append({'value': row['value'], 'present': row['present'], 'task_groups': len(row['groups']),
                'valid_episodes': len(row['rewards']), 'mean_reward': statistics.mean(row['rewards']) if row['rewards'] else None,
                'group_outcomes': dict(counts), 'versions': len(row['versions']),
                'example_episodes': [g['episodes'][0]['id'] for g in row['groups'][:2] if g['episodes']]})
        return {'iteration': iteration, 'environment': environment, 'field': field, 'total_strata': len(result),
                'offset': offset, 'has_more': offset+limit < len(result), 'strata': result[offset:offset+limit],
                'note': 'Observed online groups, not fixed-checkpoint mastery. Missing fields stay explicit; inspect version changes and cited episodes before attributing progress.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    sub = p.add_subparsers(dest='command', required=True)
    source = sub.add_parser('sources')
    source.add_argument('--checkpoint', required=True); source.add_argument('--item', required=True)
    source.add_argument('--outcome', choices=('any', 'success', 'failure'), default='any')
    source.add_argument('--offset', type=int, default=0); source.add_argument('--limit', type=int, default=8)
    case = sub.add_parser('case')
    case.add_argument('--checkpoint', required=True); case.add_argument('--id', required=True)
    case.add_argument('--start', type=int); case.add_argument('--count', type=int)
    case.add_argument('--no-tools', action='store_true')
    hist = sub.add_parser('history'); hist.add_argument('--id')
    pool = sub.add_parser('pool'); pool.add_argument('--environment')
    coverage = sub.add_parser('coverage'); coverage.add_argument('--capability'); coverage.add_argument('--environment')
    probes = sub.add_parser('probe-list')
    probes.add_argument('--iteration', type=int, required=True); probes.add_argument('--environment')
    probes.add_argument('--pass-index', type=int); probes.add_argument('--offset', type=int, default=0)
    probes.add_argument('--limit', type=int, default=20)
    probe = sub.add_parser('probe')
    probe.add_argument('--iteration', type=int, required=True); probe.add_argument('--id', required=True)
    probe.add_argument('--episode', type=int); probe.add_argument('--start', type=int); probe.add_argument('--count', type=int)
    groups = sub.add_parser('rl-groups')
    groups.add_argument('--iteration', type=int, required=True); groups.add_argument('--environment')
    groups.add_argument('--outcome', choices=('mixed', 'all_success', 'all_failure', 'constant_partial', 'aborted_or_incomplete'))
    groups.add_argument('--offset', type=int, default=0); groups.add_argument('--limit', type=int, default=8)
    strata = sub.add_parser('rl-strata')
    strata.add_argument('--iteration', type=int, required=True); strata.add_argument('--environment', required=True)
    strata.add_argument('--field', required=True)
    strata.add_argument('--offset', type=int, default=0); strata.add_argument('--limit', type=int, default=8)
    episode = sub.add_parser('rl-episode')
    episode.add_argument('--iteration', type=int, required=True); episode.add_argument('--id', required=True)
    episode.add_argument('--author-details', action='store_true')
    episode.add_argument('--start', type=int); episode.add_argument('--count', type=int)
    a = p.parse_args(); c = Context(a.root)
    for key in ('offset', 'start'):
        if getattr(a, key, None) is not None and getattr(a, key) < 0:
            p.error('Offsets must be nonnegative')
    for key in ('limit', 'count'):
        if getattr(a, key, None) is not None and getattr(a, key) < 1:
            p.error('Counts must be positive')
    if a.command == 'sources':
        result = c.sources(a.checkpoint, a.item, a.outcome, a.offset, a.limit)
    elif a.command == 'case':
        result = c.case(a.checkpoint, a.id, a.start, a.count, a.no_tools)
    elif a.command == 'history':
        result = c.history(a.id)
    elif a.command == 'rl-groups':
        result = c.rl_groups(a.iteration, a.environment, a.outcome, a.offset, a.limit)
    elif a.command == 'rl-episode':
        result = c.rl_episode(a.iteration, a.id, a.author_details, a.start, a.count)
    elif a.command == 'rl-strata':
        result = c.rl_strata(a.iteration, a.environment, a.field, a.offset, a.limit)
    elif a.command == 'coverage':
        result = c.coverage(a.capability, a.environment)
    elif a.command == 'probe-list':
        result = c.probes(a.iteration, a.environment, a.pass_index, a.offset, a.limit)
    elif a.command == 'probe':
        result = c.probe(a.iteration, a.id, a.episode, a.start, a.count)
    else:
        result = c.read('pool_summary.json')
        if a.environment:
            result['environments'] = [r for r in result['environments'] if r['environment'] == a.environment]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
