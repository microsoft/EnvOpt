"""Publish short summary IDs and exact public case memberships, not merge internals."""
from copy import deepcopy

KINDS = {'environment': 'e', 'task_behavior': 't', 'failure_behavior': 'f'}


def project(report, lineage, checkpoint):
    if lineage.get('state') != 'ready':
        raise ValueError('Only complete source lineage can be published')
    result = deepcopy(report)
    nodes = {n['id']: n for n in lineage['nodes']}
    roots = iter(lineage['roots'])
    items = {}
    for d, domain in enumerate(result['domains']):
        for kind, short in KINDS.items():
            for i, item in enumerate(domain[kind]):
                node = nodes[next(roots)]
                if (node['domain'], node['kind'], node['text']) != (domain['domain'], kind, item['text']):
                    raise ValueError('Final summary order/content differs from recorded lineage')
                ids = sorted(set(node['traj_ids']))
                if len(ids) != item['n_trajectories'] or any(node[k] != item[k] for k in ('n_success', 'n_failure')):
                    raise ValueError('Final summary counts differ from actual source membership')
                identity = f'd{d}.{short}{i}'
                item['id'] = identity
                items[identity] = {'domain': domain['domain'], 'kind': kind, 'trajectory_ids': ids}
    if next(roots, None) is not None:
        raise ValueError('Unpublished root summary in source lineage')
    index = {'format': 'envopt.analysis_sources.v1', 'checkpoint': checkpoint, 'items': items,
             'note': 'Unique source trajectories, not the frequency of every clause in a composite summary. Task behaviors include expected behavior, not only demonstrated mastery.'}
    return result, index


def markdown(report):
    coverage = report['coverage']
    lines = ['# Benchmark trajectory analysis', '',
             f"Analyzed {coverage['analyzed']} of {coverage['total']} trajectories; {coverage.get('unavailable', 0)} summaries unavailable.",
             'Short item IDs link to source cases through inspect_context.py sources. Counts are source coverage, not per-clause frequencies.', '']
    if report.get('scope') == 'per_benchmark':
        lines += ['Each benchmark was merged independently. This index concatenates those reports without another semantic merge. Cross-benchmark synthesis belongs to the shared Planner.', '']
        lines += [f"- {name}: {entry['report']}" for name, entry in report.get('benchmarks', {}).items()]
        lines.append('')
    for domain in report['domains']:
        lines += ['## ' + domain['domain'], '', f"Official success {domain['n_success']}; failure {domain['n_failure']}.", '']
        for kind in KINDS:
            lines += ['### ' + kind.replace('_', ' ').title(), '']
            lines += [f"- [{item['id']}] {item['text']} ({item['n_trajectories']} trajectories)" for item in domain[kind]]
            lines.append('')
    return '\n'.join(lines)
