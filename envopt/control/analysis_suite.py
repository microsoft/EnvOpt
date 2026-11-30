"""Independent benchmark merge trees, one public feedback bundle, no cross-tree LLM merge."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json

from evolution.api import digest, write_json
from evolution.trajectory_analysis import Analyzer, KINDS, analysis_settings


def run_suite(api, output, rows, mappings, config):
    identity = {**analysis_settings(api.config, config), 'sources': digest(rows)}
    marker = output / 'input.json'
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError('Joint analysis inputs/settings changed')
    write_json(marker, identity)
    cache = None
    for path in sorted(output.parent.glob('*/input.json')):
        old = json.loads(path.read_text())
        if (path.parent != output and (path.parent / 'cases').is_dir()
                and all(old.get(k) == identity[k] for k in ('protocol', 'models', 'prompts', 'sources'))):
            cache = path.parent / 'cases'
            break
    groups = {}
    for row, mapping in zip(rows, mappings, strict=True):
        group = groups.setdefault(row['benchmark'], ([], []))
        group[0].append(row)
        group[1].append(mapping)
    results, failures = {}, {}
    def one(name):
        source, mapping = groups[name]
        child = output / 'benchmarks' / name
        return Analyzer(api, child, config=config, case_cache=cache).run(source, mapping)
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        pending = {pool.submit(one, name): name for name in groups}
        for future in as_completed(pending):
            name = pending[future]
            try:
                results[name] = future.result()
            except Exception as error:
                failures[name] = {'type': type(error).__name__, 'error': str(error)}
            write_json(output / 'progress.json', {'stage': 'per_benchmark_merge',
                       'targets': list(groups), 'completed': {k: v['state'] for k, v in results.items()},
                       'errors': failures})
    good = not failures and all(v['state'] in ('ready', 'ready_with_unavailable') for v in results.values())
    unavailable = [r for value in results.values() for r in value['coverage']['unavailable']]
    good = good and len(unavailable) <= config.max_skipped_trajectories
    coverage = {'total_trajectories': len(rows),
                'analyzed_trajectories': sum(v['coverage']['analyzed_trajectories'] for v in results.values()),
                'unavailable': unavailable, 'max_skipped_trajectories': config.max_skipped_trajectories,
                'categories': dict(Counter(r['category'] for r in rows))}
    result = {'state': ('ready_with_unavailable' if unavailable else 'ready') if good else 'partial',
              'scope': 'per_benchmark', 'coverage': coverage, 'targets': {k: v['state'] for k, v in results.items()},
              'errors': failures, 'domains': []}
    write_json(output / 'case_reuse.json', {'source': str(cache) if cache else None,
               'condition': 'Identical model/settings/prompts and whole-checkpoint input hash; every case additionally validates its full row hash.'})
    if not good:
        write_json(output / 'analysis.json', result)
        return result
    domains, nodes, roots, targets, missing = [], [], [], {}, []
    for name in sorted(groups):
        child = output / 'benchmarks' / name
        report = json.loads((child / 'merge_report.json').read_text())
        lineage = json.loads((child / 'merge/lineage.json').read_text())
        if lineage['state'] != 'ready':
            raise ValueError('Cannot publish a partial benchmark merge')
        targets[name] = {'coverage': report['coverage'], 'report': f'benchmarks/{name}/report.md'}
        missing.extend(report['coverage'].get('missing', []))
        for domain in report['domains']:
            domain = deepcopy(domain)
            domain.update(benchmark=name, domain_name=domain['domain'], domain=f"{name} / {domain['domain']}")
            domains.append(domain)
        for node in lineage['nodes']:
            node = deepcopy(node)
            node.update(id=f"{name}:{node['id']}", domain=f"{name} / {node['domain']}",
                        children=[f'{name}:{c}' for c in node.get('children', [])])
            nodes.append(node)
        roots.extend(f'{name}:{r}' for r in lineage['roots'])
    public = {'format': 'envopt.merge_report.v1', 'state': result['state'], 'scope': 'per_benchmark',
              'benchmarks': targets, 'domains': domains,
              'coverage': {'total': len(rows), 'analyzed': coverage['analyzed_trajectories'],
                           'unavailable': len(unavailable), **({'missing': missing} if missing else {})},
              'counting': 'Independent benchmark trees concatenated for navigation, not semantically re-merged. Unique trajectory coverage is not additive across summaries.'}
    result['domains'] = domains
    write_json(output / 'merge/lineage.json', {'state': 'ready', 'scope': 'per_benchmark',
               'roots': roots, 'nodes': nodes, 'target_lineages': {n: f'benchmarks/{n}/merge/lineage.json' for n in groups}})
    write_json(output / 'merge_report.json', public)
    write_json(output / 'analysis.json', result)
    return result
