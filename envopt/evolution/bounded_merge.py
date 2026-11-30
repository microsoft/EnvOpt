"""Bound merge inputs without capping domains, truncating text or losing sources."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time

from .api import digest, write_json

KINDS = ('environment', 'task_behavior', 'failure_behavior')


def present(reports):
    aliases, presented = {}, []
    for report in reports:
        domains = []
        for domain in report['domains']:
            entry = {'domain': domain['domain']}
            for kind in KINDS:
                entry[kind] = []
                for node in domain[kind]:
                    alias = f'i{len(aliases)}'
                    aliases[alias] = node
                    entry[kind].append({'id': alias, 'text': node['text'],
                                        'n_trajectories': node['n_trajectories']})
            domains.append(entry)
        presented.append({'id': report['id'], 'domains': domains})
    return aliases, presented


def issues(value, aliases, limit, *, require_coverage=True):
    """Collect independent structural, kind and coverage errors in one pass."""
    if not isinstance(value, dict) or set(value) != {'domains'} or not isinstance(value['domains'], list) or not value['domains']:
        return ['Return only a nonempty domains list']
    errors, names, covered = [], set(), set()
    for d, domain in enumerate(value['domains']):
        if not isinstance(domain, dict) or set(domain) != {'domain', *KINDS}:
            errors.append(f'Domain {d} needs a name and exactly the three typed lists')
            continue
        name = domain['domain']
        if not isinstance(name, str) or not name.strip():
            errors.append(f'Domain {d} needs a nonempty name')
        elif name.strip().casefold() in names:
            errors.append(f'Duplicate canonical domain name: {name}')
        else:
            names.add(name.strip().casefold())
        if any(not isinstance(domain[kind], list) for kind in KINDS):
            errors.append(f'Domain {d}: content fields must be lists')
            continue
        if not any(domain[kind] for kind in KINDS):
            errors.append(f'Domain {d} must contain sourced summaries')
        if len(domain['environment']) > limit or len(domain['task_behavior']) + len(domain['failure_behavior']) > limit:
            errors.append(f'Domain {d}: environment <= {limit}; task_behavior + failure_behavior <= {limit}')
        for kind in KINDS:
            for i, item in enumerate(domain[kind]):
                label = f'domain {d}/{kind}/{i}'
                if not isinstance(item, dict):
                    errors.append(f'{label}: expected an object')
                    continue
                if not isinstance(item.get('text'), str) or not item['text'].strip():
                    errors.append(f'{label}: missing summary text')
                refs = item.get('sources')
                if not isinstance(refs, list) or not refs:
                    errors.append(f'{label}: sources must be a nonempty list')
                    continue
                for ref in refs:
                    if not isinstance(ref, str) or ref not in aliases:
                        errors.append(f'{label}: unknown source {ref!r}')
                    else:
                        covered.add(ref)
                        if aliases[ref]['kind'] != kind:
                            errors.append(f'{label}: source {ref} belongs in {aliases[ref]["kind"]}')
    missing = sorted(aliases.keys() - covered)
    if missing and require_coverage:
        errors.append(f'Missing source IDs: {missing}. Retain their meaning and cite them in the original content kinds.')
    return errors


def size(reports):
    aliases, payload = present(reports)
    return len(aliases), len(json.dumps({'reports': payload}, ensure_ascii=False)) + 512


def fits(reports, config):
    count, chars = size(reports)
    return count <= config.max_input_items and chars <= config.max_input_chars


def fragments(report, config):
    """A large child can be sliced structurally; all item identities/text survive."""
    if fits([report], config):
        return [report]
    result, domains = [], OrderedDict()
    def current():
        return {'id': f"{report['id']}_part_{len(result):03d}", 'domains': list(domains.values())}
    for domain in report['domains']:
        for kind in KINDS:
            for item in domain[kind]:
                label = domain['domain']
                entry = domains.setdefault(label, {'domain': label, **{k: [] for k in KINDS}})
                entry[kind].append(item)
                if fits([current()], config):
                    continue
                entry[kind].pop()
                if not any(entry[k] for k in KINDS):
                    domains.pop(label)
                if domains:
                    result.append(current())
                domains = OrderedDict({label: {'domain': label, **{k: [item] if k == kind else [] for k in KINDS}}})
                if not fits([current()], config):
                    raise ValueError('One summary exceeds the merge input budget; preserve it rather than truncate or discard it')
    if domains:
        result.append(current())
    return result


def batches(reports, config):
    groups, group = [], []
    for report in reports:
        for part in fragments(report, config):
            if group and (len(group) >= config.batch_size or not fits([*group, part], config)):
                groups.append(group)
                group = []
            group.append(part)
    if group:
        groups.append(group)
    return groups


def tree(analyzer, analyses):
    """Deterministic bounded levels; completed node calls remain exact-input cached."""
    cfg, directory = analyzer.config, analyzer.directory
    reports = [analyzer.leaf_report(r) for r in sorted(analyses, key=lambda r: r['id'])]
    outcomes = {r['id']: r['passed'] for r in analyses}
    graph = {}
    def remember(report):
        for d in report['domains']:
            for kind in KINDS:
                graph.update({item['id']: item for item in d[kind]})
    for report in reports:
        remember(report)
    started = time.monotonic()
    specs, events, errors = [], [], []
    complete, root = 0, None
    for level in range(32):
        groups = batches(reports, cfg)
        final = len(groups) == 1
        work = [(f'level_{level:02d}_{i:04d}', group) for i, group in enumerate(groups)]
        specs.extend({'id': name, 'level': level, 'children': [r['id'] for r in group],
                      'input_items': size(group)[0], 'input_chars': size(group)[1]} for name, group in work)
        write_json(directory / 'merge/tree.json', {'protocol': 'bounded_merge_v1', 'nodes': specs,
                   'max_input_items': cfg.max_input_items, 'max_input_chars': cfg.max_input_chars})
        outputs = {}
        def progress():
            write_json(directory / 'progress.json', {'stage': 'merge_failed' if errors else 'hierarchical_merge',
                       'level': level, 'nodes_total': len(specs), 'complete': complete, 'failed': len(errors),
                       'seconds': time.monotonic() - started})
        progress()
        limit = cfg.top_limit if final else cfg.leaf_limit if level == 0 else cfg.intermediate_limit
        with ThreadPoolExecutor(max_workers=cfg.merge_concurrency) as pool:
            pending = {pool.submit(analyzer.merge_reports, group, node_id=name, level=level,
                                   limit=limit, outcomes=outcomes): name for name, group in work}
            for future in as_completed(pending):
                name = pending[future]
                try:
                    report = future.result()
                    outputs[name] = report
                    remember(report)
                    complete += 1
                    events.append({'node': name, 'event': 'complete'})
                except Exception as error:
                    failure = {'node': name, 'type': type(error).__name__, 'error': str(error)}
                    errors.append(failure)
                    write_json(directory / 'merge/errors' / f'{name}.json', failure)
                progress()
        if errors:
            break
        reports = [outputs[name] for name, _ in work]
        if final:
            root = reports[0]
            break
    if not root and not errors:
        errors.append({'node': 'tree', 'type': 'ValueError', 'error': 'Merge did not converge within 32 levels; no source was discarded'})
    roots = [item['id'] for d in (root or {}).get('domains', []) for kind in KINDS for item in d[kind]]
    write_json(directory / 'merge/lineage.json', {'state': 'partial' if errors else 'ready',
               'root': root['id'] if root else None, 'roots': roots, 'nodes': list(graph.values()), 'events': events})
    return root, errors
