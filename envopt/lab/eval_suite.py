"""A fixed set of native evaluations of ONE checkpoint, with independent recovery.

Adapters own scoring. This layer only namespaces feedback and retains completed
targets/repeats. It never averages different benchmarks or starts training.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import yaml

PROTOCOL = 'eval_suite_v1'


def is_suite(cfg):
    return cfg.get('protocol') == PROTOCOL


def names(cfg):
    return list(cfg['targets']) if is_suite(cfg) else [cfg['benchmark']]


def semantic_config(cfg):
    """Serving paths are local; their contents are separately frozen/checked."""
    return {k: ({name: semantic_config(child) for name, child in value.items()}
                if k == 'targets' else value)
            for k, value in cfg.items() if k != 'serving_config'}


def selection(cfg):
    if not is_suite(cfg):
        return cfg.get(cfg['benchmark'], {}).get('task_ids_by_domain', cfg['task_ids_by_domain'])
    return {f'{name}/{domain}': ids for name, child in cfg['targets'].items()
            for domain, ids in selection(child).items()}


def expected_pairs(cfg):
    if is_suite(cfg):
        return {(f'{name}/{case}', repeat) for name, child in cfg['targets'].items()
                for case, repeat in expected_pairs(child)}
    return {(f'{domain}:{case}', repeat) for domain, ids in selection(cfg).items()
            for case in ids for repeat in range(cfg['num_repeats'])}


def compose(targets):
    from .benchmarks import get_adapter
    if len(targets) < 2:
        raise ValueError('A joint evaluation needs at least two distinct benchmarks')
    canonical = set()
    for name, cfg in targets.items():
        adapter = get_adapter(name).name
        if adapter in canonical:
            raise ValueError('Aliases of the same benchmark cannot be separate joint targets')
        canonical.add(adapter)
        if (cfg.get('benchmark') != adapter
                or cfg.get('split') != 'dev' or is_suite(cfg)):
            raise ValueError('Each target must be one canonical, frozen Dev evaluation')
        if type(cfg.get('num_repeats')) is not int or cfg['num_repeats'] < 1 or not selection(cfg):
            raise ValueError('Targets need fixed nonempty cases and positive repeat counts')
        if any(not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) for ids in selection(cfg).values()):
            raise ValueError('Each target subset needs nonempty, unique fixed case IDs')
    cfg = {'protocol': PROTOCOL, 'benchmark': '_'.join(targets), 'split': 'dev',
           'targets': deepcopy(targets)}
    cfg['task_ids_by_domain'] = selection(cfg)
    return cfg


def resolve_serving(root, config, *, create):
    """Resolve frozen serving settings for single-target and joint profiles alike."""
    root = Path(root)
    cfg = config['eval']
    entries = ((name, child, config['target_serving'][name]) for name, child in cfg['targets'].items()) if is_suite(cfg) else [(None, cfg, config['serving'])]
    for name, child, saved in entries:
        path = root / '.service' / (f'eval_serving_{name}.yaml' if name else 'eval_serving.yaml')
        if not path.exists() and create:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix('.tmp')
            temp.write_text(yaml.safe_dump(saved, sort_keys=False))
            temp.replace(path)
        if not path.is_file() or yaml.safe_load(path.read_text()) != saved:
            raise ValueError(f'Frozen serving settings are missing or inconsistent: {path.name}')
        child['serving_config'] = str(path)
    return cfg


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temp.replace(path)


def validate_target(directory, cfg):
    """Validate exact case/repeat coverage and metrics from native repeat outputs."""
    from .evaluation import _read_completed_repeat, _aggregate_metrics
    directory = Path(directory)
    name = cfg['benchmark']
    count = cfg['num_repeats']
    outputs = [_read_completed_repeat(name, directory / f'repeat_{i:03d}', cfg)
               for i in range(count)] if count > 1 else [_read_completed_repeat(name, directory, cfg)]
    expected = {key: stat['mean'] for key, stat in _aggregate_metrics([o['metrics'] for o in outputs]).items()}
    result, rows = _read(directory / 'eval_results.json'), _read(directory / 'eval_cases.json')
    actual = Counter((row['case_id'], row.get('repeat_index') if count > 1 else 0) for row in rows)
    if actual != Counter({pair: 1 for pair in expected_pairs(cfg)}) or result.get('metrics') != expected:
        raise ValueError(f'{name}: incomplete fixed evaluation or inconsistent aggregate metrics')
    for row in rows:
        if {'tau2_bench': 'tau2'}.get(row.get('benchmark'), row.get('benchmark')) != {'tau2_bench': 'tau2'}.get(name, name):
            raise ValueError('Evaluation row belongs to another benchmark')
    return result, rows


def aggregate(cfg, sources):
    """Project namespaced feedback; native files and native metrics stay intact."""
    if set(sources) != set(cfg['targets']):
        raise ValueError('All selected targets must complete before feedback is published')
    metrics, stats, cases, summaries = {}, {}, [], {}
    for name, child in cfg['targets'].items():
        result, rows = validate_target(sources[name], child)
        metrics.update({f'{name}/{key}': value for key, value in result['metrics'].items()})
        stats.update({f'{name}/{key}': value for key, value in result.get('metric_stats', {}).items()})
        summaries[name] = {'metrics': result['metrics'], 'totals': result.get('totals', {}),
                           'source': str(sources[name])}
        for raw in rows:
            row = deepcopy(raw)
            row.update(case_id=f"{name}/{raw['case_id']}", category=f"{name}/{raw['category']}",
                       record_id=f"{name}/{raw.get('record_id') or raw['case_id']}",
                       repeat_index=raw.get('repeat_index') if child['num_repeats'] > 1 else 0)
            cases.append(row)
    if Counter((r['case_id'], r['repeat_index']) for r in cases) != Counter({pair: 1 for pair in expected_pairs(cfg)}):
        raise ValueError('Joint feedback has ambiguous or missing cases')
    return {'protocol': PROTOCOL, 'metrics': metrics, 'metric_stats': stats,
            'targets': summaries, 'totals': {'attempts': len(cases)}}, cases


def _binding(checkpoint, cfg):
    return {'checkpoint': str(checkpoint), 'config': semantic_config(cfg),
            'serving': {name: yaml.safe_load(Path(child['serving_config']).read_text())
                        for name, child in cfg['targets'].items()}}


def completed_sources(directory, cfg):
    """Never discard a contradictory complete-looking result and resample it."""
    sources = {}
    for name, child in cfg['targets'].items():
        path = Path(directory) / 'targets' / name / 'eval'
        if (path / 'eval_results.json').is_file():
            validate_target(path, child)
            sources[name] = path
    return sources


def run(checkpoint, directory, cfg):
    """Resume only missing targets/repeats in-place."""
    from . import service
    from .evaluation import run_eval_phase, _read_completed_repeat, _run_repeated_eval
    directory = Path(directory)
    binding = _binding(checkpoint, cfg)
    marker = directory / 'suite.json'
    if marker.exists():
        if _read(marker) != binding:
            raise ValueError('Cannot reuse evaluations from another checkpoint or protocol')
    elif directory.exists() and any(directory.iterdir()):
        raise ValueError('Unbound evaluation artifacts cannot be resumed')
    else:
        _write(marker, binding)
    sources = completed_sources(directory, cfg)
    for name, child in cfg['targets'].items():
        if name in sources:
            continue
        work = directory / 'targets' / name
        retained = []
        for index in range(child['num_repeats'] if child['num_repeats'] > 1 else 0):
            repeat = work / 'eval' / f'repeat_{index:03d}'
            if (repeat / 'eval_results.json').exists():
                _read_completed_repeat(child['benchmark'], repeat, child)
                retained.append(index)
        _write(directory / 'progress.json', {'state': 'evaluating', 'target': name,
               'completed_targets': list(sources), 'retained_repeats': retained})
        failure = work / 'eval/eval_infra_failure.json'
        if failure.exists():
            import time
            failure.rename(failure.with_name(f'eval_infra_failure_{time.time_ns()}.json'))
        if len(retained) == child['num_repeats']:
            _run_repeated_eval(child['benchmark'], Path(checkpoint), work / 'eval', child,
                               child['num_repeats'], completed_repeats=tuple(retained))
        else:
            with service._benchmark_environment(name):
                service._preflight(name)
                run_eval_phase(Path(checkpoint), work, child, benchmark=child['benchmark'],
                               completed_repeats=tuple(retained))
        validate_target(work / 'eval', child)
        sources[name] = work / 'eval'
    result, cases = aggregate(cfg, sources)
    _write(directory / 'eval/eval_cases.json', cases)
    _write(directory / 'eval/eval_results.json', result)
    _write(directory / 'progress.json', {'state': 'done', 'completed_targets': list(sources)})
    return {'metrics': result['metrics'], 'eval_results': result}


def validate(directory, checkpoint, cfg):
    directory = Path(directory)
    if _read(directory / 'suite.json') != _binding(checkpoint, cfg):
        raise ValueError('Evaluation suite checkpoint/protocol binding changed')
    result, cases = aggregate(cfg, completed_sources(directory, cfg))
    if _read(directory / 'eval/eval_results.json') != result or _read(directory / 'eval/eval_cases.json') != cases:
        raise ValueError('Joint feedback differs from its native benchmark evidence')
    return result
