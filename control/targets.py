"""New-run joint target selection and baseline assembly (operator-only)."""
import json
from pathlib import Path

import yaml

from lab import eval_suite
from .workspace import copy_inputs, write_json


def read_spec(path):
    """YAML: targets: {tau2: {baseline: /path}, bfcl: {baseline: /path}}."""
    from lab.service import _benchmarks
    path = Path(path).resolve()
    spec = yaml.safe_load(path.read_text())
    if not isinstance(spec, dict) or set(spec) != {'targets'} or not isinstance(spec['targets'], dict):
        raise ValueError('Target configuration must contain a targets mapping')
    targets = {}
    for name, value in spec['targets'].items():
        if name not in _benchmarks() or not isinstance(value, dict) or set(value) != {'baseline'}:
            raise ValueError('Each registered target needs exactly one completed Dev baseline path')
        baseline = Path(value['baseline']).expanduser()
        targets[name] = (path.parent / baseline).resolve()
    if len(targets) < 2:
        raise ValueError('Use --benchmark/--baseline for single-target runs')
    return targets


def prepare_baseline(run, targets, model_profile):
    """Reject incompatible baselines before publishing joint feedback."""
    from lab.service import _eval_config
    from lab.models import profile
    from .iteration_state import sha
    checkpoint = profile(model_profile)['model_dir']
    configs, sources, provenance = {}, {}, {}
    root = run.root / '.service/joint_baseline'
    for name, baseline in targets.items():
        protocol = json.loads((baseline / 'protocol.json').read_text())
        status = json.loads((baseline / 'status.json').read_text())
        cfg = _eval_config(name, model_profile=model_profile)
        if (status.get('state') != 'done' or status.get('split') != 'dev'
                or status.get('benchmark') != name
                or (status.get('quality') or {}).get('state') in ('invalid', 'degraded')
                or protocol.get('checkpoint') != checkpoint
                or eval_suite.semantic_config(protocol['config']) != eval_suite.semantic_config(cfg)):
            raise ValueError(f'{name}: need a complete Dev baseline matching the initial model and current protocol')
        source = baseline / 'evaluation/eval'
        eval_suite.validate_target(source, cfg)
        dest = root / 'targets' / name / 'eval'
        for filename in ('eval_cases.json', 'eval_results.json'):
            copy_inputs(source / filename, dest / filename)
            for index in range(cfg['num_repeats'] if cfg['num_repeats'] > 1 else 0):
                rel = Path(f'repeat_{index:03d}') / filename
                copy_inputs(source / rel, dest / rel)
        copy_inputs(baseline / 'protocol.json', dest.parent / 'protocol.json')
        configs[name], sources[name] = cfg, dest
        provenance[name] = {'source': str(baseline), 'cases_sha256': sha(source / 'eval_cases.json'),
                            'protocol_sha256': sha(baseline / 'protocol.json')}
    cfg = eval_suite.compose(configs)
    result, cases = eval_suite.aggregate(cfg, sources)
    write_json(root / 'evaluation/eval/eval_cases.json', cases)
    write_json(root / 'evaluation/eval/eval_results.json', result)
    write_json(root / 'protocol.json', {'config': cfg, 'checkpoint': checkpoint, 'sources': provenance})
    write_json(root / 'status.json', {'state': 'done', 'split': 'dev', 'benchmark': cfg['benchmark']})
    return root
