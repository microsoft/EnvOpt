"""Preserve official scenario boundaries and exclude few-shot scenarios from feedback."""
import hashlib
import json
from pathlib import Path

UPSTREAM_COMMIT = '42b5bcf3cd334fee33f0c37c02070a9f5807add5'
DEMO_TASK_IDS = ['82e2fac_1', '29caf6f_1', 'd0b1f43_1']


def official_ids(root, name):
    path = Path(root) / 'data/datasets' / f'{name}.txt'
    ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate official AppWorld IDs')
    return ids


def make_split(root):
    root = Path(root)
    splits = {s: official_ids(root, s) for s in ('train', 'dev', 'test_normal', 'test_challenge')}
    scenarios = {s: {t.rsplit('_', 1)[0] for t in ids} for s, ids in splits.items()}
    for i, left in enumerate(splits):
        for right in list(splits)[i+1:]:
            if scenarios[left] & scenarios[right]:
                raise ValueError('Official AppWorld scenario splits overlap')
    if not set(DEMO_TASK_IDS) <= set(splits['train']):
        raise ValueError('Official demonstration IDs must belong to train')
    demonstrations = {t.rsplit('_', 1)[0] for t in DEMO_TASK_IDS}
    feedback = [t for t in splits['train'] if t.rsplit('_', 1)[0] not in demonstrations]
    if not feedback:
        raise ValueError('No non-demonstration train scenarios remain')
    train, test = {'train': sorted(feedback)}, {'test_normal': sorted(splits['test_normal'])}
    metadata = {'format': 'envopt.appworld_split.v1', 'upstream_commit': UPSTREAM_COMMIT,
        'official_counts': {s: len(ids) for s, ids in splits.items()},
        'official_scenarios': {s: len(ids) for s, ids in scenarios.items()},
        'demo_task_ids': DEMO_TASK_IDS, 'excluded_train_scenarios': sorted(demonstrations),
        'feedback': 'Official train minus complete few-shot scenarios; called dev by EnvOpt, not official AppWorld dev.',
        'test': 'Official test_normal, sealed from evolution; official dev remains available for operator-only tuning.',
        'dataset_sha256': {s: hashlib.sha256((root / 'data/datasets' / f'{s}.txt').read_bytes()).hexdigest() for s in splits}}
    return train, test, metadata


def verify_selection(root, selection):
    if not isinstance(selection, dict) or not selection:
        raise ValueError('AppWorld requires an explicit nonempty task selection')
    for split, ids in selection.items():
        if split not in ('train', 'dev', 'test_normal', 'test_challenge'):
            raise ValueError('Unknown official AppWorld split')
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)) or not set(ids) <= set(official_ids(root, split)):
            raise ValueError('Invalid AppWorld task IDs')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    train, test, metadata = make_split(args.upstream)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in [('split.json', train), ('test_split.json', test), ('split_meta.json', metadata)]:
        target = args.out / name
        if target.exists() and json.loads(target.read_text()) != value:
            raise ValueError('Refusing to replace a different fixed AppWorld split')
        target.write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps({'feedback_tasks': len(train['train']), 'test_tasks': len(test['test_normal']), **metadata}))
