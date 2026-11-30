"""Freeze accepted candidate code without executing it or rebinding Tasks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .workspace import copy_inputs


def digest(bank):
    records = []
    for path in sorted(Path(bank).rglob('*')):
        if path.is_symlink():
            raise ValueError('Frozen environment banks cannot contain symlinks')
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            records.append([path.relative_to(bank).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()])
    return hashlib.sha256(json.dumps(records, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def preserve(run, result):
    """Return the exact accepted rows and persist their content-addressed bank."""
    if result.get('state') != 'ready':
        raise ValueError('Only accepted candidates may be frozen')
    source, tasks = (run.root / result[k] for k in ('source', 'checked_tasks'))
    for path in (source, tasks):
        if path.is_symlink() or not path.resolve().is_relative_to(run.out.resolve()) or not path.is_file():
            raise ValueError('Accepted candidate artifacts must belong to this run')
    if source.name != result['environment'] + '.py':
        raise ValueError('Candidate source does not match its environment')
    if hashlib.sha256(source.read_bytes()).hexdigest() != result['code_sha256']:
        raise ValueError('Accepted candidate code changed')
    bank_digest = digest(source.parent)
    rows = [json.loads(line) for line in tasks.read_text().splitlines() if line]
    if not rows or any(row['id'] != row['spec']['id'] or row['spec']['environment'] != {
            'id': result['environment'], 'sha256': bank_digest} for row in rows):
        raise ValueError('Checked Tasks do not reference their accepted candidate bank')
    versions = run.env / 'versions'
    frozen = versions / bank_digest
    if versions.is_symlink() or frozen.is_symlink():
        raise ValueError('Frozen banks must be ordinary run-owned directories')
    if not frozen.exists():
        copy_inputs(source.parent, frozen)
    if digest(frozen) != bank_digest:
        raise ValueError('Frozen bank differs from the accepted candidate')
    return rows


def content_key(spec):
    """Existing exact same-run dedup policy; not semantic diversity measurement."""
    return hashlib.sha256(json.dumps([spec['environment']['id'], spec['request'], spec['payload']],
                                    sort_keys=True).encode()).hexdigest()
