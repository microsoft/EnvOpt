"""Read-only checkpoint inheritance for explicitly authorized independent runs.

Historical jobs retain their original identities and checkpoint receipts. Only
their local evidence paths are projected into the child; no parent is written.
"""
import hashlib
import json
from pathlib import Path
import re


def _read(path):
    return json.loads(path.read_text())


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inherited_job(root, identity):
    """Resolve only an operator-enrolled, committed job at/before the fork."""
    root = Path(root).resolve()
    marker = root / '.service/continuation_lineage.json'
    if not marker.is_file():
        return None
    record = _read(marker)
    jobs = record.get('jobs', {})
    if identity not in jobs:
        return None
    from .workspace import RUNS
    runs = RUNS.resolve()
    parent = Path(record.get('parent_run', '')).resolve()
    if (marker.is_symlink() or record.get('protocol') != 'independent_continuation_v1'
            or record.get('run') != str(root) or not record.get('authorization')
            or root.parent != runs or parent.parent != runs or parent == root
            or parent.is_symlink() or root.is_symlink()
            or not re.fullmatch('[a-f0-9]{12}', identity)
            or type(record.get('parent_completed_iterations')) is not int
            or len(jobs) != record['parent_completed_iterations']):
        raise ValueError('Invalid independent continuation enrollment')
    count = record['parent_completed_iterations']
    if (count < 1 or {entry.get('iteration') for entry in jobs.values()} != set(range(count))
            or jobs.get(record.get('parent_job'), {}).get('iteration') != count - 1):
        raise ValueError('Continuation must enumerate exactly the completed parent prefix')
    profile = root / '.service/experiment_config.json'
    if (_sha(profile) != record['profile_sha256']
            or _sha(parent / '.service/experiment_config.json') != record['profile_sha256']):
        raise ValueError('Continuation must preserve the parent scientific profile')
    entry = jobs[identity]
    index = entry.get('iteration')
    if type(index) is not int or not 0 <= index < record['parent_completed_iterations']:
        raise ValueError('Inherited job is outside the authorized boundary')
    source = parent / '.service/jobs' / (identity + '.json')
    local = root / '.service/jobs' / (identity + '.json')
    commit = parent / '.service/iteration_commits' / f'{index:03d}.json'
    boundary = parent / '.service/boundaries' / f"{record['parent_completed_iterations']:03d}/boundary.json"
    for path, digest in [(source, entry['source_job_sha256']),
                         (local, entry['local_job_sha256']),
                         (commit, entry['parent_commit_sha256']),
                         (root / '.service/iteration_commits' / f'{index:03d}.json',
                          entry['parent_commit_sha256']),
                         (boundary, record['boundary_sha256'])]:
        if path.is_symlink() or _sha(path) != digest:
            raise ValueError('Inherited job/boundary provenance changed')
    original, projected = _read(source), _read(local)
    saved_boundary = _read(boundary)
    if (_read(commit).get('job') != identity or original.get('run') != str(parent)
            or original.get('state') != 'done' or not original.get('training_completed')
            or saved_boundary['evolution']['completed'] != record['parent_completed_iterations']
            or saved_boundary['evolution']['last_job'] != record['parent_job']):
        raise ValueError('Checkpoint inheritance requires a completed parent chain')
    expected = dict(original)
    for key in ('data', 'out', 'traces'):
        if original.get(key):
            relative = Path(original[key]).relative_to(parent)
            expected[key] = str(root / relative)
    if projected != expected:
        raise ValueError('Continuation changed historical job fields beyond evidence paths')
    evidence = entry.get('evidence_sha256', {})
    required = {str(Path(projected['data']).relative_to(root)),
                str((Path(projected['out']) / 'checkpoint_manifest.json').relative_to(root)),
                f'.service/evaluations/{identity}/eval/eval_cases.json',
                f'.service/evaluations/{identity}/eval/eval_results.json'}
    if not required.issubset(evidence):
        raise ValueError('Inherited checkpoint/data/evaluation evidence is incomplete')
    for relative, digest in evidence.items():
        path = root / relative
        if (not path.resolve().is_relative_to(root) or path.is_symlink()
                or _sha(path) != digest):
            raise ValueError('Inherited evidence copy changed')
    from lab.rl.checkpoint_manifest import validate_job
    validate_job(projected)
    return projected


def parent_evaluation_run(run, job):
    """Historical evaluation configs keep their original serving-file paths."""
    if job.get('run') == str(run.root):
        return None
    expected = inherited_job(run.root, job['id'])
    if expected is None or expected != job:
        raise ValueError('Foreign evaluation lacks authorized continuation provenance')
    from .workspace import Run
    return Run(Path(job['run']))
