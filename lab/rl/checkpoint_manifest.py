"""Small checkpoint evidence captured after training."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import shlex

PROTOCOL = 'envopt.checkpoint_manifest.v1'


def read_metadata(checkpoint, optimizer):
    """Runs on the training host; inspect metadata and sizes without transferring weights."""
    import hashlib
    import json
    from pathlib import Path
    hf, training = Path(checkpoint), Path(optimizer)
    payload = (hf / 'model.safetensors.index.json').read_bytes()
    text = payload.decode('utf-8')
    weights = json.loads(text)['weight_map']
    assert weights, 'Empty HF weight map'
    files = {}
    for name in set(weights.values()) | {'config.json'}:
        relative = Path(name)
        assert not relative.is_absolute() and '..' not in relative.parts and relative.parts
        path = hf / relative
        assert path.is_file() and path.stat().st_size > 0, 'Incomplete HF checkpoint'
        files[name] = path.stat().st_size
    latest = (training / 'latest_checkpointed_iteration.txt').read_text().strip()
    assert latest.isdigit(), 'Optimizer checkpoint has no numeric saved iteration'
    iterations = {}
    for directory in training.glob('iter_*'):
        if directory.is_dir():
            sizes = [p.stat().st_size for p in directory.rglob('*') if p.is_file()]
            iterations[directory.name] = {'files': len(sizes), 'bytes': sum(sizes)}
    active = 'iter_' + latest.zfill(7)
    assert iterations.get(active, {}).get('bytes', 0) > 0, 'Latest optimizer checkpoint is empty'
    return {'checkpoint': str(hf), 'training_checkpoint': str(training),
            'index_text': text, 'index_sha256': hashlib.sha256(payload).hexdigest(),
            'hf_files': files, 'optimizer_latest': latest, 'optimizer_iterations': iterations}


def capture(pod, checkpoint, optimizer, output, *, run_tag, task_sha256, python, remote):
    script = ('import json\n' + inspect.getsource(read_metadata)
              + '\nprint(json.dumps(read_metadata(' + repr(str(checkpoint)) + ', '
              + repr(str(optimizer)) + ')))\n')
    result = remote.remote_run(pod, shlex.join([python, '-c', script]),
                               check=True, timeout=300, retries=1)
    record = json.loads(result.stdout)
    record.update(protocol=PROTOCOL, run_tag=run_tag, task_sha256=task_sha256, pod=pod)
    _validate(record, checkpoint=str(checkpoint), optimizer=str(optimizer),
              run_tag=run_tag, task_sha256=task_sha256)
    path = Path(output) / 'checkpoint_manifest.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)
    return record


def _validate(record, *, checkpoint, optimizer, run_tag, task_sha256):
    if (record.get('protocol') != PROTOCOL or record.get('checkpoint') != checkpoint
            or record.get('training_checkpoint') != optimizer or record.get('run_tag') != run_tag
            or record.get('task_sha256') != task_sha256):
        raise ValueError('Checkpoint receipt belongs to different training inputs or outputs')
    text = record.get('index_text')
    if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != record.get('index_sha256'):
        raise ValueError('Checkpoint index metadata checksum mismatch')
    weights = json.loads(text).get('weight_map', {})
    files = record.get('hf_files', {})
    if not weights or set(files) != set(weights.values()) | {'config.json'}:
        raise ValueError('Checkpoint receipt has incomplete HF shard coverage')
    for name, size in files.items():
        relative = Path(name)
        if (relative.is_absolute() or '..' in relative.parts or not relative.parts
                or type(size) is not int or size <= 0):
            raise ValueError('Checkpoint receipt has invalid or empty HF shards')
    latest = record.get('optimizer_latest')
    if not isinstance(latest, str) or not latest.isdigit():
        raise ValueError('Checkpoint receipt lacks the saved optimizer iteration')
    active = record.get('optimizer_iterations', {}).get('iter_' + latest.zfill(7), {})
    if (type(active.get('files')) is not int or active['files'] <= 0
            or type(active.get('bytes')) is not int or active['bytes'] <= 0):
        raise ValueError('Checkpoint receipt lacks nonempty saved optimizer state')
    return record['index_sha256']


def validate_job(job):
    path = Path(job['out']) / 'checkpoint_manifest.json'
    if path.is_symlink():
        raise ValueError('Checkpoint receipt must be an ordinary job-owned file')
    record = json.loads(path.read_text())
    return _validate(record, checkpoint=job['checkpoint'], optimizer=job['training_checkpoint'],
        run_tag=f"{job['id']}-{Path(job['run']).name}",
        task_sha256=hashlib.sha256(Path(job['data']).read_bytes()).hexdigest())
