"""A single CPU replay inside the existing independent world review."""
import ast
import json
import os
import subprocess

from .workspace import write_json
from .construction import container_user


def replay(run, output, task, code, *, timeout=40):
    if timeout <= 1:
        return {'state': 'unavailable', 'error': 'Independent review deadline exhausted', 'checks': []}
    if not isinstance(code, str) or not code.strip() or len(code) > 16000:
        return {'state': 'invalid_replay', 'error': 'Replay must be a small executable contrast, at most 16000 characters', 'checks': []}
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return {'state': 'invalid_replay', 'error': str(error), 'checks': []}
    if any(isinstance(n, (ast.Import, ast.ImportFrom)) or
           isinstance(n, ast.Attribute) and n.attr.startswith('_') or
           isinstance(n, ast.Name) and (n.id.startswith('__') or n.id in {'open', 'exec', 'eval', 'compile', 'getattr', 'setattr',
               'delattr', 'globals', 'locals', 'vars', '__import__'}) for n in ast.walk(tree)):
        return {'state': 'invalid_replay', 'error': 'Use public probe operations and observations only; no imports, private attributes or reflective execution.', 'checks': []}
    request = output / 'independent_replay_request.json'
    config = run.root / '.service/experiment_config.json'
    protocol = json.loads(config.read_text()).get('rl', {}).get('user_end_protocol', 'legacy') if config.exists() else 'legacy'
    write_json(request, {'task': task, 'code': code, 'user_end_protocol': protocol})
    args = ['docker', 'run', '--rm', '--network=none', '--read-only', '--cap-drop=ALL',
            '--security-opt=no-new-privileges', '--pids-limit=32', '--memory=512m', '--cpus=1',
            '--user', container_user(), '--workdir=/tmp',
            '--env', 'PYTHONPATH=/framework', '--env', 'PYTHONDONTWRITEBYTECODE=1',
            '--mount', f'type=bind,src={run.code},dst=/framework,readonly',
            '--mount', f'type=bind,src={output / "bank"},dst=/input/bank,readonly',
            '--mount', f'type=bind,src={request},dst=/input/request.json,readonly',
            '--tmpfs', '/tmp:rw,nosuid,nodev,size=64m',
            os.environ.get('ENVOPT_CPU_IMAGE', 'envopt-evolver:py311'),
            'timeout', '--signal=TERM', '--kill-after=2s', str(max(1, min(20, int(timeout)-3))), 'python', '-m', 'generation.review_replay']
    completed = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    (output / 'independent_replay.log').write_text(completed.stderr)
    if completed.returncode:
        result = {'state': 'unavailable', 'error': f'CPU replay exited {completed.returncode}', 'checks': []}
    else:
        result = json.loads(completed.stdout)
    write_json(output / 'independent_replay.json', result)
    return result
