"""Isolated, explicitly resumed Codex author sessions, one per run/environment."""
import json
import os
from pathlib import Path
import random
import re
import subprocess
import threading
import time
import uuid

from .agent import IMAGE, BASE_URL
from .container_transport import isolated_transport
from .planner import _mount
from .workspace import write_json


class AuthorUnavailable(RuntimeError):
    """Transient transport failure, not an environment-design verdict."""


def transient(message):
    if re.search(r'(?i)insufficient.quota|billing|payment.required|invalid.api.key|unauthorized|'
                 r'cannot authenticate|authentication failed|permission denied|forbidden', message):
        return False
    return bool(re.search(r'(?i)rate[ _-]limit|too many requests|HTTP (429|500|502|503|504)|'
                          r'connection (reset|closed)|stream disconnected|temporarily unavailable|'
                          r'server (error|overloaded)', message))


def command(run, world, output, state, *, session_id, config, prompt, tool_url, tool_token, timeout, role='builder'):
    if role not in ('builder', 'reviewer'):
        raise ValueError('Unknown world-session role')
    models = ('gpt-6.1-terra', 'gpt-5.6-luna')
    if role == 'reviewer':
        models += ('gpt-6.1-sol',)
    if config.get('model') not in models or config.get('reasoning_effort') != 'high':
        raise ValueError('World session execution requires its saved role-specific model/high profile')
    if state.is_symlink():
        raise ValueError('World session state must be an ordinary directory')
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    if session_id and not any((state / 'sessions').rglob('*.jsonl')):
        raise ValueError('World session ID exists but its native history is missing')
    scratch = state / 'tmp'
    if scratch.is_symlink():
        raise ValueError('World session scratch must be an ordinary directory')
    if scratch.exists() and any(scratch.iterdir()):
        scratch.rename(state.parent / f'scratch-{time.time_ns()}')
    scratch.mkdir(exist_ok=True)
    name = ('envopt-world-' if role == 'builder' else 'envopt-review-')+uuid.uuid4().hex[:16]
    args = ['docker', 'run', '--rm', '--init', '--name', name, '--network=host', '--read-only',
            '--cap-drop=ALL', '--security-opt=no-new-privileges', '--pids-limit=256', '--memory=2g', '--cpus=1',
            '--user', f'{os.getuid()}:{os.getgid()}', '--workdir=/world',
            '--tmpfs', '/tmp:rw,nosuid,nodev,size=256m']
    args += _mount(world, '/world', writable=role == 'builder')
    if role == 'builder':
        args += _mount(world / 'spec.json', '/world/spec.json')
    args += _mount(state, '/home/evolver/.codex', writable=True)
    args += ['--tmpfs', f'/home/evolver/.codex/tmp:rw,nosuid,nodev,size=64m,mode=0700,uid={os.getuid()},gid={os.getgid()}']
    args += _mount(run.code / 'generation', '/framework/generation')
    guide = 'world_reviewer_guide.md' if role == 'reviewer' else 'world_agent_guide.md'
    client = 'review_tool.py' if role == 'reviewer' else 'world_tool.py'
    args += _mount(run.code / 'evolution' / guide, '/tools/guide.md')
    args += _mount(run.code / 'evolution' / client, '/tools/'+client)
    args += _mount(output, '/reports')
    spec = json.loads((world / 'spec.json').read_text()) if role == 'builder' else {}
    for example in spec.get('framework_examples', []):
        args += _mount(run.root / 'examples/environments' / (example+'.py'), '/examples/'+example+'.py')
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'LC_ALL')}
    env.update(ENVOPT_WORLD_TOOL_URL=tool_url, ENVOPT_WORLD_TOOL_TOKEN=tool_token)
    args += ['--env', 'ENVOPT_WORLD_TOOL_URL', '--env', 'ENVOPT_WORLD_TOOL_TOKEN',
             '--env', 'PYTHONPATH=/framework', '--env', 'PYTHONDONTWRITEBYTECODE=1',
             IMAGE, 'timeout', '--signal=TERM', '--kill-after=10s', str(max(1, int(timeout))), 'codex', 'exec']
    if session_id:
        args += ['resume', session_id]
    permissions = (['-c', 'default_permissions="envopt_reviewer"',
                    '-c', 'permissions.envopt_reviewer.filesystem={":root"="read", ":slash_tmp"="write"}',
                    '-c', 'permissions.envopt_reviewer.network.enabled=true'] if role == 'reviewer' else
                   ['-c', 'sandbox_mode="workspace-write"',
                    '-c', 'sandbox_workspace_write.network_access=true'])
    args += ['--json', '--ignore-user-config', '--ignore-rules', '--skip-git-repo-check',
             *permissions, '-c', 'approval_policy="never"', '--model', config['model'],
             '-c', 'model_provider="envopt"',
             '-c', 'model_providers.envopt={name="EnvOpt API", '
             f'base_url="{BASE_URL}", wire_api="responses", requires_openai_auth=false, supports_websockets=false}}',
             '-c', 'model_reasoning_effort="high"', '-c', 'features.multi_agent=false',
             '-c', 'features.plugins=false', '-c', 'features.remote_plugin=false',
             '-c', 'features.apps=false', '-c', 'features.skill_search=false',
             '-c', 'web_search="disabled"', '-c', 'tool_output_token_limit=6000', prompt]
    return args, env, name


def _turn(run, world, output, private, config, *, prompt, tool_url, tool_token, timeout, cancel_event=None, role='builder'):
    manifest = private / 'session.json'
    saved = json.loads(manifest.read_text()) if manifest.is_file() else {}
    if saved and (saved.get('model') != config['model'] or saved.get('environment') != world.name
                  or saved.get('role', 'builder') != role):
        raise ValueError('Refusing to resume a different world/model session')
    session_id = saved.get('session_id')
    args, env, container = command(run, world, output, private / 'codex', session_id=session_id,
        config=config, prompt=prompt, tool_url=tool_url, tool_token=tool_token, timeout=timeout, role=role)
    path = private / f'events-{time.time_ns()}.jsonl'
    completed, failed, last_error, final_text = False, False, '', ''
    with isolated_transport(args, [BASE_URL, tool_url], cleanup_dir=run.logs / 'container_cleanup') as args, path.open('w', buffering=1) as log:
        process = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        done, stopping = threading.Event(), threading.Lock()
        def stop():
            with stopping:
                if process.poll() is None:
                    subprocess.run(['docker', 'stop', '--time', '10', container], capture_output=True, timeout=20)
        def watch():
            while not done.wait(.5):
                if cancel_event is not None and cancel_event.is_set():
                    stop()
                    return
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            for line in process.stdout:
                log.write(line)
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get('type') == 'error':
                    last_error = str(event.get('message', ''))[:1000]
                if event.get('type') == 'turn.failed':
                    error = event.get('error')
                    last_error = str(error.get('message', '') if isinstance(error, dict) else error or last_error)[:1000]
                if event.get('type') == 'thread.started':
                    observed = event.get('thread_id')
                    if not isinstance(observed, str) or (session_id and observed != session_id):
                        raise ValueError('Codex did not resume the exact world session')
                    session_id = observed
                    write_json(manifest, {'session_id': session_id, 'environment': world.name,
                        'model': config['model'], 'reasoning_effort': 'high', 'base_url': BASE_URL, 'role': role})
                if event.get('type') == 'item.completed' and event.get('item', {}).get('type') == 'agent_message':
                    final_text = event['item'].get('text', '')
                completed |= event.get('type') == 'turn.completed'
                failed |= event.get('type') == 'turn.failed'
            code = process.wait()
            if code or not completed or failed or not session_id:
                message = f'World author did not complete (exit={code}): {last_error or "no completed turn"}; see {path}'
                if code not in (124, 137, 143) and not (cancel_event and cancel_event.is_set()) and transient(last_error):
                    raise AuthorUnavailable(message)
                raise RuntimeError(message)
        finally:
            done.set()
            if process.poll() is None:
                stop()
                process.wait(timeout=30)
            watcher.join(timeout=21)
    return {'session_id': session_id, 'event_log': str(path.relative_to(run.root)), 'final_text': final_text}


def run(run, world, output, private, config, *, prompt, tool_url, tool_token, timeout, cancel_event=None, role='builder'):
    """At most two delayed same-session continuations within the original budget.

    Codex already retries requests internally. These bounded continuations are
    only for an exhausted transient transport failure, never semantic repair,
    auth/quota errors, a timeout or cancellation. They do not change endpoints.
    """
    deadline = time.monotonic()+timeout
    assignment = prompt
    retries = []
    for attempt in range(3):
        if (cancel_event and cancel_event.is_set()) or time.monotonic() >= deadline:
            raise TimeoutError('World author cancelled or original time budget exhausted')
        try:
            result = _turn(run, world, output, private, config, prompt=prompt,
                tool_url=tool_url, tool_token=tool_token, timeout=deadline-time.monotonic(), cancel_event=cancel_event, role=role)
            return {**result, 'transport_attempts': attempt+1}
        except AuthorUnavailable as error:
            delay = 30*(2**attempt)+random.uniform(0, 10)
            if attempt == 2 or deadline-time.monotonic() <= delay+1 or (cancel_event and cancel_event.is_set()):
                raise
            retries.append({'attempt': attempt+1, 'error': str(error), 'delay_seconds': delay})
            write_json(output / 'author_transport_retries.json', retries)
            if cancel_event is not None:
                if cancel_event.wait(delay):
                    raise TimeoutError('World author cancelled during transport backoff') from error
            else:
                time.sleep(delay)
            if role == 'reviewer':
                prompt = ('Continue the SAME read-only review after a transient API failure. Original time/replay limits '
                          'have NOT reset; use existing evidence, finish all dimensions and return the complete JSON verdict.\n\n'+assignment)
                continue
            prompt = ('Continue the same assigned world after a transient API failure. Preserve existing work and '
                      'the current specification. Read the latest /reports results before acting; executable and '
                      'review budgets have NOT reset. If unchanged final code already passed review, summarize and stop. '
                      'Otherwise continue the same implementation/check/review workflow within the remaining time. '
                      'The original assignment below still applies; its limits are the original totals, not new budgets.\n\n'
                      + assignment)
