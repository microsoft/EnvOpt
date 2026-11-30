"""Current-policy evidence for the existing world review, never an RL admission score.

One asynchronously warmed service per construction round; one global pool of
episodes. Generated code runs in networkless CPU containers, never on the host.
Only public model requests cross a bounded stdio relay. No experiment secrets,
benchmark files or checkpoint paths are mounted into those containers.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
import uuid

from .workspace import write_json
from lab.runtime.api_proxy import LOCAL_BASE_URL
from .world_spec import digest
from generation.lifecycle import EXPLICIT, CUTOFFS, public_trace

PROTOCOL = 'behavior_probe_v1'


def probe_identity(task, *, representative=False):
    if not representative:
        return task
    return {'environment': task['environment'],
            'sampling': {k: v for k, v in task.get('sampling', {}).items() if k != 'seed'}}


def learning_signal_feedback(measured, samples, *, require_variation=True, representative=False):
    """Selection evidence, not a correctness verdict or a new reward."""
    rewards = measured.get('rewards', [])
    if (measured.get('valid') != samples or measured.get('errors') or len(rewards) != samples
            or any(type(r) not in (int, float) or not 0 <= r <= 1 for r in rewards)):
        return 'Current-policy probe evidence is incomplete; do not treat unavailable episodes as student failures.'
    if representative and sum(measured.get('terminations', {}).get(k, 0) for k in CUTOFFS) == samples:
        return (f'All {samples} representative episodes hit a time/turn/output limit. This environment at the '
                'current configuration has no normally completed policy attempt: select no training Tasks '
                'from this candidate. Planner must change target-preserving workload/parameters, revise the '
                'interaction contract when defective, or replace it within the existing budget. '
                'Do not retain unchanged by guessing other instances will work or resample to escape this evidence.')
    if require_variation and len(set(rewards)) < 2:
        return (f'All {samples} probe rewards equal {rewards[0]:g}: no observed within-Task reward contrast. '
                'Keep the valid environment, but select no Tasks from this candidate batch. '
                'Planner should adjust target-preserving difficulty/parameters or replace the family; '
                'do not weaken the verifier, add language rewards, or resample unchanged Tasks until mixed.')
    return None


def visible_evidence(value):
    """Keep full observable actions/state, not private reasoning, in feedback."""
    result = deepcopy(value)
    result.pop('representative_task', None)  # Private reset payload is for review, not Planner feedback.
    for row in result.get('trajectories', []):
        if row.get('user_end_protocol') == EXPLICIT:
            row.update(public_trace(row, EXPLICIT))
        messages = list(row.get('messages') or [])
        messages += [event['message'] for event in row.get('events', []) if isinstance(event.get('message'), dict)]
        for message in messages:
            if message.get('role') == 'assistant':
                message.pop('reasoning_content', None)
                message.pop('reasoning', None)
    return result


def relay_model_request(value, *, policy_chat, user, judge, interaction, omit_reasoning=False):
    """Transport actor/method calls; the verifier owns grading semantics.

    ``purpose`` is an audit label passed through to API.json, not another RPC
    operation/allowlist. Probe, calibration and RL therefore run the same
    verifier even when its scoring contract changes.
    """
    role, method = value.get('role'), value.get('method')
    if role in ('policy', 'user') and method == 'chat':
        reply = (policy_chat(value) if role == 'policy'
                 else user.chat(value['messages'], tools=value['tools']))
        result = {'content': reply.content, 'tool_calls': reply.tool_calls, 'raw': deepcopy(reply.raw),
                  'finish_reason': getattr(reply, 'finish_reason', None)}
        if role == 'policy' and omit_reasoning:
            result['raw'].pop('reasoning_content', None)
            result['raw'].pop('reasoning', None)
        return result
    if role == 'judge' and method == 'json':
        interaction.grading.begin(interaction.grading_seconds)
        context = {**value['context'], 'episode': visible_evidence(
            {'trajectories': [value['context']['episode']]})['trajectories'][0]}
        return judge.json(value['purpose'], value['instructions'], context)
    raise ValueError(f'Unsupported probe model call: role={role!r}, method={method!r}')


def summary(rows, *, representative=False):
    valid = [r for r in rows if not r.get('error')]
    rewards = [r['reward'] for r in valid]
    lengths = [r.get('interaction_seconds') or 0 for r in rows]
    return {'episodes': len(rows), 'valid': len(valid), 'errors': len(rows)-len(valid),
            'environment_errors': sum(str(r.get('error') or '').startswith('environment_defect:') for r in rows),
            'service_errors': sum(bool(r.get('error')) and not r.get('provider_refusals')
                                  and not str(r['error']).startswith('environment_defect:') for r in rows),
            'provider_refusals': sum(bool(r.get('provider_refusals')) for r in rows),
            'passed': sum(bool(r['passed']) for r in valid), 'rewards': rewards,
            'mean_reward': statistics.mean(rewards) if rewards else None,
            'mixed': len(set(rewards)) > 1,
            'terminations': {k: sum(r.get('termination') == k for r in rows)
                             for k in sorted({r.get('termination') or 'error' for r in rows})},
            'mean_seconds': statistics.mean(lengths) if lengths else 0,
            'max_seconds': max(lengths, default=0),
            'interpretation': (
                'Representative Task for this environment and sampling configuration at the current checkpoint/budget. '
                'Use these outcomes to decide allocation and difficulty; all-cutoff candidates are not trainable unchanged. '
                'Do not override observed failure by speculating about unmeasured instances.'
                if representative else
                'One Task at this checkpoint/budget, not a whole-family difficulty estimate or mandatory mixed gate.')}


class PolicyProbe:
    def __init__(self, run, state, profile, *, endpoint=None):
        self.run, self.profile, self.state = run, profile, state
        self.cfg = profile['evolver']['world_agent']['behavior_probe']
        self.representative = profile['rl'].get('user_end_protocol') == EXPLICIT
        self.root = run.root / '.service/behavior_probes' / f"{state['completed']:03d}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.stop = threading.Event()
        self.ready = Future()
        self.pool = ThreadPoolExecutor(max_workers=self.cfg['concurrency'], thread_name_prefix='env-probe')
        self.cache, self.lock = {}, threading.Lock()
        self.inflight, self.served = Counter(), Counter()
        self.remote_condition = threading.Condition()
        self.remote_active = 0
        self.failure = None
        self.injected_endpoint = endpoint
        execution_files = [run.code / 'generation/episode.py', run.code / 'generation/probe_worker.py',
                           run.code / 'generation/environment.py']
        lifecycle = run.code / 'generation/lifecycle.py'
        if lifecycle.exists():
            execution_files.append(lifecycle)
        final_verifier = run.code / 'generation/final_verifier.py'
        if final_verifier.exists():
            execution_files.append(final_verifier)
        driver_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        compatibility_path = run.root / '.service/probe_execution_compatibility.json'
        if compatibility_path.is_file():
            compatibility = json.loads(compatibility_path.read_text())
            receipt = Path(compatibility['receipt'])
            if (compatibility.get('classification_only') is not True or compatibility.get('run') != str(run.root)
                    or compatibility.get('new_driver_sha256') != driver_hash
                    or hashlib.sha256(receipt.read_bytes()).hexdigest() != compatibility.get('receipt_sha256')):
                raise ValueError('Probe cache compatibility receipt does not match this classification repair')
            driver_hash = compatibility['prior_driver_sha256']
        self.execution_key = digest({'driver': driver_hash,
            **{str(p.relative_to(run.code)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in execution_files}})
        self.thread = threading.Thread(target=self._serve, name='probe-serving', daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.thread.join()
        if self.failure is not None and not exc[0]:
            raise RuntimeError(f'Probe serving/cleanup failed: {self.failure}') from self.failure

    def _serve(self):
        from lab import service
        from lab.runtime.serving import VLLMServer
        import yaml
        started = time.time()
        try:
            with ExitStack() as stack:
                if self.injected_endpoint is not None:
                    server = self.injected_endpoint
                    checkpoint = 'external diagnostic endpoint'
                else:
                    service._lab_env()
                    checkpoint = self.profile['rl']['model_dir']
                    if self.state.get('last_job'):
                        job = json.loads((self.run.root / '.service/jobs' / (self.state['last_job']+'.json')).read_text())
                        if job['state'] != 'done':
                            raise ValueError('Probe requires the completed current checkpoint')
                        checkpoint = job['checkpoint']
                    write_json(self.root / 'serving.json', {'state': 'starting', 'started_epoch': started, 'checkpoint': checkpoint})
                    serving = {**self.profile['serving'], 'max_model_len': self.profile['rl']['rollout_max_context_len'],
                               'enable_prefix_caching': True}
                    path = self.root / 'serving.yaml'
                    path.write_text(yaml.safe_dump(serving))
                    if self.stop.is_set():
                        raise RuntimeError('Probe serving cancelled before startup')
                    server = stack.enter_context(VLLMServer(path, Path(checkpoint), self.root / 'serving'))
                    from generation.config import Config
                    from generation.llm import LLM
                    warm = LLM(server.served_model_name, Config(max_tokens=8, timeout=60, tries=1), server.base_url.rstrip('/')+'/v1',
                               request_options={**self.profile['rl'].get('policy_request_options', {}),
                                   **({'chat_template_kwargs': {'enable_thinking': self.profile['rl']['enable_thinking']}}
                                      if 'enable_thinking' in self.profile['rl'] else {})})
                    warm.chat([{'role': 'user', 'content': 'Reply OK.'}])
                write_json(self.root / 'serving.json', {'state': 'ready', 'started_epoch': started,
                    'checkpoint': checkpoint, 'ready_seconds': time.time()-started})
                self.ready.set_result(server)
                self.stop.wait()
            write_json(self.root / 'serving.json', {'state': 'closed', 'checkpoint': checkpoint,
                       'started_epoch': started, 'finished_epoch': time.time()})
        except BaseException as error:
            self.failure = error
            if not self.ready.done():
                self.ready.set_exception(error)
            failure = {'state': 'failed', 'started_epoch': started, 'finished_epoch': time.time(),
                       'error': f'{type(error).__name__}: {error}'}
            write_json(self.root / 'serving_failure.json', failure)
            write_json(self.root / 'serving.json', failure)

    def measure(self, directory, scope):
        """Reuse identical evidence within this round; revisions get fresh probes."""
        rows = [json.loads(line) for line in (directory / 'construction/generated/tasks.jsonl').read_text().splitlines() if line]
        task = min(rows, key=lambda r: r['id'])['spec']
        refusal_path = self.run.root / '.service/provider_refusals' / (digest(task)+'.json')
        if refusal_path.is_file():
            refusal = json.loads(refusal_path.read_text())
            evidence_path = Path(refusal['receipt'])
            evidence = json.loads(evidence_path.read_text())
            if (refusal.get('task_sha256') != digest(task)
                    or refusal.get('user_model') != self.profile['rl']['user_model']
                    or refusal.get('profile_sha256') != hashlib.sha256((self.run.root / '.service/experiment_config.json').read_bytes()).hexdigest()
                    or hashlib.sha256(evidence_path.read_bytes()).hexdigest() != refusal.get('receipt_sha256')
                    or evidence.get('verified') is not True or evidence.get('code') != 'cyber_policy'
                    or evidence.get('task_sha256') != digest(task)):
                raise ValueError('Provider refusal evidence does not match this immutable Task/model')
            from evolution.api import ProviderRefusal
            raise ProviderRefusal(evidence['code'], str(refusal_path.relative_to(self.run.root)))
        identity = probe_identity(task, representative=self.representative)
        key = digest({'task': identity, 'rl': self.profile['rl'], 'probe': self.cfg,
                      'execution': self.execution_key, 'checkpoint': self.state.get('last_job')})
        with self.lock:
            owner = key not in self.cache
            future = self.cache.setdefault(key, Future())
        if owner:
            try:
                cached = self.root / key / 'result.json'
                if cached.is_file():
                    saved = json.loads(cached.read_text())
                    same_task = (probe_identity(saved.get('representative_task', {}), representative=True) == identity
                                 if self.representative and saved.get('representative_task') else
                                 saved.get('task_id') == task['id'])
                    from .request_failures import probe_request_error
                    reusable = (saved['summary']['valid'] == self.cfg['samples'] and not saved['summary']['errors'])
                    if (saved.get('protocol') == PROTOCOL and same_task
                            and (reusable or probe_request_error(saved) is not None)):
                        future.set_result(saved)
                        write_json(directory / 'behavior_probe.json', saved)
                        return saved
                server = self.ready.result(timeout=scope.remaining())
                output = self.root / key / f'attempt-{time.time_ns()}'
                output.mkdir(parents=True, exist_ok=False)
                started = time.time()
                futures = [self.pool.submit(self._episode, directory / 'bank', task, output, i, server, scope)
                           for i in range(self.cfg['samples'])]
                measured = [f.result() for f in futures]
                result = {'protocol': PROTOCOL, 'task_id': task['id'], 'environment': task['environment'],
                          **({'representative_task': task} if self.representative else {}),
                          'summary': summary(measured, representative=self.representative), 'trajectories': measured,
                          'execution': {k: self.profile['rl'].get(k, 'legacy') for k in
                                        ('user_end_protocol', 'output_budget_protocol')},
                          'wall_seconds': time.time()-started, 'details': str(output.relative_to(self.run.root))}
                write_json(output / 'result.json', result)
                from .request_failures import probe_request_error
                if not result['summary']['errors'] or probe_request_error(result) is not None:
                    write_json(cached, result)
                future.set_result(result)
            except BaseException as error:
                future.set_exception(error)
        result = future.result(timeout=scope.remaining())
        write_json(directory / 'behavior_probe.json', result)
        from .request_failures import probe_request_error
        if result['summary']['service_errors'] and probe_request_error(result) is None:
            with self.lock:
                self.cache.pop(key, None)
        return result

    def _policy_chat(self, server, cfg, interaction, value):
        from generation.config import Config
        from generation.llm import LLM
        rl = self.profile['rl']
        urls = getattr(server, 'upstreams', [server.base_url])
        with self.lock:
            url = min(urls, key=lambda u: (self.inflight[u], self.served[u]))
            self.inflight[url] += 1
            self.served[url] += 1
        try:
            policy = LLM(server.served_model_name, Config(**cfg).merge(timeout=rl['episode_timeout_sec']), url,
                request_options={'top_p': 1.0, 'top_k': -1, **rl.get('policy_request_options', {}),
                    **({'chat_template_kwargs': {'enable_thinking': rl['enable_thinking']}} if 'enable_thinking' in rl else {})},
                request_scope=interaction)
            return policy.chat(value['messages'], tools=value['tools'])
        finally:
            with self.lock:
                self.inflight[url] -= 1

    def _episode(self, bank, task, output, index, server, parent_scope):
        from evolution.api import API, APIConfig, APIUnavailable, ProviderRefusal
        from lab.rl.execution import RequestScope, EpisodeBudgetExceeded
        rl, grading = self.profile['rl'], self.profile['generation']
        target = output / f'{index:02d}'
        target.mkdir(exist_ok=True)
        cfg = {'max_turns': rl['max_policy_turns'], 'max_tokens': rl['rollout_max_response_len'],
               'temperature': rl['rollout_temperature'], 'tries': 1, 'stop_on_output_limit': True,
               'output_budget_protocol': rl.get('output_budget_protocol', 'legacy'),
               'user_end_protocol': rl.get('user_end_protocol', 'legacy')}
        user_model = rl.get('user_model', 'gpt-6.1-terra')
        request = {'task': task, 'config': cfg, 'seconds': rl['episode_timeout_sec'],
                   'user': {'model': user_model, 'reasoning': rl.get('user_reasoning_effort', 'none')},
                   'judge': {'model': grading['judge_model'], 'reasoning': grading['judge_reasoning']}}
        write_json(target / 'request.json', request)
        name = 'envopt-probe-'+uuid.uuid4().hex[:16]
        command = ['docker', 'run', '--rm', '--init', '-i', '--name', name, '--network=none', '--read-only',
                   '--cap-drop=ALL', '--security-opt=no-new-privileges', '--pids-limit=32', '--memory=512m', '--cpus=1',
                   '--user', f'{os.getuid()}:{os.getgid()}', '--workdir=/tmp',
                   '--env', 'PYTHONPATH=/framework:/runtime', '--env', 'PYTHONDONTWRITEBYTECODE=1',
                   '--mount', f'type=bind,src={self.run.code},dst=/framework,readonly',
                   '--mount', f'type=bind,src={bank},dst=/input/bank,readonly',
                   '--mount', f'type=bind,src={target / "request.json"},dst=/input/request.json,readonly',
                   '--mount', f'type=bind,src={Path(__file__).parents[1] / "lab/rl/execution.py"},dst=/runtime/probe_execution.py,readonly',
                   '--tmpfs', '/tmp:rw,nosuid,nodev,size=64m',
                   os.environ.get('ENVOPT_CPU_IMAGE', 'envopt-evolver:py311'),
                   'timeout', '--signal=TERM', '--kill-after=10s', str(rl['episode_timeout_sec']+120),
                   'python', '-u', '-m', 'generation.probe_worker']
        started = time.monotonic()
        interaction = RequestScope(budgeted=True)
        interaction.begin(rl['episode_timeout_sec'])
        user = API(None, APIConfig(model=user_model,
                   base_url=os.environ.get('ENVOPT_HOSTED_API_BASE', LOCAL_BASE_URL),
                   reasoning=rl.get('user_reasoning_effort', 'none'), temperature=0,
                   timeout=90, attempts=2), request_scope=interaction)
        judge = API(None, APIConfig(model=grading['judge_model'], reasoning=grading['judge_reasoning'],
                    base_url=os.environ.get('ENVOPT_HOSTED_API_BASE', LOCAL_BASE_URL),
                    temperature=grading['judge_temperature'], timeout=90, attempts=2), request_scope=interaction.grading)
        finished = threading.Event()
        row = None
        provider_refusals = []
        try:
            with (target / 'sandbox.log').open('w') as log:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
                def cancel():
                    while not finished.wait(.2):
                        if self.stop.is_set() or parent_scope.cancelled.is_set():
                            interaction.cancel()
                            subprocess.run(['docker', 'stop', '--time', '2', name], capture_output=True, timeout=15)
                            return
                watcher = threading.Thread(target=cancel, daemon=True)
                watcher.start()
                try:
                    for line in process.stdout:
                        if len(line) > 8*1024*1024:
                            raise ValueError('Probe message exceeds bounded relay size')
                        value = json.loads(line)
                        if 'result' in value:
                            row = value['result']
                            break
                        try:
                            method, role = value.get('method'), value.get('role')
                            if method == 'start':
                                interaction.begin(rl['episode_timeout_sec'])
                                reply = None
                            else:
                                reply = relay_model_request(value,
                                    policy_chat=lambda request: self._policy_chat(server, cfg, interaction, request),
                                    user=user, judge=judge, interaction=interaction,
                                    omit_reasoning=rl.get('reasoning_history') == 'omit')
                            answer = {'value': reply}
                        except Exception as error:
                            if isinstance(error, ProviderRefusal):
                                provider_refusals.append({'code': error.code, 'request_id': error.request_id})
                            budget = isinstance(error, EpisodeBudgetExceeded) or (
                                role in ('policy', 'user') and time.monotonic() >= interaction.deadline
                                and not isinstance(error, (APIUnavailable, ProviderRefusal))
                                and ('timed out' in str(error).lower() or isinstance(error, TimeoutError)))
                            answer = {'error': f'{type(error).__name__}: {error}', 'kind': 'budget' if budget else 'service'}
                        process.stdin.write(json.dumps(answer, ensure_ascii=False)+'\n')
                        process.stdin.flush()
                    code = process.wait(timeout=15)
                    if code or row is None:
                        raise RuntimeError(f'Probe sandbox exited {code} without a complete episode; see {target / "sandbox.log"}')
                finally:
                    finished.set()
                    interaction.cancel()
                    if process.poll() is None:
                        subprocess.run(['docker', 'stop', '--time', '2', name], capture_output=True, timeout=15)
                        process.wait(timeout=15)
                    watcher.join(timeout=16)
        except Exception as error:
            row = {'error': f'{type(error).__name__}: {error}', 'reward': None, 'passed': False,
                   'termination': 'unavailable', 'task_id': task['id']}
        row.update(index=index, execution_seconds=time.monotonic()-started)
        if provider_refusals:
            row['provider_refusals'] = provider_refusals
        write_json(target / 'episode.json', row)
        return row
