"""AppWorld's official FC execution and state tests, with explicit two-stage traces."""
from copy import deepcopy
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import uuid

from ..base import BenchmarkAdapter, EvalCase, EvalResult
from ..trajectory import from_requests
from .split import DEMO_TASK_IDS, UPSTREAM_COMMIT, make_split, verify_selection

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def source_root(cfg):
    return Path(cfg.get('upstream_root') or os.environ.get('APPWORLD_HOME',
        str(HERE.parents[3] / 'benchmark-sources/appworld'))).resolve()


def normalize_case(record):
    if record.get('state') != 'done' or type(record.get('passed')) is not bool:
        raise ValueError('AppWorld export requires a complete official verdict')
    events = deepcopy(record['calls'])
    for event in events:
        if event.get('error'):
            event.pop('response', None)
        for message in [*event['messages'], event.get('response', {})]:
            if message.get('tool_calls') == []:
                message.pop('tool_calls')
    selection = [e for e in events if e['phase'] == 'api_selection']
    execution = [e for e in events if e['phase'] == 'execution']
    if len(selection) != 1 or not execution:
        raise ValueError('Missing AppWorld selector or execution request')
    selection_messages = from_requests(selection)
    messages = from_requests(execution)
    final = record.get('final_tool_results', [])
    if final and messages[-len(final):] != final:
        calls = messages[-1].get('tool_calls', [])
        if not {r['tool_call_id'] for r in final} <= {c['id'] for c in calls}:
            raise ValueError('Final AppWorld tool results do not match the final assistant calls')
        messages.extend(deepcopy(final))
    tools = record['selected_tools']
    if not tools or any(e['tools'] != tools for e in execution):
        raise ValueError('AppWorld presented tools differ from the saved selector output')
    all_messages = selection_messages + messages
    tests = record['official_tests']
    if tests['num_tests'] < 1 or record['passed'] != tests['success']:
        raise ValueError('Invalid or empty official AppWorld state tests')
    return EvalCase(case_id=f"{record['category']}:{record['id']}", benchmark='appworld',
        category=record['category'], passed=record['passed'], reward=float(record['passed']),
        termination=record['termination'], trajectory='', n_messages=len(all_messages),
        user_request=record['instruction'], messages=all_messages, tools=tools,
        bench_specific={'policy_input_format': {
            'kind': 'appworld_official_function_calling_v1',
            'phases': [{'name': 'api_selection', 'start_message': 0, 'end_message': len(selection_messages),
                        'initial_context_messages': len(selection[0]['messages'])},
                       {'name': 'execution', 'start_message': len(selection_messages), 'end_message': len(all_messages),
                        'initial_context_messages': len(execution[0]['messages'])}],
            'note': 'These are two separate model contexts, not one append-only request. Initial contexts contain official few-shot examples, not actions executed in this evaluated task. API selection uses the same checkpoint and official train demonstrations. Execution starts a fresh context containing the official tutorial; earlier selector messages are not appended to it. Tools are the actual selected execution schemas.',
            'demo_task_ids': DEMO_TASK_IDS},
            'native_score': {'test_count': tests['num_tests'], 'passed': record['passed']},
            'scenario_id': record['id'].rsplit('_', 1)[0]},
        stats={'seconds': record['seconds'], 'steps': record['steps_taken'],
               'selector_requests': len(selection), 'execution_requests': len(execution)})


class AppWorldAdapter(BenchmarkAdapter):
    name = 'appworld'

    def load_or_create_split(self, splits_dir, cfg, seed):
        train, test, metadata = make_split(source_root(cfg))
        root = Path(splits_dir)
        for name, value in [('eval_split.json', train), ('test_split.json', test), ('appworld_split_meta.json', metadata)]:
            p = root / name
            if p.exists() and read(p) != value:
                raise ValueError('Saved AppWorld split differs from the official scenario protocol')
            write(p, value)
        return train, test

    def private_paths(self, cfg):
        return [source_root(cfg)]

    def with_private_paths(self, cfg, paths):
        if len(paths) != 1:
            raise ValueError('AppWorld needs one isolated source/data root')
        return {**cfg, 'upstream_root': str(paths[0])}

    def run_eval(self, server, checkpoint, eval_dir, log_dir, cfg, task_ids=None):
        cfg = dict(cfg)
        cfg['python'] = cfg.get('python') or os.environ.get('APPWORLD_PYTHON') or str(
            Path(os.environ.get('ENVOPT_CONDA_ENVS_DIR', '')) / 'appworld/bin/python')
        attempt_group = Path(cfg.pop('_attempt_group_dir', eval_dir)).resolve()
        root = source_root(cfg)
        verify_selection(root, task_ids)
        revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != UPSTREAM_COMMIT:
            raise ValueError('AppWorld source revision differs from the pinned protocol')
        _, _, actual = make_split(root)
        pinned = read(HERE / 'split_meta.json')
        if pinned != actual:
            raise ValueError('AppWorld dataset identity differs from the approved split')
        if cfg.get('protocol') != 'official_function_calling_v1':
            raise ValueError('Use the explicit official FC protocol, never oracle API selection')
        output = Path(eval_dir).resolve() / 'appworld' / ('attempt_' + uuid.uuid4().hex[:12])
        output.mkdir(parents=True)
        base_url = server.base_url.rstrip('/')
        if not base_url.endswith('/v1'):
            base_url += '/v1'
        settings = {**cfg, 'upstream': str(root), 'base_url': base_url,
                    'model': server.served_model_name, 'demo_task_ids': DEMO_TASK_IDS}
        tasks = [{'id': identity, 'split': category} for category, ids in task_ids.items() for identity in ids]
        cache, retained = None, {}
        if cfg.get('reuse_completed_cases'):
            from .recovery import CaseCache, fingerprint
            cache = CaseCache(attempt_group, {
                'checkpoint': str(checkpoint), 'model': server.served_model_name,
                'config': cfg, 'tasks': tasks, 'upstream_commit': revision, 'dataset': actual,
                'adapter_sha256': fingerprint(Path(__file__)), 'native_sha256': fingerprint(HERE / 'native.py'),
                'recovery_sha256': fingerprint(HERE / 'recovery.py')})
            retained = cache.recover(tasks)
        pending_tasks = [t for t in tasks if t['id'] not in retained]
        write(output / 'reuse.json', {identity: str(path) for identity, path in retained.items()})
        write(output / 'config.json', settings)
        write(output / 'tasks.json', pending_tasks)
        if cache:
            cache.begin(output)
        environment = {k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'LC_ALL', 'TMPDIR', 'APPWORLD_CACHE')}
        environment.update(OPENAI_API_KEY='local', APPWORLD_ROOT=str(root), PYTHONUNBUFFERED='1',
                           PYTHONHASHSEED=str(settings['seed']))
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log_path = Path(log_dir) / ('appworld_' + output.name + '.log')
        native_failed = False
        if pending_tasks:
            with log_path.open('w') as log:
                process = subprocess.Popen([settings['python'], str(HERE / 'native.py'), '--config', str(output / 'config.json'),
                                            '--tasks', str(output / 'tasks.json'), '--out', str(output)],
                                           cwd=output, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    process.wait(timeout=settings.get('timeout', 21600))
                except subprocess.TimeoutExpired:
                    native_failed = True
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait(timeout=10)
            native_failed = native_failed or process.returncode != 0
        if cache:
            cache.collect(output, pending_tasks)
            retained = cache.records(tasks)
        if native_failed:
            failures = [read(p) for p in (output / 'cases').glob('*/record.json')]
            deterministic = [r['id'] for r in failures if r.get('state') == 'failed' and r.get('retryable') is False]
            if deterministic:
                from ...runtime.exceptions import EvaluationProtocolError
                raise EvaluationProtocolError(f'AppWorld protocol defect in {len(deterministic)} cases; see {log_path}')
            raise RuntimeError(f'AppWorld native evaluation failed; see {log_path}')
        cases = [normalize_case(read(retained[t['id']] if cache else output / 'cases' / t['id'] / 'record.json')) for t in tasks]
        passed = sum(c.passed for c in cases)
        scenarios = defaultdict(list)
        for case in cases:
            scenarios[case.bench_specific['scenario_id']].append(case.passed)
        complete_scenarios = all(len(values) == 3 for values in scenarios.values())
        metrics = {'overall': passed / len(cases), 'task_goal_completion': passed / len(cases)}
        if complete_scenarios:
            metrics['scenario_goal_completion'] = sum(all(v) for v in scenarios.values()) / len(scenarios)
        for category in task_ids:
            subset = [c for c in cases if c.category == category]
            metrics[category] = sum(c.passed for c in subset) / len(subset)
        protocol = {'upstream_commit': revision, 'protocol': settings['protocol'],
                    'message_transport': settings.get('message_transport', 'legacy'),
                    'config': settings, 'task_ids': task_ids, 'dataset': actual,
                    'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'native_sha256': hashlib.sha256((HERE / 'native.py').read_bytes()).hexdigest(),
                    'scoring': 'Official per-task state tests; unrounded TGC/SGC fractions. SGC requires all variants of each included scenario.'}
        write(output / 'protocol.json', protocol)
        return EvalResult(metrics=metrics, cases=cases,
            totals={'evaluated': len(cases), 'passed': passed, 'failed': len(cases)-passed},
            raw={'native_protocol': str(output / 'protocol.json'), 'native_output': str(output),
                 'scenario_variants_complete': complete_scenarios})
