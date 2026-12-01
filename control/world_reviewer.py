"""One bounded read-only native Reviewer per environment, with explicit routing."""
from collections import Counter
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import secrets
import threading
import time

from . import environment_review, world_agent, world_spec
from .behavior_probe import learning_signal_feedback, visible_evidence
from .workspace import write_json

PROTOCOL = environment_review.SESSION_PROTOCOL


def enabled(config):
    return ((config or {}).get('reviewer') or {}).get('protocol') == PROTOCOL


def interaction_summary(row):
    """Observable counts, not a loop detector or an inferred quality verdict."""
    events = row.get('events', [])
    tools = [i for i, e in enumerate(events) if e.get('kind') == 'tool']
    messages = [e for e in events if e.get('kind') == 'message']
    users = Counter(e.get('message', {}).get('content') for e in messages
                    if e.get('actor') == 'user' and isinstance(e.get('message', {}).get('content'), str))
    repeated, count = users.most_common(1)[0] if users else ('', 0)
    return {'tool_events': len(tools), 'public_messages': len(messages),
            'messages_after_last_tool': sum(e.get('kind') == 'message' for e in events[(tools[-1]+1 if tools else 0):]),
            'most_repeated_user_message': repeated[:500], 'user_message_repetitions': count}


def validate_refinements(items, rejected):
    """Reject unchanged Planner-routed designs before spending another probe."""
    unchanged = [i['environment'] for i in items if i['action'] != 'pause'
                 and i['environment'] in rejected
                 and i.get('specification') == rejected[i['environment']].get('specification')
                 and i['sampling']['parameters'] == rejected[i['environment']]['sampling']['parameters']]
    if unchanged:
        raise ValueError('Planner-routed candidates need a concrete specification/sampling change, not a new count/seed or unchanged retry: '
                         + ', '.join(unchanged))


def binding(specification, source, tasks, behavior):
    return world_spec.digest({'specification': specification,
        'source': hashlib.sha256(source.encode()).hexdigest(),
        'tasks': hashlib.sha256(tasks.read_bytes()).hexdigest(),
        'probe': visible_evidence(behavior), 'representative_task': behavior.get('representative_task')})


def validate(value, behavior, calibration):
    environment_review.validate(value, protocol=PROTOCOL)
    expected = sorted(r['index'] for r in behavior['trajectories'])
    if sorted(r['index'] for r in value['episodes']) != expected:
        raise ValueError('Review must assess every supplied probe episode exactly once')
    if value['verdict'] == 'pass':
        feedback = learning_signal_feedback(behavior['summary'], len(expected), require_variation=False, representative=True)
        if feedback:
            raise ValueError('Cannot accept: '+feedback)
        if calibration is not None and calibration.get('state') != 'ready':
            raise ValueError('Unresolved runtime verifier calibration cannot pass')
    return value


def verify_acceptance(run, item, result, config):
    """Admission and final assembly use the SAME evidence-bound pass contract."""
    if not enabled(config):
        return
    record = result.get('review_acceptance') or {}
    def load(relative):
        path = run.root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(run.out.resolve()):
            raise ValueError('Review acceptance must refer to immutable candidate artifacts')
        return json.loads(path.read_text())
    report = load(record.get('report', ''))
    behavior = load(record.get('probe', ''))
    review = validate(report['review'], behavior, result.get('semantic_calibration'))
    if report.get('protocol') != PROTOCOL or review['verdict'] != 'pass' or review != result.get('review'):
        raise ValueError('Candidate has no matching independent Reviewer pass')
    source, tasks = (run.root / result[k] for k in ('source', 'checked_tasks'))
    for path in (source, tasks):
        if path.is_symlink() or not path.resolve().is_relative_to(run.out.resolve()):
            raise ValueError('Candidate artifacts escape their run')
    current = binding(world_spec.packet(item, verifier_contract=config.get('verifier_contract')),
                      source.read_text(), tasks, behavior)
    if report.get('binding') != current or record.get('binding') != current:
        raise ValueError('Code/Task/specification/probe changed after Reviewer acceptance')


def review(run, item, source, output, quality, config, *, scope, behavior, calibration,
           previous_findings, implementation_notes, target_evidence=None):
    if behavior is None:
        raise ValueError('Reviewer session requires actual current-policy probe evidence')
    seconds = min(config['reviewer']['timeout_seconds'], scope.remaining())
    review_config = {**config, 'model': config['reviewer'].get('model', config['model'])}
    started = time.monotonic()
    private = run.root / '.service/world_reviewers' / item['environment']
    inputs = private / 'inputs' / str(time.time_ns())
    world = inputs / item['environment']
    world.mkdir(parents=True)
    (world / 'environment.py').write_text(source)
    specification = world_spec.packet(item, verifier_contract=config.get('verifier_contract'))
    write_json(inputs / 'contract.json', specification)
    projected = visible_evidence(behavior)
    task = behavior.get('representative_task')
    records = [json.loads(p.read_text()) for p in sorted((output / 'construction/generated').glob('*.json'))
               if p.name != 'quality.json']
    records = [r for r in records if r.get('state') == 'ready' and 'row' in r]
    if task is None:
        task = next(r['row']['spec'] for r in records if r['row']['spec']['id'] == behavior['task_id'])
    if task['id'] != behavior['task_id'] or task['environment'] != behavior['environment']:
        raise ValueError('Representative Task and probe identities differ')
    task_index = []
    for number, record in enumerate(records):
        relative = f'tasks/task_{number:02d}.json'
        write_json(inputs / relative, record)
        spec = record['row']['spec']
        task_index.append({'id': spec['id'], 'request': spec['request'], 'path': '/reports/'+relative,
                           'representative': spec['id'] == task['id']})
    write_json(inputs / 'tasks.json', task_index)
    write_json(inputs / 'representative_task.json', task)
    write_json(inputs / 'previous_findings.json', previous_findings)
    write_json(inputs / 'calibration.json', calibration)
    episodes = []
    for row in projected['trajectories']:
        path = f"episode_{row['index']:02d}.json"
        fields = ('index', 'events', 'final_state', 'reward', 'passed', 'scoring', 'grading', 'termination', 'error', 'interaction_seconds')
        write_json(inputs / path, {k: row.get(k) for k in fields})
        episodes.append({'index': row['index'], 'path': '/reports/'+path,
                         'interaction': interaction_summary(row),
                         **{k: row.get(k) for k in ('reward', 'termination', 'error')}})
    if target_evidence is not None:
        write_json(inputs / 'linked_dev.json', target_evidence)
    write_json(inputs / 'summary.json', {'checks': quality, 'probe': projected['summary'], 'episodes': episodes,
        'execution': projected.get('execution', {}),
        'checked_tasks': '/reports/tasks.json', 'representative_task': '/reports/representative_task.json',
        'previous_findings': '/reports/previous_findings.json', 'calibration': '/reports/calibration.json',
        'linked_dev': '/reports/linked_dev.json' if target_evidence is not None else None,
        'implementation_notes': implementation_notes, 'seconds': seconds})
    cancelled, done = threading.Event(), threading.Event()
    timer = threading.Timer(seconds, cancelled.set)
    timer.daemon = True
    def watch_parent():
        while not done.wait(.25):
            if scope.cancelled.is_set():
                cancelled.set()
                return
    watcher = threading.Thread(target=watch_parent, daemon=True)
    token, used = secrets.token_urlsafe(32), []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.connection.settimeout(5)
            if self.path != '/review' or self.headers.get('Authorization') != 'Bearer '+token:
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 100000 or used or cancelled.is_set():
                    raise ValueError('Replay unavailable: consumed allowance, invalid size or expired deadline')
                value = json.loads(self.rfile.read(size))
                if set(value) != {'replay_code'}:
                    raise ValueError('Only one isolated replay is allowed')
                used.append(True)
                from .review_execution import replay
                value = replay(run, output, task, value['replay_code'],
                               timeout=min(40, seconds-(time.monotonic()-started)))
            except Exception as error:
                value = {'state': 'unavailable', 'error': f'{type(error).__name__}: {error}'}
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    prompt = ('Review the CURRENT environment, read /tools/guide.md then /reports/contract.json and /reports/summary.json. '
              f'Complete all three dimensions and ALL {len(episodes)} episodes in one report. '
              'For EACH episode assess both contractual outcome and ending, including after a policy failure. '
              f'You have at most {int(seconds)} seconds INCLUDING reads, optional replay and formatting. '
              'Inputs are read-only. Do not implement or explore; one CPU contrast at most. '
              'Return JSON only, with explicit verdict and repair route; all supported blockers together.')
    if config.get('verifier_contract') == 'final_binary_v1':
        prompt += (' This is final_binary_v1: ONE complete-goal boolean verdict, programmatic-first. '
                   'Review the success condition itself against the actual user goal, not merely implementation fidelity. '
                   'Reject setup-only success, query-only success for an action task, nonempty but wrong answers, '
                   'optional extra obligations or reliance on unrelated simulator reporting. No partial credit or '
                   'intermediate component/weight/dependency structure is permitted. Check whether LLM judging is '
                   'actually necessary; exact state/amount/file checks should normally be code. Judge failures are '
                   'unavailable evidence, never a negative student label. Keep the same bounded review and two routes.')
    timer.start()
    watcher.start()
    thread.start()
    try:
        for correction in range(2):
            remaining = seconds-(time.monotonic()-started)
            if remaining <= 0 or cancelled.is_set():
                raise TimeoutError('Independent review deadline exhausted; no acceptance')
            result = world_agent.run(run, world, inputs, private, review_config, prompt=prompt,
                tool_url=f'http://127.0.0.1:{server.server_port}/review', tool_token=token,
                timeout=remaining, cancel_event=cancelled, role='reviewer')
            try:
                value = validate(json.loads(result['final_text']), behavior, calibration)
            except (ValueError, TypeError, KeyError) as error:
                if correction:
                    raise ValueError('Reviewer did not produce a valid complete verdict') from error
                prompt = ('Correct your CURRENT review JSON only, using the same evidence, findings and original deadline. '
                          'No new review, replay allowance or semantic retry. Validation error: '+str(error))
                continue
            tasks = output / 'construction/generated/tasks.jsonl'
            fingerprint = binding(specification, source, tasks, behavior)
            receipt = {'protocol': PROTOCOL, 'binding': fingerprint, 'review': value,
                       'session_id': result['session_id'], 'seconds': time.monotonic()-started,
                       'model': review_config['model'],
                       'reasoning_effort': review_config['reasoning_effort'],
                       'timeout_seconds': seconds,
                       'replays': len(used)}
            write_json(output / 'review_acceptance.json', receipt)
            return value, {'binding': fingerprint, 'report': str((output / 'review_acceptance.json').relative_to(run.root)),
                           'probe': str((output / 'behavior_probe.json').relative_to(run.root))}
    finally:
        timer.cancel()
        done.set()
        cancelled.set()
        server.shutdown()
        thread.join(timeout=45)
        server.server_close()
        watcher.join(timeout=1)
