"""Opt-in waits that retry the same stage after transient API outages."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from urllib.request import urlopen

from .workspace import now, write_json

PERMANENT = ('insufficient_quota', 'billing_hard_limit', 'authentication',
             'invalid_api_key', 'policy_violation', 'content_policy', 'providerrefusal')
TRANSIENT = ('apiunavailable', 'api unavailable', 'rate_limit', 'too many requests', 'timed out',
             'timeout', 'no completed turn', 'unavailable episodes', 'calibration api failed',
             'connection reset', 'connection aborted', 'connection refused',
             'connection closed by', 'remote connection closed', 'remote ssh connection closed')


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def enabled(run):
    return bool(read(run.root / '.service/service_retry_policy.json', {}).get('enabled'))


def check_holds(run):
    hold = read(run.root / '.service/operator_hold.json', {})
    policy = read(run.root / '.service/service_retry_policy.json', {})
    if (hold.get('active') or hold.get('hold') or hold.get('state') in ('held', 'active', 'stopped')
            or not policy.get('enabled')):
        raise RuntimeError('Run is on hold or service recovery is disabled')


def transient_message(message):
    text = str(message).lower()
    from .request_failures import request_error
    if request_error(text) is not None:
        return False
    return not any(x in text for x in PERMANENT) and any(x in text for x in TRANSIENT)


def retryable_result(result):
    if result.get('state') != 'unavailable':
        return False
    from .request_failures import request_error
    errors = [result.get('error', '')]
    errors += [h.get('feedback', {}).get('error', '') for h in result.get('history', [])]
    if result.get('request_error') or any(request_error(error) for error in errors):
        return False
    if result.get('review') or result.get('route') == 'planner':
        return False
    evidence = [result.get('error', '')]
    evidence += [h.get('feedback', {}).get('error', '') for h in result.get('history', [])]
    return (result.get('failure_kind') in ('review_unavailable', 'world_author')
            and any(transient_message(x) for x in evidence))


def can_retry_candidate(run, index, turn, result):
    if not retryable_result(result) or result.get('failure_kind') != 'review_unavailable':
        return False
    directory = run.out / f'generation/{index:03d}/passes/{turn["index"]:02d}' / result['environment']
    from .request_failures import candidate_request_error
    if candidate_request_error(directory, result) is not None:
        return False
    history = read(directory / 'tool_history.json', [])
    if not history or history[-1].get('stage') not in ('contract_review', 'service'):
        return False
    report = history[-1].get('report', '')
    if not report.startswith('/reports/') or '..' in Path(report).parts:
        return False
    submission = directory / Path(report.removeprefix('/reports/')).parent
    return read(submission / 'construction/generated/quality.json', {}).get('state') == 'ready'


def acceptance_wave_retries(run, index, turn, *, enough_tasks=False):
    """Retry a wave only when every active candidate was blocked by the API."""
    from . import stage_budget
    bounded = stage_budget.fixed(run)
    if bounded and enough_tasks:
        return []
    retries = [r for r in turn['results'] if can_retry_candidate(run, index, turn, r)]
    if bounded:
        active = {item['environment'] for item in turn['plan']['items'] if item['action'] != 'pause'}
        if not active or {r['environment'] for r in retries} != active:
            return []
    return retries


def retryable_failure(run, error):
    if isinstance(error, (KeyboardInterrupt, SystemExit)) or not enabled(run):
        return False
    from . import stage_budget
    if isinstance(error, stage_budget.StageBudgetExhausted) or type(error).__name__ == 'StageBudgetExhausted':
        return False
    from .distribution import ConstructionBudgetExhausted
    if isinstance(error, ConstructionBudgetExhausted) and error.reason != 'time_budget':
        return False
    if any(x in str(error).lower() for x in PERMANENT):
        return False
    state = run.meta['evolution']
    journal = read(run.out / f"generation/{state['completed']:03d}/construction.json", {})
    if stage_budget.fixed(run):
        final = stage_budget.saved(run, 'finalization')
        if final and time.time() >= final['deadline_epoch']:
            return False
        if journal and time.time() >= journal['deadline_epoch'] and not journal.get('tasks'):
            return False
    if state.get('phase') not in ('planning', 'generating', 'generation_paused', 'api_waiting'):
        return False
    latest = journal.get('passes', [])[-1:]
    unavailable = any(retryable_result(r) for p in latest for r in p.get('results', []))
    if type(error).__name__ == 'RuntimeError' and not transient_message(error):
        return False
    return unavailable and (type(error).__name__ in
        ('PlanningBlocked', 'TimeoutError', 'PlannerBudgetExhausted', 'ConstructionBudgetExhausted',
         'GenerationPaused', 'APIUnavailable', 'RuntimeError'))


def health():
    from lab.runtime.api_proxy import healthy
    return {'ok': healthy()}


def wait(run, error, *, deadline_epoch=None):
    """Stay alive in a visible, cancellable cooldown, without retaining GPUs."""
    check_holds(run)
    path = run.root / '.service/api_wait.json'
    previous = read(path, {})
    count = previous.get('attempt', 0) + 1
    delay = min(300, 60 * 2 ** min(count - 1, 3)) + random.uniform(0, 15)
    until = time.time() + delay
    record = {'protocol': 'durable_service_retry_v1', 'state': 'waiting', 'at': now(),
              'pid': os.getpid(), 'iteration': run.meta['evolution']['completed'],
              'attempt': count, 'not_before_epoch': until, 'error_type': type(error).__name__,
              'reason': str(error)[:2000]}

    def budget_due():
        from . import stage_budget
        if deadline_epoch is not None:
            stage_budget.remaining(deadline_epoch, 'service_wait')
        if not stage_budget.fixed(run):
            return False
        final = stage_budget.saved(run, 'finalization')
        if final:
            stage_budget.remaining(final['deadline_epoch'], 'finalization')
            return False
        journal = read(run.out / f"generation/{record['iteration']:03d}/construction.json", {})
        if deadline_epoch is None and journal and time.time() >= journal['deadline_epoch']:
            if not journal.get('tasks'):
                raise stage_budget.StageBudgetExhausted('Construction deadline exhausted with no accepted Tasks')
            return True
        return False

    def finish():
        record.update(state='retry_due', heartbeat_at=now())
        write_json(path, record)
        return record
    write_json(path, record)
    evolution = deepcopy(run.meta['evolution'])
    evolution['phase'] = 'api_waiting'
    run.note(evolution=evolution, phase='waiting')
    print(f'API_WAIT iteration={record["iteration"]} retry={count} cooldown={delay:.1f}s', flush=True)
    next_heartbeat = 0
    while time.time() < until:
        check_holds(run)
        if budget_due():
            return finish()
        if time.time() >= next_heartbeat:
            record['heartbeat_at'] = now()
            write_json(path, record)
            next_heartbeat = time.time() + 15
        time.sleep(min(1, max(0, until - time.time())))
    while True:
        check_holds(run)
        if budget_due():
            return finish()
        try:
            if health()['ok']:
                break
            raise RuntimeError('Local API proxy is unavailable')
        except (OSError, ValueError, RuntimeError) as failed:
            record.update(heartbeat_at=now(), local_adapter_error=type(failed).__name__)
            write_json(path, record)
            for _ in range(30):
                check_holds(run)
                if budget_due():
                    return finish()
                time.sleep(1)
    return finish()


def grant_time(run, recovery):
    """Record a same-stage retry and extend the construction deadline when configured."""
    from .resume import controller_owner, require_quiescent
    if controller_owner(run) != os.getpid():
        raise ValueError('Service recovery must own the original controller lock')
    require_quiescent(run)
    check_holds(run)
    n = run.meta['evolution']['completed']
    path = run.out / f'generation/{n:03d}/construction.json'
    journal = read(path)
    prior = journal['deadline_epoch']
    sessions = list((run.root / f'notes/planning/{n:03d}').glob('**/session.json'))
    sessionpath = max(sessions, key=lambda p: p.stat().st_mtime) if sessions else None
    session = read(sessionpath, {}) if sessionpath else {}
    policy = read(run.root / '.service/service_retry_policy.json', {})
    deadline_policy = policy.get('construction_deadline_policy', 'additive')
    if deadline_policy not in ('additive', 'fixed_v1'):
        raise ValueError('Unknown authorized construction deadline policy')
    seconds = (0 if deadline_policy == 'fixed_v1'
               else max(7200, int(time.time() - prior) + 7200))
    effective = prior + seconds
    root = run.root / '.service/service_recovery'
    receipt = root / f'{run.root.name}-{n:03d}-{time.time_ns()}.json'
    before = {str(path.relative_to(run.root)): digest(path)}
    if sessionpath:
        before[str(sessionpath.relative_to(run.root))] = digest(sessionpath)
    value = {'at': now(), 'consumed': True,
             'state': 'retry_preserved_deadline' if seconds == 0 else 'time_grant_consumed',
             'construction_deadline_policy': deadline_policy, 'run': str(run.root),
             'iteration': n, 'original_session_id': session.get('session_id'),
             'prior_deadline_epoch': prior, 'effective_deadline_epoch': effective,
             'additional_seconds': seconds, 'before_sha256': before,
             'original_planner_deadline_epoch': session.get('deadline_epoch'),
             'candidate_starts': journal['candidate_starts'], 'retained_accepted_tasks': len(journal['tasks']),
             'service_wait': deepcopy(recovery)}
    write_json(receipt, value)
    grant = {k: value[k] for k in ('at', 'prior_deadline_epoch', 'effective_deadline_epoch', 'additional_seconds')}
    grant['receipt'] = str(receipt)
    if sessionpath:
        grant.update(planner_output=str(sessionpath.parent.relative_to(run.root)),
                     planner_session_sha256=before[str(sessionpath.relative_to(run.root))],
                     original_planner_deadline_epoch=session.get('deadline_epoch'))
    journal['deadline_epoch'] = effective
    if seconds:
        journal.setdefault('operator_time_grants', []).append(grant)
    journal.setdefault('service_recoveries', []).append({
        'at': now(), 'receipt': str(receipt), 'mode': 'automatic_same_assignment_retry'})
    write_json(path, journal)
    if sessionpath and digest(sessionpath) != before[str(sessionpath.relative_to(run.root))]:
        raise ValueError('Planner session changed during service recovery')
    return str(receipt)
