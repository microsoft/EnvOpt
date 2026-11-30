"""Classify concrete bad-request evidence without retrying or rewriting it."""
from copy import deepcopy
import json
from pathlib import Path
import re


def request_error(text):
    text = str(text or '')
    status = re.search(r'\bHTTP\s+(400|413|422)\b', text, re.IGNORECASE)
    if not status:
        return None
    context = any(word in text.lower() for word in (
        'context length', 'context_length', 'context window', 'context_window', 'max_model_len'))
    return {'status': int(status[1]), 'kind': 'context_length' if context else 'invalid_request',
            'error': text[:1200]}


def probe_request_error(behavior):
    rows = (behavior or {}).get('trajectories', [])
    if any(row.get('provider_refusals') for row in rows):
        return None
    return next((error for row in rows if (error := request_error(row.get('error')))), None)


def candidate_request_error(directory, result):
    """Use only the latest submitted evidence, never a superseded failed probe."""
    if result.get('failure_kind') == 'provider_refusal' or result.get('route') == 'planner':
        return None
    if result.get('request_error'):
        return result['request_error']
    direct = request_error(result.get('error'))
    if direct:
        return direct
    history = Path(directory) / 'tool_history.json'
    if not history.is_file():
        return None
    rows = json.loads(history.read_text())
    if not rows:
        return None
    latest = rows[-1]
    if latest.get('stage') == 'provider_refusal':
        return None
    report = latest.get('report', '')
    if not report.startswith('/reports/') or '..' in Path(report).parts:
        return None
    relative = Path(report.removeprefix('/reports/'))
    if relative.is_absolute():
        return None
    path = Path(directory) / relative.parent / 'behavior_probe.json'
    if not path.resolve().is_relative_to(Path(directory).resolve()):
        return None
    if not path.is_file() or path.is_symlink():
        return request_error(latest.get('error'))
    return probe_request_error(json.loads(path.read_text()))


def classify_candidate(directory, result):
    if result.get('state') != 'unavailable':
        return result
    error = candidate_request_error(directory, result)
    if error is None:
        return result
    return {**deepcopy(result), 'state': 'defect', 'failure_kind': 'invalid_request',
            'request_error': error, 'service_retry_pending': False,
            'error': 'Non-retryable request failure: ' + error['error'],
            'instruction': 'Do not resubmit the unchanged request or treat it as a student failure. '
                'Repair the request/target-preserving workload within the existing construction budget, '
                'or replace this candidate. Keep full history, model/context/output limits, goals and '
                'independent acceptance requirements unchanged.'}
