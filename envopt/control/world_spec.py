"""Planner-owned specifications; implementation workers never receive Dev traces."""
from copy import deepcopy
import hashlib
import json

PROTOCOL = 'persistent_world_v1'
FIELDS = ('objective', 'state', 'tools', 'interaction', 'verification', 'variations')


def validate(value, *, verifier_contract=None):
    fields = {*FIELDS, 'examples'}
    if verifier_contract in ('planned_rubric_v1', 'outcome_rubric_v1'):
        fields.add('rubric')
    elif verifier_contract not in (None, 'final_binary_v1'):
        raise ValueError('Unknown verifier contract')
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError('specification needs exactly: ' + ', '.join(sorted(fields)))
    if 'rubric' in fields:
        if __package__.startswith('envopt.'):
            from ..generation.outcome_rubric import validate_plan
        else:
            from generation.outcome_rubric import validate_plan
        validate_plan(value['rubric'], verifier_contract)
    for name in FIELDS:
        if name == 'verification' and verifier_contract == 'final_binary_v1':
            if __package__.startswith('envopt.'):
                from ..generation.final_verifier import validate_plan
            else:
                from generation.final_verifier import validate_plan
            validate_plan(value[name])
            continue
        if not isinstance(value[name], str) or not value[name].strip() or len(value[name]) > 8000:
            raise ValueError(f'specification.{name} must be a concrete, bounded description')
    if len(json.dumps(value, ensure_ascii=False)) > 16000:
        raise ValueError('Keep one world specification within 16000 characters; use a focused family, not a benchmark narrative')
    examples = value['examples']
    if (not isinstance(examples, list) or not 2 <= len(examples) <= 6
            or any(not isinstance(e, dict) or set(e) != {'kind', 'request', 'expected'}
                   or e['kind'] not in ('success', 'failure', 'recovery')
                   or any(not isinstance(e[k], str) or not e[k].strip() or len(e[k]) > 3000
                          for k in ('request', 'expected')) for e in examples)
            or not {'success', 'failure'} <= {e['kind'] for e in examples}):
        raise ValueError('Give 2–6 fresh scenario examples, including success and failure, with request and expected behavior')
    return value


def packet(item, *, verifier_contract=None):
    """Explicit allowlist: no strategy, target references, benchmark or RL corpus."""
    return {'protocol': PROTOCOL, 'environment': item['environment'],
            'specification': deepcopy(validate(item.get('specification'), verifier_contract=verifier_contract)),
            'sampling': deepcopy(item['sampling']),
            'framework_examples': list(item.get('examples') or [])}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_config(value):
    if not isinstance(value, dict) or value.get('protocol') != PROTOCOL:
        raise ValueError('Unknown world-agent protocol')
    if value.get('model') not in ('gpt-6.1-terra', 'gpt-5.5', 'gpt-5.6-luna') or value.get('reasoning_effort') != 'high':
        raise ValueError('World authors require a supported model with high effort')
    if value.get('verifier_contract') not in (None, 'planned_rubric_v1', 'outcome_rubric_v1', 'final_binary_v1'):
        raise ValueError('Unknown world verifier contract')
    if value.get('semantic_calibration') not in (None, 'runtime_rubric_v1', 'runtime_verifier_v1'):
        raise ValueError('Unknown semantic calibration protocol')
    if value.get('semantic_calibration') == 'runtime_rubric_v1' and value.get('verifier_contract') not in ('planned_rubric_v1', 'outcome_rubric_v1'):
        raise ValueError('Semantic calibration requires the planned rubric contract')
    if ((value.get('semantic_calibration') == 'runtime_verifier_v1') !=
            (value.get('verifier_contract') == 'final_binary_v1')):
        raise ValueError('Final binary verification requires matching runtime_verifier_v1 calibration')
    if value.get('target_review') not in (None, 'linked_dev_v1'):
        raise ValueError('Unknown world target-review protocol')
    probe = value.get('behavior_probe')
    if probe is not None and (not isinstance(probe, dict) or probe.get('protocol') != 'behavior_probe_v1'
            or set(probe) - {'require_reward_variation'} != {'protocol', 'samples', 'concurrency'}
            or type(probe.get('require_reward_variation', False)) is not bool
            or any(type(probe[k]) is not int or probe[k] < 1 for k in ('samples', 'concurrency'))):
        raise ValueError('Behavior probe needs a protocol, samples per Task and global episode concurrency')
    reviewer = value.get('reviewer')
    if reviewer is not None:
        if (not isinstance(reviewer, dict) or set(reviewer) - {'model'} != {'protocol', 'timeout_seconds'}
                or reviewer.get('protocol') != 'world_review_session_v1'
                or reviewer.get('model', value['model']) not in
                    ('gpt-6.1-terra', 'gpt-6.1-sol')
                or type(reviewer.get('timeout_seconds')) is not int or not 30 <= reviewer['timeout_seconds'] <= 600
                or probe is None):
            raise ValueError('Reviewer session requires behavior probes and a 30–600 second shared review deadline')
    for key in ('timeout_seconds', 'max_reviews', 'max_checks', 'max_selected_environments'):
        if type(value.get(key)) is not int or value[key] < 1:
            raise ValueError(f'World-agent {key} must be a positive integer')
    if value['max_selected_environments'] * 10 < 96:
        raise ValueError('Selected environment capacity cannot deliver 96 Tasks')
    return value
