"""Small, versioned contract for general environment review, not a task solver."""
from collections import Counter
from copy import deepcopy
import json

PROTOCOL = 'environment_contract_v4'
WORLD_PROTOCOL = 'world_contract_v2'
SESSION_PROTOCOL = 'world_review_session_v1'
DIMENSIONS = ('tool_consistency', 'information_access', 'interaction_progress', 'reward_alignment')
WORLD_DIMENSIONS = ('target_alignment', 'behavior_correctness')
SESSION_DIMENSIONS = (*WORLD_DIMENSIONS, 'training_readiness')


def validate(value, *, protocol=PROTOCOL):
    if protocol not in (PROTOCOL, 'world_contract_v1', WORLD_PROTOCOL, SESSION_PROTOCOL):
        raise ValueError('Unknown environment review protocol')
    dimensions = SESSION_DIMENSIONS if protocol == SESSION_PROTOCOL else WORLD_DIMENSIONS if protocol == WORLD_PROTOCOL else DIMENSIONS
    if not isinstance(value, dict):
        raise ValueError('Review must be a JSON object')
    checks = value.get('checks')
    if not isinstance(checks, dict) or set(checks) != set(dimensions):
        raise ValueError('Review checks must cover exactly: '+', '.join(dimensions))
    for name, check in checks.items():
        if (not isinstance(check, dict) or set(check) != {'status', 'reason'}
                or check['status'] not in ('clear', 'defect', 'not_applicable')
                or not isinstance(check['reason'], str) or not check['reason'].strip()
                or len(check['reason']) > 1600):
            raise ValueError(f'{name}: give status and one concise evidence-based reason')
    issues = value.get('issues')
    if not isinstance(issues, list):
        raise ValueError('Review issues must be a list')
    for issue in issues:
        if (not isinstance(issue, dict) or issue.get('dimension') not in dimensions
                or any(not isinstance(issue.get(k), str) or not issue[k].strip()
                       for k in ('location', 'requirement', 'evidence', 'fix'))):
            raise ValueError('Each issue needs dimension, location, requirement, evidence and minimal fix')
    defective = {name for name, check in checks.items() if check['status'] == 'defect'}
    if {issue['dimension'] for issue in issues} != defective:
        raise ValueError('Defect checks and actionable issues must agree')
    notes = value.get('notes', [])
    if not isinstance(notes, list) or len(notes) > 2 or any(not isinstance(n, str) for n in notes):
        raise ValueError('Use at most two brief nonblocking notes')
    if protocol == SESSION_PROTOCOL:
        if value.get('verdict') not in ('pass', 'fail') or value.get('route') not in ('accept', 'env_builder', 'planner'):
            raise ValueError('Give verdict pass/fail and route accept/env_builder/planner')
        if (value['verdict'] == 'pass') != (not issues) or (value['route'] == 'accept') != (not issues):
            raise ValueError('Only a complete review without blocking issues may pass/accept')
        if any(i.get('route') not in ('env_builder', 'planner') for i in issues):
            raise ValueError('Each blocking issue needs an explicit responsible route')
        if issues and value['route'] not in {i['route'] for i in issues}:
            raise ValueError('The next route must address at least one reported blocker')
        if any(c['status'] == 'not_applicable' for c in checks.values()):
            raise ValueError('All three review dimensions apply to a probed candidate')
        episodes = value.get('episodes')
        if (not isinstance(episodes, list) or any(not isinstance(e, dict) or set(e) != {'index', 'expected_passed', 'ending', 'reason'}
                or type(e.get('index')) is not int
                or e.get('ending') not in ('normal', 'policy_stall', 'environment_loop', 'uncertain')
                or e.get('expected_passed') is not None and type(e['expected_passed']) is not bool
                or not isinstance(e.get('reason'), str) or not e['reason'].strip() for e in episodes)):
            raise ValueError('Assess every probe episode with index, expected_passed (bool/null), ending (normal/policy_stall/environment_loop/uncertain), and concise evidence')
        if value['verdict'] == 'pass' and any(e['ending'] in ('environment_loop', 'uncertain') for e in episodes):
            raise ValueError('Environment-created loops or unresolved endings require a blocking issue, even when scores are correct')
        if value['verdict'] == 'pass' and any(e['expected_passed'] is None for e in episodes):
            raise ValueError('Unresolved outcome evidence cannot receive a complete acceptance pass')
    return value


def resolve_findings(review, verification, *, protocol=PROTOCOL):
    validate(review, protocol=protocol)
    decisions = verification.get('decisions') if isinstance(verification, dict) else None
    if (not isinstance(decisions, list) or len(decisions) != len(review['issues'])
            or any(not isinstance(d, dict) or type(d.get('issue')) is not int
                   or d.get('decision') not in ('confirmed', 'dismissed')
                   or not isinstance(d.get('reason'), str) or not d['reason'].strip()
                   for d in decisions)
            or sorted(d['issue'] for d in decisions) != list(range(len(review['issues'])))):
        raise ValueError('Verify every candidate issue exactly once with issue index, decision and reason')
    confirmed = {d['issue'] for d in decisions if d['decision'] == 'confirmed'}
    result = deepcopy(review)
    result['issues'] = [issue for i, issue in enumerate(review['issues']) if i in confirmed]
    kept_dimensions = {issue['dimension'] for issue in result['issues']}
    for dimension, check in result['checks'].items():
        if check['status'] == 'defect':
            kept = dimension in kept_dimensions
            reasons = [d['reason'] for d in decisions
                       if review['issues'][d['issue']]['dimension'] == dimension
                       and (d['decision'] == 'confirmed') == kept]
            prefix = 'Confirmed finding: ' if kept else 'Candidate finding was not confirmed: '
            check.update(status='defect' if kept else 'clear', reason=(prefix+'; '.join(reasons))[:1600])
    result['finding_verification'] = decisions
    return validate(result, protocol=protocol)


def _shape(value, path='', depth=0):
    """Structural variety without benchmark-specific names or embedding calls."""
    result = {f'{path}:{type(value).__name__}'}
    if depth > 5:
        return result
    if isinstance(value, dict):
        for key, item in value.items():
            result |= _shape(item, path+'/'+str(key), depth+1)
    elif isinstance(value, list):
        result.add(f'{path}:size:{0 if not value else 1 if len(value)==1 else 2}')
        for item in value:
            result |= _shape(item, path+'/*', depth+1)
    elif isinstance(value, bool) or value is None:
        result.add(f'{path}:value:{value}')
    return result


def select(records, limit=3):
    """Prefer distinct public setups, sampler branches and initial scoring states."""
    if len(records) <= limit:
        return records
    features = []
    for record in records:
        initial = record.get('initial_observation', {})
        spec = record['row']['spec']
        features.append(_shape(spec.get('payload', {})) | {
            'tools:'+json.dumps(initial.get('agent_tools', []), sort_keys=True),
            'user_tools:'+json.dumps(initial.get('user_tools', []), sort_keys=True),
            'interactive:'+str(initial.get('user_context') is not None),
            'initial_score:'+json.dumps(record.get('initial_score'), sort_keys=True),
        })
    frequency = Counter(feature for row in features for feature in row)
    chosen, covered, remaining = [], set(), set(range(len(records)))
    while remaining and len(chosen) < limit:
        index = max(remaining, key=lambda i: (sum(1/frequency[f] for f in features[i]-covered), -i))
        chosen.append(index)
        covered |= features[index]
        remaining.remove(index)
    return [records[i] for i in chosen]
