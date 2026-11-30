"""A small shared evidence packet, sourced only from published Dev cases."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy


def review_packet(root, item, definitions, max_chars=24000):
    """Bound linked public evidence without another model call or review stage."""
    value = packet(root, item, definitions)
    size = lambda v: len(json.dumps(v, ensure_ascii=False))
    if size(value) <= max_chars:
        return value
    compact = deepcopy(value)
    compact['excerpt_only'] = True
    compact['interpretation'] += ' Excerpts may omit tools/history: omissions are not evidence of absent mechanisms. Report only supported material contradictions, not coverage guesses.'
    for case in compact['cases']:
        messages = case.get('messages', [])
        positions = sorted(set(range(min(2, len(messages)))) | set(range(max(2, len(messages)-4), len(messages))))
        case['messages'] = [{'position': i, 'excerpt': json.dumps(messages[i], ensure_ascii=False)[:1200]} for i in positions]
        case['tools'] = [{'name': t.get('function', t).get('name'),
                          'schema_excerpt': json.dumps(t, ensure_ascii=False)[:1200]} for t in case.get('tools', [])[:6]]
        case['excerpt_only'] = True
    while len(compact['cases']) > 1 and size(compact) > max_chars:
        compact['cases'].pop()
    if size(compact) > max_chars:
        compact['requirements'] = [{'id': r['id'], 'requirement': r['requirement'][:600]} for r in compact['requirements'][:8]]
    for case in compact['cases']:
        while case['tools'] and size(compact) > max_chars:
            case['tools'].pop()
        while len(case['messages']) > 2 and size(compact) > max_chars:
            case['messages'].pop(2)
    return compact


def packet(root, item, definitions):
    from evolution.inspect_context import Context

    refs = item.get('target', {}).get('evidence')
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 3
            or any(not isinstance(ref, dict) or set(ref) != {'checkpoint', 'id'}
                   or any(not isinstance(ref[k], str) or not ref[k] for k in ref) for ref in refs)):
        raise ValueError(f"{item['environment']}: target.evidence needs 1–3 published Dev checkpoint/id references")
    selected = set(item['target']['capabilities'])
    members = {tid for c in definitions['capabilities'] if c['id'] in selected for tid in c['task_ids']}
    context, cases, seen = Context(root), [], set()
    for ref in refs:
        key = (ref['checkpoint'], ref['id'])
        if key in seen:
            raise ValueError('Do not repeat target evidence references')
        seen.add(key)
        case = context.case(*key)
        if case['case_reference']['case_id'] not in members:
            raise ValueError('Target evidence must belong to an associated fixed-Dev requirement group')
        public = {k: case[k] for k in ('id', 'benchmark', 'category', 'tools', 'messages', 'passed',
                                      'reward', 'termination', 'case_reference') if k in case}
        timing = {k: deepcopy(case['bench_specific'][k]) for k in (
            'tool_visibility', 'interaction_protocol', 'policy_input_format', 'recording_limitations')
            if k in case.get('bench_specific', {})}
        if timing:
            public['bench_specific'] = timing
        cases.append(public)
    value = {'format': 'envopt.target_evidence.v1', 'cases': cases,
             'requirements': [{'id': c['id'], 'requirement': c['requirement']}
                              for c in definitions['capabilities'] if c['id'] in selected],
             'interpretation': 'Public instructions and tool schemas constrain a claimed matching mechanism; '
                'agent actions and failure explanations are observations, not additional rules. '
                'Construct fresh instances, not copies of these cases. A hypothesis is not a reward condition.'}
    value['sha256'] = hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return value
