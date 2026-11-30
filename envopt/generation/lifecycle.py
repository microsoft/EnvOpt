"""Episode control is independent of task success and business tools.

The explicit protocol is opt-in for new profiles. Legacy recorded runs keep
their original wire format and reward semantics.
"""
from copy import deepcopy
import json

EXPLICIT = 'dialogue_v2'
CUTOFF_ZERO = 'cutoff_zero_v1'
USER_PROTOCOLS = ('legacy', 'tool_v1', EXPLICIT)
OUTPUT_PROTOCOLS = ('legacy', 'unfinished_zero_v1', CUTOFF_ZERO)
CUTOFFS = frozenset(('output_limit', 'turn_limit', 'time_budget', 'context_limit'))
END_DIALOGUE = '_envopt_end_dialogue'
END_TOOL = {'type': 'function', 'function': {'name': END_DIALOGUE,
    'description': 'End this conversation only when the requested work and necessary report are complete, or the user has genuinely declined or abandoned it. Giving information, approving an action or requesting follow-up is NOT completion. Never fabricate an effect or repair; report actual tool observations first.',
    'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}}


def end_tool():
    return {'type': 'function', 'function': {'name': END_DIALOGUE,
        'description': ('End the entire episode with your final public message. Use when you consider your work '
                        'finished or cannot continue. Ending is not a claim of verified success and earns no '
                        'credit by itself. Do not use for a question, consent, or a pending follow-up. '
                        'Call alone, without business tools in the same message.'),
        'parameters': {'type': 'object', 'properties': {'message': {'type': 'string', 'minLength': 1,
            'description': 'Final message visible to the other actor, including any actual result you need to report.'}},
            'required': ['message'], 'additionalProperties': False}}}


def end_message(calls):
    """Read normalized control calls; malformed agent calls may be rejected normally."""
    if not any(c['name'] == END_DIALOGUE for c in calls):
        return None
    if len(calls) != 1:
        raise ValueError('End dialogue must be a standalone call; no business actions were executed')
    args = calls[0]['args']
    if (not isinstance(args, dict) or set(args) != {'message'}
            or not isinstance(args['message'], str) or not args['message'].strip()):
        raise ValueError('End dialogue requires exactly one nonempty public message')
    return args['message']


def public_message(message):
    """Project a final control payload for grading, never for policy-token capture."""
    result = deepcopy(message)
    calls = result.get('tool_calls') or []
    if len(calls) == 1 and calls[0].get('function', {}).get('name') == END_DIALOGUE:
        try:
            text = end_message([{'name': END_DIALOGUE,
                                 'args': json.loads(calls[0]['function']['arguments'])}])
        except (KeyError, ValueError, TypeError):
            return result
        result.pop('tool_calls', None)
        result['content'] = text
    return result


def public_trace(trace, protocol):
    result = deepcopy(trace)
    if protocol == EXPLICIT:
        result['messages'] = [public_message(m) for m in result.get('messages', [])]
        for event in result.get('events', []):
            if isinstance(event.get('message'), dict):
                event['message'] = public_message(event['message'])
        result['answer'] = next((m.get('content') or '' for m in reversed(result['messages'])
                                if m['role'] == 'assistant' and not m.get('tool_calls')), '')
    return result


def finalize_score(scoring, termination, protocol):
    """Retain raw outcome evidence; a forced cutoff cannot earn training credit."""
    if protocol not in OUTPUT_PROTOCOLS:
        raise ValueError('Unknown episode output protocol')
    result = deepcopy(scoring)
    zero = protocol == CUTOFF_ZERO and termination in CUTOFFS
    zero |= (protocol == 'unfinished_zero_v1' and termination == 'output_limit'
             and not result['passed'])
    if zero:
        result.update(raw_reward=result['reward'], raw_passed=result['passed'],
                      reward=0.0, passed=False, output_budget_protocol=protocol)
    return result
