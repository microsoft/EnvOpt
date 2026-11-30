"""Small author-written contract checks through the actual Episode interface.

This is a CPU test harness, not a teacher/student rollout or security sandbox.
It records real operations; reviewers still check semantic validity of scripts.
"""
from copy import deepcopy
import json

from .environment import (checked_user_context, fingerprint, scripted_reply,
                          user_prompt, user_tools, agent_prompt, agent_tools, END_DIALOGUE)
from .core import Done, Result, call_record
from .lifecycle import (EXPLICIT, CUTOFF_ZERO, USER_PROTOCOLS, end_message,
                        public_trace, finalize_score)
from .rubric import Rubric
from .final_verifier import FinalJudge


class InteractionCheckError(ValueError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.interaction_evidence = evidence


class InteractionProbe:
    def __init__(self, environment, task, *, max_turns=32, user_end_protocol='legacy'):
        self._environment, self._task = environment, task
        self._max_turns = max_turns
        if user_end_protocol not in USER_PROTOCOLS:
            raise ValueError('Unknown user lifecycle protocol')
        self._user_protocol = user_end_protocol
        self._checks = []
        self._episode = None
        self.fresh()

    @property
    def checks(self):
        return deepcopy(self._checks)

    def fresh(self):
        """Start an independent branch of the same concrete Task."""
        if self._episode is not None:
            self._episode.close()
        self._episode = self._environment.reset(self._task)
        self._messages = [{'role': 'system', 'content': agent_prompt(self._episode, self._user_protocol)},
                          {'role': 'user', 'content': self._task.request}]
        self._events = [{'kind': 'message', 'actor': 'user', 'message': deepcopy(self._messages[-1])}]
        self._user_messages = []
        self._user_context = None
        self._turns, self._user_calls, self._user_turn, self._done = 0, 0, False, False
        self._termination = None

    def observe(self, actor='agent'):
        if actor not in ('agent', 'user'):
            raise ValueError('Unknown actor')
        result = {'messages': deepcopy(self._messages),
                  'tools': agent_tools(self._episode, self._user_protocol) if actor == 'agent' else self._episode.tools(actor)}
        if actor == 'user':
            if not self._user_turn:
                raise ValueError('User facts are available only during a real user turn')
            result['context'] = deepcopy(self._user_context)
            result['messages'] = deepcopy(self._user_messages)
            result['tools'] = user_tools(self._episode, self._user_protocol)
        return result

    def _advance(self, actor):
        if self._done or actor not in ('agent', 'user') or (actor == 'user') != self._user_turn:
            raise ValueError('Action violates the actual agent/user turn or termination boundary')
        if actor == 'agent':
            self._turns += 1
            if self._turns > self._max_turns:
                raise ValueError('Contract path exceeds the configured agent-turn budget')

    def call(self, actor, name, arguments, *, ok=True):
        """Execute a real tool, assert its outcome and preserve rejection semantics."""
        self._advance(actor)
        if type(ok) is not bool:
            raise ValueError('Expected tool outcome must be boolean')
        if actor == 'user':
            self._user_calls += 1
            if self._user_calls > 8:
                raise ValueError('Contract path exceeds the user tool budget')
        identity = f'check_{len(self._episode.calls)}'
        request = {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': identity, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
        self._events.append({'kind': 'message', 'actor': actor, 'visible_to_agent': actor == 'agent',
                             'message': deepcopy(request)})
        if actor == 'agent':
            self._messages.append(request)
        else:
            self._user_messages.append(deepcopy(request))
            if self._user_protocol == 'tool_v1' and name == END_DIALOGUE:
                if arguments or not ok:
                    raise ValueError('End dialogue needs no arguments and is not a business rejection')
                self._done = True
                self._termination = 'user_done'
                self._events.append({'kind': 'dialogue_end', 'actor': 'user'})
                return None
        if self._user_protocol == EXPLICIT and name == END_DIALOGUE:
            try:
                final = end_message([{'name': name, 'args': arguments}])
            except ValueError as exc:
                if actor != 'agent' or ok:
                    raise
                record = call_record(name, arguments, False, str(exc), actor)
                self._episode.calls.append(record)
                self._events.append({'kind': 'tool', **deepcopy(record)})
                self._messages.append({'role': 'tool', 'tool_call_id': identity, 'name': name,
                                       'content': Result(False, error=str(exc)).render()})
                return {'error': str(exc)}
            if not ok:
                raise ValueError('A valid explicit end is not a rejected business action')
            if actor == 'user':
                message = {'role': 'user', 'content': final}
                self._messages.append(message)
                self._events.append({'kind': 'message', 'actor': actor, 'visible_to_agent': True,
                                     'message': deepcopy(message)})
            self._done, self._termination = True, actor+'_done'
            self._events.append({'kind': 'dialogue_end', 'actor': actor, 'message_text': final})
            return None
        before = fingerprint(self._episode.snapshot())
        result = self._episode.execute(actor, name, arguments)
        self._events.append({'kind': 'tool', **deepcopy(self._episode.calls[-1])})
        if actor == 'agent':
            self._messages.append({'role': 'tool', 'tool_call_id': identity, 'name': name, 'content': result.render()})
        else:
            self._user_messages.append({'role': 'tool', 'tool_call_id': identity, 'name': name, 'content': result.render()})
        if not result.ok and before != fingerprint(self._episode.snapshot()):
            raise ValueError('A rejected tool mutated state')
        if result.ok != ok:
            raise ValueError(f'Expected {name}.ok={ok}, observed {result.ok}: {result.error}')
        return deepcopy(result.value) if result.ok else {'error': result.error}

    def say(self, actor, text):
        """Send a normal message; scripted user replies come from next_user itself."""
        self._advance(actor)
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Contract messages must be nonempty')
        if actor == 'user':
            self._user_messages.append({'role': 'assistant', 'content': text})
            self._events.append({'kind': 'message', 'actor': 'user', 'visible_to_agent': False,
                                 'message': {'role': 'assistant', 'content': text}})
            if text.strip() == '<done>' and self._user_protocol == 'legacy':
                self._done = True
                self._termination = 'user_done'
                return
        message = {'role': 'assistant' if actor == 'agent' else 'user', 'content': text}
        self._messages.append(message)
        self._events.append({'kind': 'message', 'actor': actor, 'visible_to_agent': True, 'message': deepcopy(message)})
        if actor == 'user':
            self._user_turn = False
            return
        context = checked_user_context(self._episode, deepcopy(self._messages))
        if context is not None:
            self._user_context = deepcopy(context)
            prompt = {'role': 'system', 'content': user_prompt(context, self._task.request, self._user_protocol)}
            if self._user_messages:
                self._user_messages[0] = prompt
            else:
                self._user_messages.append(prompt)
            self._user_messages.append({'role': 'user', 'content': text})
            self._user_turn, self._user_calls = True, 0
            return
        ending = self._episode.next_user(deepcopy(self._messages))
        followup = scripted_reply(ending)
        if followup is None:
            self._done = True
            self._termination = 'user_done' if self._user_protocol == EXPLICIT else 'agent_done'
            if self._user_protocol == EXPLICIT:
                if isinstance(ending, Done) and ending.text:
                    response = {'role': 'user', 'content': ending.text}
                    self._messages.append(response)
                    self._events.append({'kind': 'message', 'actor': 'user', 'visible_to_agent': True,
                                         'message': deepcopy(response)})
                self._events.append({'kind': 'dialogue_end', 'actor': 'user', 'source': 'script'})
        elif not isinstance(followup, str) or not followup.strip():
            raise ValueError('Scripted next_user must return nonempty text or None')
        else:
            response = {'role': 'user', 'content': followup}
            self._messages.append(response)
            self._events.append({'kind': 'message', 'actor': 'user', 'visible_to_agent': True, 'message': deepcopy(response)})

    def end(self, actor='user', message=None):
        """Stop with a public final message; no verifier-success prerequisite."""
        if self._user_protocol == EXPLICIT:
            self.call(actor, END_DIALOGUE, {'message': message})
        elif actor != 'user' or message is not None:
            raise ValueError('This historical protocol only supports user end() without a message')
        elif self._user_protocol == 'tool_v1':
            self.call('user', END_DIALOGUE, {})
        else:
            self.say('user', '<done>')

    def expect(self, label, *, passed, reward=None):
        """Compare the real programmatic verifier with a public-contract expectation."""
        if not isinstance(label, str) or not label.strip() or type(passed) is not bool:
            raise ValueError('Each check needs a public-requirement label and Boolean expected outcome')
        if reward is not None and (type(reward) not in (int, float) or not 0 <= reward <= 1):
            raise ValueError('An optional expected reward must be a finite number in [0,1]')
        if not self._turns:
            raise ValueError('Reset alone is not an interaction counterexample')
        trace = {'messages': deepcopy(self._messages), 'calls': deepcopy(self._episode.calls),
                 'events': deepcopy(self._events), 'answer': next((m.get('content') or '' for m in reversed(self._messages)
                      if m['role'] == 'assistant' and not m.get('tool_calls')), '')}
        trace = public_trace(trace, self._user_protocol)
        termination = self._termination or ('turn_limit' if self._turns >= self._max_turns else None)
        protocol = CUTOFF_ZERO if self._user_protocol == EXPLICIT else 'legacy'
        score = self._environment.assess(self._task, self._episode, trace)
        if isinstance(score, (Rubric, FinalJudge)):
            low, high = score.bounds()
            low_value = finalize_score(low.written(), termination, protocol)
            high_value = finalize_score(high.written(), termination, protocol)
            observed = {'semantic_pending': True, 'lower': low_value, 'upper': high_value,
                        'verification' if isinstance(score, FinalJudge) else 'rubric': score.written()}
            check = {'label': label, 'expected_passed': passed, 'observed': observed,
                     'trace': trace, 'agent_turns': self._turns}
            if reward is not None:
                check['expected_reward'] = reward
            self._checks.append(check)
            if (passed and not high_value['passed']) or (not passed and low_value['passed']):
                raise ValueError(f'{label}: expected completion is impossible under the programmatic checks')
            if reward is not None and not low_value['reward']-1e-9 <= reward <= high_value['reward']+1e-9:
                raise ValueError(f'{label}: expected reward is outside the programmatic bounds')
            return observed
        observed = finalize_score(score.written(), termination, protocol)
        check = {'label': label, 'expected_passed': passed, 'observed': observed,
                 'trace': trace, 'agent_turns': self._turns}
        if reward is not None:
            check['expected_reward'] = reward
        self._checks.append(check)
        if observed['passed'] is not passed:
            raise ValueError(f"{label}: expected passed={passed}, observed {observed['passed']}")
        if reward is not None and abs(observed['reward']-reward) > 1e-9:
            raise ValueError(f"{label}: expected reward={reward}, observed {observed['reward']}")
        return observed

    def close(self):
        if self._episode is not None:
            self._episode.close()


def run(environment, task, *, user_end_protocol='legacy'):
    probe = InteractionProbe(environment, task, user_end_protocol=user_end_protocol)
    try:
        environment.validate_interaction(probe)
        if {row['expected_passed'] for row in probe.checks} != {True, False}:
            raise ValueError('Provide a reachable successful path and a material incorrect-completion counterexample')
        return {'state': 'ready', 'task_id': task.id, 'checks': probe.checks,
                'semantic_pending': any(row['observed'].get('semantic_pending', False) for row in probe.checks),
                'scope': 'Author-written CPU checks; semantic expectations are unverified here and require independent review, not exhaustive proof or policy performance'}
    except Exception as error:
        raise InteractionCheckError(f'{type(error).__name__}: {error}', {
            'state': 'defect', 'task_id': task.id, 'checks': probe.checks,
            'trace': {'messages': deepcopy(probe._messages), 'calls': deepcopy(probe._episode.calls),
                      'events': deepcopy(probe._events)}}) from error
    finally:
        probe.close()
