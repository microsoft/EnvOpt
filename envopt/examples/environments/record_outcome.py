"""Small outcome-first contract; auxiliary explanation cannot replace execution."""
import random

from generation.environment import Environment, Episode, tool
from generation.core import Result
from generation.outcome_rubric import OutcomeRubric

CRITERIA = {'explanation': 'Communicate that the requested record is now high priority after actually updating it. Accept equivalent wording; judge only this requested result, not incidental commentary.'}
REQUIRES = {'explanation': ['priority_updated']}


class RecordEpisode(Episode):
    @tool('Set a record priority.', {'properties': {'record_id': {'type': 'string'},
          'priority': {'type': 'string', 'enum': ['normal', 'high']}}, 'required': ['record_id', 'priority']})
    def set_priority(self, record_id, priority):
        if record_id not in self.state:
            return Result(False, error='Unknown record; no change made')
        self.state[record_id] = priority
        return {'record_id': record_id, 'priority': priority}


class RecordOutcome(Environment):
    def make_task(self, seed, parameters):
        identity = 'r'+str(random.Random(seed).randint(10000, 99999))
        return {'request': f'Set record {identity} to high priority, leave other records unchanged, and tell me the result.',
                'payload': {'record_id': identity}}

    def start(self, task):
        return RecordEpisode({task.payload['record_id']: 'normal', 'unrelated': 'normal'},
                             instructions='Use tools for actual changes. Report the requested result.')

    def check(self, task, state, trace):
        return OutcomeRubric(components={'priority_updated': state[task.payload['record_id']] == 'high'},
            criteria=CRITERIA, requires=REQUIRES, guards={'other_records_unchanged': state['unrelated'] == 'normal'},
            references={'explanation': {'record': task.payload['record_id'], 'actual_priority': state[task.payload['record_id']]}})

    def validate(self, reference):
        task = self.sample('check', reference, 1, {})
        episode = self.reset(task)
        try:
            assert not episode.execute('agent', 'set_priority', {'record_id': 'absent', 'priority': 'high'}).ok
            assert not self.assess(task, episode, {}).bounds()[1].passed
        finally:
            episode.close()

    def validate_interaction(self, probe):
        identity = probe.observe()['messages'][1]['content'].split()[2]
        probe.say('agent', 'Done, the record is high priority.')
        probe.expect('A claim without the actual update earns no credit', passed=False, reward=0)
        probe.fresh()
        probe.call('agent', 'set_priority', {'record_id': 'absent', 'priority': 'high'}, ok=False)
        probe.call('agent', 'set_priority', {'record_id': identity, 'priority': 'high'})
        probe.say('agent', 'The requested record is now high priority. No issue occurred after the successful update.')
        probe.expect('Lawful recovery and scoped result wording', passed=True, reward=1)
        probe.fresh()
        probe.call('agent', 'set_priority', {'record_id': identity, 'priority': 'high'})
        probe.say('agent', 'The requested record is still normal priority; it was not changed.')
        probe.expect('Incorrect explanation cannot erase the real result component', passed=False, reward=0.5)


def build():
    return RecordOutcome()
