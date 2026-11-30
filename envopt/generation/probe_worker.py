"""One policy episode in a networkless sandbox; model calls use a stdio relay."""
from contextlib import redirect_stdout
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from probe_execution import RequestScope, EpisodeBudgetExceeded
from .config import Config
from .environment import Task, load
from .episode import rollout
from .llm import Reply

WIRE = sys.stdout


def exchange(value):
    WIRE.write(json.dumps(value, ensure_ascii=False) + '\n')
    WIRE.flush()
    answer = json.loads(sys.stdin.readline())
    if answer.get('error'):
        if answer.get('kind') == 'budget':
            raise EpisodeBudgetExceeded(answer['error'])
        raise RuntimeError(answer['error'])
    return answer['value']


class Model:
    """Same chat/JSON caller interface as RL; purpose is only an audit label."""

    def __init__(self, role, config):
        self.role, self.config = role, SimpleNamespace(**config)

    def chat(self, messages, tools=None):
        return Reply(**exchange({'role': self.role, 'method': 'chat',
                                 'messages': messages, 'tools': tools or []}))

    def json(self, purpose, instructions, context):
        return exchange({'role': self.role, 'method': 'json', 'purpose': purpose,
                         'instructions': instructions, 'context': context})


def main():
    request = json.loads(Path('/input/request.json').read_text())
    with redirect_stdout(sys.stderr):
        task = Task.read(request['task'])
        environment = load(Path('/input/bank'), task.environment)
        scope = RequestScope(budgeted=True)
        exchange({'method': 'start'})
        scope.begin(request['seconds'])
        trace = rollout(environment, task, Model('policy', {}), Config(**request['config']),
                        user=Model('user', request['user']), judge=Model('judge', request['judge']),
                        interaction_scope=scope)
        row = asdict(trace)
        row.update(row.pop('meta'))
        row['interaction_seconds'] = scope.interaction_seconds
        WIRE.write(json.dumps({'result': row}, ensure_ascii=False) + '\n')
        WIRE.flush()


if __name__ == '__main__':
    main()
