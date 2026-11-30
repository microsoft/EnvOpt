"""Execute one independently proposed contrast through public interaction tools."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from .environment import Task, load
from .interaction_checks import InteractionProbe


def main():
    request = json.loads(Path('/input/request.json').read_text())
    task = Task.read(request['task'])
    probe = InteractionProbe(load(Path('/input/bank'), task.environment), task,
                             user_end_protocol=request.get('user_end_protocol', 'legacy'))
    result = {}
    try:
        with redirect_stdout(sys.stderr):
            namespace = {'probe': probe}
            exec(compile(request['code'], '<independent-review>', 'exec'), namespace)
        result['state'] = 'completed'
    except Exception as error:
        result.update(state='incomplete', error=f'{type(error).__name__}: {error}')
    finally:
        result['checks'] = probe.checks
        probe.close()
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
