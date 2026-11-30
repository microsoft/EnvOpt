"""Calibrate authored contract witnesses with the actual semantic reward path."""
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy, deepcopy
import json
import inspect
from pathlib import Path
import threading

from .workspace import write_json
from .world_spec import digest

PROTOCOL = 'runtime_rubric_v1'


def calibrate(directory, api, *, maximum=6, answers=None, protocol=PROTOCOL):
    from generation.rubric import Rubric
    from generation.outcome_rubric import OutcomeRubric

    if protocol not in (PROTOCOL, 'runtime_verifier_v1'):
        raise ValueError('Unknown runtime verifier calibration protocol')
    binary = protocol == 'runtime_verifier_v1'
    if binary:
        from generation.final_verifier import FinalJudge

    directory = Path(directory)
    answers = {} if answers is None else answers
    verifier_source = inspect.getsource(Rubric.resolve)
    cache_lock = threading.Lock()
    candidates = []
    for path in sorted((directory / 'construction/generated').glob('*.json')):
        if path.name == 'quality.json':
            continue
        row = json.loads(path.read_text())
        for check in (row.get('interaction_checks') or {}).get('checks', []):
            observed = check.get('observed', {})
            if not observed.get('semantic_pending'):
                continue
            low, high = observed['lower'], observed['upper']
            if low['reward'] == high['reward'] and low['passed'] == high['passed']:
                continue  # Already decided by executable checks, not an LLM test.
            candidates.append({'task_id': row['id'], 'label': check['label'], 'source': str(path.relative_to(directory)),
                               'check': check})
    selected, labels, outcomes, tasks = [], set(), set(), set()
    while candidates and len(selected) < maximum:
        candidate = max(candidates, key=lambda c: (c['check']['expected_passed'] not in outcomes,
                         c['label'] not in labels, c['task_id'] not in tasks))
        candidates.remove(candidate)
        selected.append(candidate)
        labels.add(candidate['label']); outcomes.add(candidate['check']['expected_passed']); tasks.add(candidate['task_id'])
    output = directory / 'semantic_calibration'
    output.mkdir(exist_ok=True)

    def one(pair):
        index, candidate = pair
        check = candidate['check']
        record = {k: candidate[k] for k in ('task_id', 'label', 'source')}
        record.update(expected_passed=check['expected_passed'], expected_reward=check.get('expected_reward'))
        judge = copy(api)
        judge.logs = output / 'api' / str(index)
        trace = deepcopy(check['trace'])
        if binary:
            rubric_type, specification = FinalJudge, check['observed']['verification']
            source = inspect.getsource(FinalJudge)
        else:
            specification = check['observed']['rubric']
            rubric_type = OutcomeRubric if 'requires' in specification else Rubric
            source = verifier_source + (inspect.getsource(OutcomeRubric) if rubric_type is OutcomeRubric else '')
        key = digest({'model': api.config.model, 'reasoning': api.config.reasoning,
                      'temperature': api.config.temperature, 'verifier_source': source,
                      'verification' if binary else 'rubric': specification, 'trace': trace})
        try:
            with cache_lock:
                owner = key not in answers
                future = answers.setdefault(key, Future())
            if owner:
                try:
                    score = rubric_type(**specification).resolve(judge, trace)
                    future.set_result({'passed': score.passed, 'reward': score.reward, 'grading': trace.get('grading', [])})
                except Exception as error:
                    future.set_exception(error)
            observed = future.result()
            record.update(passed=observed['passed'], reward=observed['reward'],
                matches=observed['passed'] == check['expected_passed'] and (
                    check.get('expected_reward') is None or abs(observed['reward']-check['expected_reward']) < 1e-9),
                verdicts=observed['grading'][-1] if binary else observed['grading'][-1].get('verdicts', {}))
            trace['grading'] = observed['grading']
        except Exception as error:
            record.update(matches=False, error=f'{type(error).__name__}: {error}')
        write_json(output / f'{index}.json', {**record, 'grading': trace.get('grading', [])})
        record['details'] = f'semantic_calibration/{index}.json'
        return record

    with ThreadPoolExecutor(max_workers=min(3, max(1, len(selected)))) as pool:
        checks = list(pool.map(one, enumerate(selected)))
    for key, future in list(answers.items()):
        if future.done() and future.exception() is not None:
            answers.pop(key)  # Permit only a later bounded retry after transport failure.
    covered = True in outcomes and (not binary or False in outcomes)
    result = {'protocol': protocol, 'model': api.config.model, 'reasoning': api.config.reasoning,
              'report': f'/reports/{directory.name}/semantic_calibration.json',
              'checks': checks, 'available_semantic_checks': len(candidates)+len(selected),
              'positive_covered': True in outcomes, 'negative_covered': False in outcomes,
              'state': 'unavailable' if any(c.get('error') for c in checks) else
                       'ready' if checks and covered and all(c['matches'] for c in checks) else 'defect',
              'note': 'Agreement on bounded authored witnesses, not universal judge accuracy. Expectations and public instructions still require independent review.'}
    if not checks or not covered:
        result['error'] = ('Provide a successful and an incomplete/incorrect final-verification witness.' if binary else
                          'Provide a successful interaction witness whose result depends on the planned semantic criteria.')
    write_json(directory / 'semantic_calibration.json', result)
    return result
