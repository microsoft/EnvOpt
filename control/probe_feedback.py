"""Publish every completed candidate's probe evidence for on-demand planning."""
from collections import Counter
from pathlib import Path
import json

from .behavior_probe import visible_evidence
from .workspace import write_json


def _read(path, boundary):
    path = Path(path)
    if path.is_symlink() or not path.resolve().is_relative_to(boundary.resolve()):
        raise ValueError('Probe evidence must remain inside its recorded run directory')
    return json.loads(path.read_text())


def publish(run, journal, directory):
    """One compact index; one projected file per actual probe, not per episode.

    Include rejected/uniform candidates and earlier repaired submissions. No
    model calls, new sampling or reinterpretation of historical grades.
    """
    iteration = journal['iteration']
    output = directory / 'probes'
    selected = Counter((t['construction_pass'], t['row']['spec']['environment']['id'])
                       for t in journal['tasks'])
    candidates = []
    for turn in journal['passes']:
        items = {i['environment']: i for i in turn['plan']['items']}
        results = {r['environment']: r for r in turn['results']}
        for name in items:
            sampling = items[name]['sampling']
            parameters = sampling.get('parameters', {}) if items[name]['action'] == 'pause' else sampling['parameters']
            pass_index = turn['index']
            base = run.out / 'generation' / f'{iteration:03d}' / 'passes' / f'{pass_index:02d}' / name
            result = results.get(name)
            if result is None:
                saved = base / 'result.json'
                result = (_read(saved, run.out / 'generation') if saved.is_file()
                          else {'environment': name, 'state': 'pending'})
            probes, seen = [], set()
            sources = [(f.parent.name, f, None) for f in sorted(base.glob('submission_*/behavior_probe.json'))]
            measured = result.get('behavior_probe') or {}
            if measured.get('details'):
                sources.append(('accepted', run.root / measured['details'] / 'result.json', result))
            for submission, source, reviewed in sources:
                boundary = run.root / '.service/behavior_probes' if reviewed is not None else run.out / 'generation'
                evidence = _read(source, boundary)
                reference = evidence.get('environment') or {}
                if reference.get('id') != name:
                    raise ValueError('Candidate and probe environment disagree')
                identity = (evidence.get('details') or str(source), evidence.get('task_id'), reference.get('sha256'))
                if identity in seen:
                    continue
                seen.add(identity)
                if reviewed is None:
                    report = source.parent / 'result.json'
                    reviewed = _read(report, run.out / 'generation') if report.is_file() else {}
                identity = f'p{pass_index:02d}.{name}.{submission}'
                relative = f'iterations/{iteration:03d}/probes/{identity}.json'
                projected = visible_evidence(evidence)
                projected.pop('details', None)
                projected.update(id=identity, construction_pass=pass_index,
                    candidate_state=result['state'], review_state=reviewed.get('state'),
                    parameters=parameters, review=reviewed.get('review', {}))
                destination = output / (identity+'.json')
                if not destination.is_file() or _read(destination, directory) != projected:
                    write_json(destination, projected)
                probes.append({'id': identity, 'path': relative, 'environment_version': reference,
                               'task_id': evidence.get('task_id'), 'summary': evidence.get('summary', {}),
                               'review_state': reviewed.get('state')})
            candidates.append({'environment': name, 'construction_pass': pass_index, 'state': result['state'],
                'selected_tasks': selected[(pass_index, name)], 'parameters': parameters,
                'review': result.get('review', {}), 'error': result.get('error'),
                'selection_feedback': result.get('selection_feedback'), 'probes': probes})
    value = {'format': 'envopt.probe_index.v1', 'iteration': iteration, 'candidates': candidates,
             'note': 'Env-level representative evidence for the recorded configuration/checkpoint, not per-Task admission. '
                     'Read behavior and ending reasons before allocation; missing probes remain explicit.'}
    write_json(directory / 'probe_index.json', value)
    return value
