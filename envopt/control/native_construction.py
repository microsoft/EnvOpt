"""Autonomous EC-off authoring; only mechanical delivery checks follow the agent.

One persistent native session, one round deadline and one delivery. There are no
Builder/Probe/Reviewer calls, semantic rejection, or controller-selected refills.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import random
import time

from evolution.components import from_profile, native
from generation.final_verifier import validate_plan as validate_verification
from . import capabilities, construction, planner, planning_context, planning_feedback, task_versions
from .workspace import copy_inputs, now, write_json


def _read(path, default):
    return json.loads(path.read_text()) if path.is_file() else deepcopy(default)


def _text(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 200000:
        raise ValueError(f'Delivery must be an ordinary bounded file: {path.name}')
    return path.read_text()


def validate(run, value, report, profile, *, iteration, catalog, bank):
    """Delivery/interface schema plus CR only when enabled; never semantic admission."""
    linked = from_profile(profile)['linked_feedback']
    definitions = capabilities.prepare(run.root, value.get('capability_updates', [])) if linked else None
    planner.validate_plan(value, iteration=iteration, budget=96, catalog=catalog,
        domains=None if report.get('state') == 'disabled' else [d['domain'] for d in report['domains']],
        definitions=definitions, environment_budget=profile['evolver']['environment_budget'],
        linked=linked, implementation=False, evidence_root=run.root if linked else None)
    active = [item for item in value['items'] if item['action'] != 'pause']
    if len(active) > profile['evolver']['world_agent']['max_selected_environments']:
        raise ValueError('Too many sampled environments for the saved delivery limit')
    old = {entry['id']: entry for entry in catalog}
    task_versions.digest(bank)  # Reject links before any construction or publication.
    for item in active:
        name = item['environment']
        source = bank / (name + '.py')
        _text(source)
        validate_verification(item.get('verification'))
        if item['action'] == 'retain' and hashlib.sha256(source.read_bytes()).hexdigest() != old[name]['source_sha256']:
            raise ValueError(f'{name}: changed source must be recorded as revise, not retain')
    if linked:
        previous = planning_feedback.previous_plan(run.root, iteration-1) if iteration else None
        planning_feedback.validate(value, previous)
    return definitions


def _instruction(run, state, profile):
    flags = from_profile(profile)
    return ("Create training environments and Tasks to improve the policy's capabilities on the kinds of tasks represented by the supplied Dev benchmark(s). "
        f'Dev benchmark(s): {state["setting"]["benchmark"]}. '
        f'This is iteration {state["completed"]} (zero-based), after {state["completed"]} completed train/Dev iterations. '
        'Read guide.md for the shared runtime interface and delivery format, and evolve_context/current.md for available feedback. '
        'Independently inspect, design, implement and self-test as you find useful. '
        f'Target 96 fresh Tasks, 1–10 per environment, at most {profile["evolver"]["environment_budget"]} created/revised families '
        f'and {profile["evolver"]["world_agent"]["max_selected_environments"]} sampled families. '
        'A smaller actual positive delivery is allowed. You may use up to three optional coding helpers. '
        + ('BM is enabled: the current automatic analysis/merge report is listed in current.md. ' if flags['merge_analysis'] else '')
        + ('CR is enabled: read linked_guide.md for the requirement mapping and feedback contract. ' if flags['linked_feedback'] else '')
        + 'Write source in env/bank/, your own notes/tests in notes/, and output/plan.json plus output/experience.md. '
        'Do not start training/evaluation or access external benchmark/service materials. '
        'When the delivery is ready, briefly report and stop.')


def construct(run, state, report, profile):
    from .distribution import PROTOCOL, GenerationPaused, _lines, selection
    if not native(run.root):
        raise ValueError('Native construction requires the frozen v2 EC-off contract')
    index = state['completed']
    if state['setting']['budget'] != 96 or profile['evolver']['construction_budget']['minimum_tasks'] != 1:
        raise ValueError('Native construction targets 96 and trains the actual positive delivery')
    base = run.out / 'generation' / f'{index:03d}'
    output = run.root / 'notes/planning' / f'{index:03d}'
    directory = run.root / 'evolve_context/iterations' / f'{index:03d}'
    path = base / 'construction.json'
    flags = from_profile(profile)
    journal = _read(path, {'protocol': PROTOCOL, 'components': flags,
        'iteration': index, 'target': 96, 'minimum_tasks': 1, 'state': 'constructing', 'passes': [],
        'tasks': [], 'candidate_starts': 0, 'edited_environments': [], 'attempts': [],
        'deadline_epoch': time.time()+profile['evolver']['session_timeout_seconds']})
    if any(journal.get(k) != v for k, v in {'protocol': PROTOCOL,
            'components': flags, 'iteration': index, 'target': 96, 'minimum_tasks': 1}.items()):
        raise ValueError('Native construction resume changed its frozen method/iteration contract')
    final = base / 'final/generated'

    def save():
        write_json(path, journal)
        if journal['passes']:
            summary = selection(journal, profile['rl']['rollout_batch_size'])
            summary.update(construction_mode='native_authoring', semantic_admission=False)
            write_json(base / 'selection.json', summary)
            write_json(directory / 'generation_summary.json', summary)

    if journal['state'] == 'ready':
        rows = [json.loads(line) for line in (final / 'tasks.jsonl').read_text().splitlines() if line]
        if (hashlib.sha256((final / 'tasks.jsonl').read_bytes()).hexdigest() != journal['task_sha256']
                or {r['id']: r for r in rows} != {t['row']['id']: t['row'] for t in journal['tasks']}):
            raise ValueError('Ready native data changed; never regenerate or overwrite it on resume')
        for row in rows:
            ref = row['spec']['environment']
            if task_versions.digest(run.env / 'versions' / ref['sha256']) != ref['sha256']:
                raise ValueError('Ready native environment snapshot changed')
        quality = _read(final / 'quality.json', {})
        if quality.get('task_sha256') != journal['task_sha256'] or quality.get('accepted') != len(rows):
            raise ValueError('Ready native mechanical receipt changed')
        return final, journal['passes'][0]['results'], output

    bank = base / 'workspace/bank'
    if not bank.exists():
        if path.exists():
            raise ValueError('Native interrupted workspace is missing; do not reset its work or budget')
        copy_inputs(run.env / 'bank', bank)
    output.mkdir(parents=True, exist_ok=True)
    manifest = run.root / '.service/planner_session.json'
    session = _read(manifest, {})
    model = planner.model_for_run(run)
    if session and (session.get('model') != model or session.get('base_url') != planner.BASE_URL):
        raise ValueError('Native session provider/model changed')
    metadata = _read(output / 'session.json', {'iteration': index, 'session_id': session.get('session_id'),
        'model': model, 'base_url': planner.BASE_URL, 'reasoning': 'high', 'mode': 'native_authoring',
        'started_epoch': time.time(), 'state': 'running', 'attempts': []})
    catalog = _read(run.env / 'catalog.json', [])
    instruction = journal.get('next_instruction') or _instruction(run, state, profile)
    if journal['attempts'] and journal['attempts'][-1]['state'] == 'running':
        instruction += (' Resume the interrupted work in this SAME iteration and native session. '
                        'Working files and original deadline are retained; no new training/Dev has occurred. '
                        'Finish the existing delivery, not a new construction wave.')
    save()
    try:
        while not journal.get('delivery'):
            attempt = journal['attempts'][-1] if journal['attempts'] and journal['attempts'][-1]['state'] == 'checking' else None
            if attempt is None:
                remaining = journal['deadline_epoch']-time.time()
                if remaining <= 0 or len(journal['attempts']) >= 3:
                    raise GenerationPaused('Native delivery budget exhausted; preserve files and exact session')
                number = len(journal['attempts'])
                attempt = {'attempt': number, 'state': 'running', 'started_at': now()}
                journal['attempts'].append(attempt)
                metadata['attempts'].append(attempt)
                save()
                state['phase'] = 'generating'
                run.note(evolution=state)
                metadata['session_id'] = _read(manifest, {}).get('session_id', metadata.get('session_id'))
                planner._turn(run, output, manifest, metadata, instruction,
                    timeout=max(1, math.ceil(remaining)), materials=state['materials'], native_bank=bank)
                attempt['state'] = 'checking'
                save()
            number = attempt['attempt']
            archive = base / 'submissions' / f'{number:02d}'
            archive.mkdir(parents=True, exist_ok=True)
            for filename in ('plan.json', 'experience.md', 'final.md'):
                submitted = output / filename
                if submitted.is_file() and not submitted.is_symlink() and not (archive / filename).exists():
                    copy_inputs(submitted, archive / filename)
            try:
                value = json.loads(_text(output / 'plan.json'))
                if not isinstance(value, dict):
                    raise ValueError('plan.json must contain an object')
                definitions = validate(run, value, report, profile, iteration=index, catalog=catalog, bank=bank)
                experience = _text(output / 'experience.md')
                if not experience.strip():
                    raise ValueError('Delivery notes cannot be empty')
                if flags['linked_feedback']:
                    planning_feedback.validate_experience(experience, profile['evolver'].get('experience_max_words', 1500))
                snapshot = archive / 'bank'
                if not snapshot.exists():
                    copy_inputs(bank, snapshot)
                    for filename in ('plan.json', 'experience.md', 'final.md'):
                        copy_inputs(output / filename, archive / filename)
                if task_versions.digest(snapshot) != task_versions.digest(bank):
                    raise ValueError('Submitted bank changed during mechanical verification')
                check_dir = archive / 'check'
                quality = _read(check_dir / 'generated/quality.json', None)
                if quality is None:
                    if check_dir.exists():
                        check_dir.rename(archive / f'interrupted_check_{time.time_ns()}')
                    recipe = [{'environment': item['environment'], **item['sampling'],
                        'verifier_contract': 'final_binary_v1', 'verification': item['verification']}
                        for item in value['items'] if item['action'] != 'pause']
                    quality = construction.produce(run.root, recipe, check_dir, seed=1000+index, bank=snapshot,
                        mechanical_only=True, concurrency=profile['generation']['task_concurrency'],
                        timeout=max(1, min(600, math.ceil(journal['deadline_epoch']-time.time()))))
                rows = [json.loads(line) for line in (check_dir / 'generated/tasks.jsonl').read_text().splitlines() if line]
                if quality['state'] != 'ready' and number < 2 and journal['deadline_epoch'] > time.time():
                    raise ValueError('Mechanical construction defects: ' + json.dumps(quality['defects'], ensure_ascii=False)[:12000])
            except (ValueError, KeyError, TypeError) as error:
                attempt.update(state='invalid', error=str(error), finished_at=now())
                instruction = ('Correct the existing delivery in this SAME native session within its original deadline. '
                    'The following is a mechanical interface/schema error, not semantic reviewer feedback:\n' + str(error) +
                    '\nPreserve valid work. Update output/plan.json, output/experience.md and affected source, then stop.')
                journal['next_instruction'] = instruction
                save()
                continue
            attempt.update(state='complete', finished_at=now())
            journal['delivery'] = {'archive': str(archive.relative_to(run.root)), 'plan': value,
                'experience': experience, 'quality': quality, 'definitions': definitions, 'rows': rows}
            journal.pop('next_instruction', None)
            save()

        delivery = journal['delivery']
        archive = run.root / delivery['archive']
        snapshot, value = archive / 'bank', delivery['plan']
        revision = task_versions.digest(snapshot)
        checked = archive / 'check/generated/tasks.jsonl'
        if (delivery['quality'].get('bank_sha256') != revision
                or hashlib.sha256(checked.read_bytes()).hexdigest() != delivery['quality']['task_sha256']
                or [json.loads(line) for line in checked.read_text().splitlines() if line] != delivery['rows']):
            raise ValueError('Submitted native bank/data changed after mechanical construction')
        frozen = run.env / 'versions' / revision
        if not frozen.exists():
            copy_inputs(snapshot, frozen)
        if task_versions.digest(frozen) != revision:
            raise ValueError('Frozen native bank differs from submitted bank')
        ledger_path = run.env / 'sampling.jsonl'
        ledger = [json.loads(line) for line in ledger_path.read_text().splitlines() if line] if ledger_path.exists() else []
        seen = {entry['key'] for entry in ledger if entry['iteration'] != index}
        items = {item['environment']: item for item in value['items']}
        selected, duplicates = [], {}
        for row in delivery['rows']:
            name = row['spec']['environment']['id']
            if row['id'] != row['spec']['id'] or row['spec']['environment'] != {'id': name, 'sha256': revision}:
                raise ValueError('Native checked Tasks differ from the submitted snapshot')
            key = task_versions.content_key(row['spec'])
            if key in seen:
                duplicates[name] = duplicates.get(name, 0)+1
                continue
            seen.add(key)
            item = items[name]
            selected.append({'row': row, 'key': key, 'construction_pass': 0,
                'source_sha256': hashlib.sha256((snapshot / (name+'.py')).read_bytes()).hexdigest(),
                **({'capabilities': item['target']['capabilities'], 'evidence': item['target']['evidence'],
                    'capability_revision': delivery['definitions']['revision']} if flags['linked_feedback'] else {})})
        if not 1 <= len(selected) <= 96:
            raise GenerationPaused('Native delivery has no fresh mechanically valid Tasks; no semantic refill is permitted')
        changes, entries = [], {entry['id']: entry for entry in catalog}
        for name, item in items.items():
            count = sum(t['row']['spec']['environment']['id'] == name for t in selected)
            change = {'environment': name, 'state': 'paused' if item['action'] == 'pause' else 'ready' if count else 'unavailable',
                'change': item.get('brief', value['strategy']), 'attempts': len(journal['attempts']),
                'construction_pass': 0, 'duplicates_dropped': duplicates.get(name, 0),
                'validation_mode': 'mechanical_only', 'accepted': count}
            changes.append(change)
            if item['action'] == 'pause':
                entries[name].update(sampling_enabled=False, pause_reason=item['reason'])
            elif count:
                entries[name] = {**entries.get(name, {}), 'id': name, 'description': change['change'],
                    'source_sha256': hashlib.sha256((snapshot / (name+'.py')).read_bytes()).hexdigest(),
                    'sampling': item['sampling'], 'sampling_enabled': True, 'last_used_iteration': index,
                    'verification': item['verification'], 'validation': 'mechanical_only',
                    **({'target': item['target'], 'capability_ids': item['target']['capabilities']} if flags['linked_feedback'] else {})}
        previous_bank = base / 'previous_bank'
        if not previous_bank.exists():
            (run.env / 'bank').rename(previous_bank)
        copy_inputs(snapshot, run.env / 'bank')
        write_json(run.env / 'catalog.json', list(entries.values()))
        metadata.update(state='complete', seconds=time.time()-metadata['started_epoch'], finished_at=now())
        write_json(output / 'session.json', metadata)
        planning_context.publish_plan(run, value, delivery['experience'], output, iteration=index)
        journal['tasks'] = selected
        journal['candidate_starts'] = sum(i['action'] != 'pause' for i in value['items'])
        journal['edited_environments'] = [i['environment'] for i in value['items'] if i['action'] in ('create', 'revise')]
        journal['passes'] = [{'index': 0, 'plan': value, 'results': changes, 'complete': True,
                             'planning_output': str(output.relative_to(run.root))}]
        random.Random(1000+index).shuffle(selected)
        _lines(final / 'tasks.jsonl', [t['row'] for t in selected])
        quality = construction.verify_dataset(run.root, final / 'tasks.jsonl',
            base / f'final_verification_{time.time_ns()}', mechanical_only=True)
        write_json(final / 'quality.json', quality)
        write_json(directory / 'task_provenance.json', [{k: v for k, v in t.items() if k != 'row'} |
            {'task_id': t['row']['id'], 'environment': t['row']['spec']['environment'],
             'parameters': t['row']['spec']['sampling']['parameters']} for t in selected])
        recorded = {entry['key'] for entry in ledger}
        _lines(ledger_path, ledger + [{'key': t['key'], 'iteration': index, 'task_id': t['row']['id'],
            'environment': t['row']['spec']['environment']} for t in selected if t['key'] not in recorded])
        journal.update(state='ready', task_sha256=quality['task_sha256'])
        save()
        return final, changes, output
    except BaseException as error:
        journal.update(state='paused', pause_reason=f'{type(error).__name__}: {error}')
        save()
        state['phase'] = 'generation_paused'
        run.note(evolution=state, phase='paused')
        raise
