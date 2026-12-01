"""Bounded same-iteration planning and verified fresh-task assembly."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import threading
import time
from types import SimpleNamespace

from . import capabilities, construction, planner, planning_context, task_versions, world_reviewer
from .environment_generation import Generator
from .workspace import copy_inputs, write_json
from lab.configuration import construction_limits
from evolution.components import from_profile, resolve, linked_contract

PROTOCOL = 'target_distribution_v1'


def _one_pass_decided(journal):
    return (not resolve(journal.get('components'))['iterative_refine']
            and len(journal.get('passes', [])) == 1 and journal['passes'][0]['complete'])


class GenerationPaused(RuntimeError):
    """Retain accepted Tasks when construction or final validation cannot finish."""


class ConstructionBudgetExhausted(GenerationPaused):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def use_accepted_after_budget(profile, journal, error):
    """Record a quantity exception; all candidate and final checks still apply."""
    if not profile['evolver']['construction_budget'].get('allow_underfilled_on_budget_exhaustion', False):
        return False
    if not journal['tasks']:
        return False
    if isinstance(error, ConstructionBudgetExhausted):
        reason = error.reason
    elif isinstance(error, planner.PlanningBlocked):
        reason = 'planning_blocked'
    elif isinstance(error, planner.PlannerBudgetExhausted):
        reason = 'planner_budget'
    elif isinstance(error, TimeoutError) and time.time() >= journal['deadline_epoch']:
        reason = 'time_budget'
    else:
        return False
    journal['budget_fallback'] = {'reason': reason, 'detail': str(error)[:1200],
        'at_epoch': time.time(), 'target': journal['target'],
        'requested_minimum_tasks': journal['minimum_tasks'],
        'accepted_at_exhaustion': len(journal['tasks'])}
    return True


def _resume_planner_budget(profile, journal):
    if (not journal.get('budget_fallback') and journal.get('state') == 'paused'
            and journal.get('pause_reason') in (
                'TimeoutError: Planner exhausted its total session budget, including corrections',
                'PlannerBudgetExhausted: Planner exhausted its total session budget, including corrections')):
        return use_accepted_after_budget(profile, journal, planner.PlannerBudgetExhausted(
            'Planner exhausted its total session budget, including corrections'))
    return False


def _read(path, default):
    return json.loads(path.read_text()) if path.is_file() else deepcopy(default)


def planning_capacity(journal, limits, *, max_selected=None):
    """Cap the requested allocation BEFORE asking the Planner for an exact plan."""
    accepted = len(journal['tasks'])
    remaining = max(0, limits['max_candidates'] - journal['candidate_starts'])
    capacity = 10 * remaining
    if max_selected is not None:
        allocations = Counter(t['row']['spec']['environment']['id'] for t in journal['tasks'])
        headroom = [max(0, 10-n) for n in allocations.values()]
        headroom += [10] * max(0, max_selected-len(allocations))
        capacity = sum(sorted(headroom, reverse=True)[:remaining])
    requested = min(journal['target']-accepted, capacity)
    minimum = limits.get('minimum_tasks', journal['target'])
    if requested <= 0 or accepted + requested < minimum:
        raise ConstructionBudgetExhausted('candidate_budget',
            f'Remaining candidate capacity cannot reach {minimum} Tasks: '
            f'{accepted} accepted, {remaining} starts left, at most {capacity} additional Tasks; '
            'accepted Tasks retained')
    return requested, remaining


def _lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
    temporary.replace(path)


def invalidate_version(run, journal, reference, *, reason, evidence):
    """Withdraw a confirmed defective version before RL, preserving its Tasks.

    The maintenance caller must hold this run's controller lock. This is not
    permission to discard low-reward data or reset construction budgets.
    """
    if not isinstance(reason, str) or not reason.strip() or not isinstance(evidence, str) or not evidence.strip():
        raise ValueError('Version invalidation requires a concrete reason and evidence')
    removed = [t for t in journal['tasks'] if t['row']['spec']['environment'] == reference]
    if not removed:
        if any(v['environment'] == reference for v in journal.get('invalidations', [])):
            return 0
        raise ValueError('Only an actually selected frozen version can be invalidated')
    record = {'environment': deepcopy(reference), 'reason': reason, 'evidence': evidence,
              'at_epoch': time.time(), 'tasks': deepcopy(removed)}
    journal.setdefault('invalidations', []).append(record)
    journal['tasks'] = [t for t in journal['tasks'] if t['row']['spec']['environment'] != reference]
    journal['state'] = 'paused'
    catalog = _read(run.env / 'catalog.json', [])
    entry = next(e for e in catalog if e['id'] == reference['id'])
    entry.setdefault('invalidated_versions', {})[reference['sha256']] = {'reason': reason, 'evidence': evidence}
    code = run.env / 'versions' / reference['sha256'] / (reference['id']+'.py')
    if entry.get('source_sha256') == hashlib.sha256(code.read_bytes()).hexdigest():
        entry.update(sampling_enabled=False, pause_reason=reason)
    write_json(run.env / 'catalog.json', catalog)
    return len(removed)


def _unresolved_invalidations(journal):
    current = {t['row']['spec']['environment']['id'] for t in journal['tasks']}
    return [v for v in journal.get('invalidations', []) if v['environment']['id'] not in current]


def _blocked_versions(run):
    return {(e['id'], version) for e in _read(run.env / 'catalog.json', [])
            for version in e.get('invalidated_versions', {})}


def selection(journal, batch_size):
    actual = Counter(t['row']['spec']['environment']['id'] for t in journal['tasks'])
    planned, latest, duplicates = Counter(), {}, Counter()
    for turn in journal['passes']:
        for item in turn['plan']['items']:
            planned[item['environment']] += item['sampling']['count']
            latest[item['environment']] = {'action': item['action'], 'state': 'pending'}
        for result in turn['results']:
            latest[result['environment']]['state'] = result['state']
            if result.get('selection_feedback'):
                latest[result['environment']].update(state='no_learning_signal', selection_feedback=result['selection_feedback'])
            duplicates[result['environment']] += result.get('duplicates_dropped', 0)
    for revoked in _unresolved_invalidations(journal):
        latest[revoked['environment']['id']]['state'] = 'invalidated'
    count = sum(actual.values())
    return {'protocol': PROTOCOL, 'target': journal['target'], 'planned': sum(planned.values()),
            'minimum_tasks': 1 if journal.get('budget_fallback') else journal.get('minimum_tasks', journal['target']),
            'requested_minimum_tasks': journal.get('minimum_tasks', journal['target']),
            **({'budget_fallback': deepcopy(journal['budget_fallback'])} if journal.get('budget_fallback') else {}),
            'selected': count, 'missing': journal['target']-count, 'available': count, 'batch_size': batch_size,
            'tasks_per_update': [min(batch_size, count-i) for i in range(0, count, batch_size)],
            'ready_environments': len(actual), 'construction_passes': len(journal['passes']),
            'allocation_scope': 'Candidate allocations include refills; selected counts distinct accepted Tasks.',
            'per_environment': [{'environment': name, **latest[name], 'planned': planned[name],
                'actual': actual[name], 'duplicates_dropped': duplicates[name], 'batch_alignment_dropped': 0}
                for name in planned],
            'failed_candidates': [name for name, value in latest.items() if value['state'] not in ('ready', 'paused')]}


def _feedback(journal, directory):
    rows = selection(journal, 8)
    failures = []
    for turn in journal['passes']:
        for result in turn['results']:
            if result.get('selection_feedback'):
                failures.append({'environment': result['environment'], 'state': 'no_learning_signal',
                    'kind': 'learning_signal', 'reason': result['selection_feedback'],
                    'details': f'evolve_context/iterations/{directory.name}/changes.json'})
            if result['state'] not in ('ready', 'paused'):
                last = (result.get('history') or [{}])[-1]
                failures.append({'environment': result['environment'], 'state': result['state'],
                    'kind': result.get('failure_kind', 'contract_defect'),
                    **({'route': result['review']['route'], 'issues': result['review']['issues']}
                       if result.get('review', {}).get('route') else {}),
                    'reason': (result.get('error') or json.dumps(last.get('feedback', {}), ensure_ascii=False))[:1200],
                    'details': f'evolve_context/iterations/{directory.name}/changes.json',
                    **({'world_directory': result['world_directory']} if result.get('world_directory') else {})})
    failures += [{'environment': v['environment']['id'], 'state': 'invalidated', 'kind': 'contract_defect',
                  'reason': v['reason'], 'details': v['evidence'],
                  'world_directory': 'env/worlds/'+v['environment']['id']} for v in _unresolved_invalidations(journal)]
    return {'target': journal['target'], 'minimum_tasks': rows['minimum_tasks'],
            'allow_underfilled_on_budget_exhaustion': journal.get('allow_underfilled_on_budget_exhaustion', False),
            'accepted': rows['selected'], 'missing': rows['missing'],
            'accepted_by_environment': dict(Counter(t['row']['spec']['environment']['id'] for t in journal['tasks'])),
            'accepted_capabilities': sorted({c for t in journal['tasks'] for c in t.get('capabilities', [])}),
            'edited_environments': journal['edited_environments'], 'failures': failures,
            **({'service_recoveries': journal['service_recoveries']} if journal.get('service_recoveries') else {}),
            **({'probe_adjustment': journal['probe_review']} if journal.get('probe_review') else {}),
            **({'probe_index': f'evolve_context/iterations/{directory.name}/probe_index.json'}
               if (directory / 'probe_index.json').is_file() else {}),
            'per_environment': rows['per_environment'],
            'details': f'evolve_context/iterations/{directory.name}/changes.json'}


def _promote(run, item, result, iteration):
    catalog = {r['id']: r for r in _read(run.env / 'catalog.json', [])}
    name = item['environment']
    if item['action'] == 'pause':
        catalog[name].update(sampling_enabled=False, pause_reason=item['reason'])
    elif result['state'] == 'ready':
        copy_inputs(run.root / result['source'], run.env / 'bank' / f'{name}.py')
        rubric = item.get('specification', {}).get('rubric') or {}
        final = item.get('specification', {}).get('verification')
        semantic = isinstance(final, dict) and final.get('method') == 'llm'
        verification = 'atomic_hybrid' if semantic or rubric.get('criteria') or rubric.get('guards') else 'atomic_programmatic'
        catalog[name] = {**catalog.get(name, {}), 'id': name, 'description': item['brief'],
            'source_sha256': result['code_sha256'], 'parent': item.get('parent'), 'last_used_iteration': iteration,
            'last_change': result['change'], 'sampling': deepcopy(item['sampling']),
            'validation': verification, 'sampling_enabled': True,
            'review_protocol': result['review_protocol'], 'review_guide_sha256': result['review_guide_sha256'],
            **({'target': deepcopy(item['target']), 'target_evidence_sha256': result.get('target_evidence_sha256'),
                'capability_ids': list(item['target']['capabilities'])} if linked_contract(run.root) else {})}
        catalog[name].pop('pause_reason', None)
        if item.get('specification') is not None:
            catalog[name]['specification'] = deepcopy(item['specification'])
            catalog[name]['world_directory'] = result.get('world_directory')
    write_json(run.env / 'catalog.json', list(catalog.values()))


def _candidate_input(run, journal, item):
    """Continue a rejected same-round candidate without promoting it to the bank."""
    name = item['environment']
    for invalid in reversed(_unresolved_invalidations(journal)):
        if invalid['environment']['id'] == name:
            reference = invalid['environment']
            source = run.env / 'versions' / reference['sha256'] / (name+'.py')
            evidence = run.root / invalid['evidence']
            if evidence.is_symlink() or not evidence.resolve().is_relative_to(run.root / 'evolve_context/iterations'):
                raise ValueError('Invalidation evidence must be a published iteration artifact')
            return source.read_text(), {'stage': 'invalidated_version', 'state': 'defect',
                'reason': invalid['reason'], 'details': invalid['evidence'],
                'feedback': _read(evidence, {}),
                'instruction': 'This formerly accepted version has a confirmed contract defect. Revise against the current specification and revalidate; do not retain the invalidated version.'}
    if item['action'] in ('create', 'revise'):
        for turn in reversed(journal['passes']):
            result = next((r for r in turn['results'] if r['environment'] == name), None)
            if result is None:
                continue
            if result['state'] in ('ready', 'paused'):
                break  # A newer accepted version supersedes earlier failures.
            base = run.out / 'generation' / f"{journal['iteration']:03d}" / 'passes' / f"{turn['index']:02d}" / name
            for attempt in reversed(range(result.get('attempts', 0))):
                output = base / f'attempt_{attempt}'
                source = output / 'bank' / f'{name}.py'
                if not source.is_file():
                    continue
                if (source.is_symlink() or not source.resolve().is_relative_to(base.resolve())
                        or not base.resolve().is_relative_to(run.out.resolve())):
                    raise ValueError('Rejected candidate source escapes its construction directory')
                return source.read_text(), {
                    'stage': 'previous_candidate', 'state': 'rejected',
                    'source': str(source.relative_to(run.root)),
                    'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'feedback': _read(output / 'feedback.json', {}),
                    'latest_failure': result.get('error'),
                    'instruction': 'This is unaccepted working code, not a trusted environment. Follow the current plan, preserve applicable repairs and address these findings. Full construction and review are still required.',
                }
    source = run.env / 'bank' / f'{name}.py'
    if not source.exists() and item.get('parent'):
        source = run.env / 'bank' / (item['parent']+'.py')
    return source.read_text() if source.exists() else '', None


def _reuse_ready_dataset(run, state, profile, journal):
    """Reuse a fully verified delivery after a pre-training failure.

    No author, review, probe or final-validation work is admitted here. Original
    completed receipts and frozen content must still agree byte-for-byte.
    """
    index, target = state['completed'], state['setting']['budget']
    if (journal.get('protocol') != PROTOCOL or journal.get('iteration') != index
            or target != 96 or journal.get('target') != target
            or resolve(journal.get('components')) != from_profile(profile)):
        raise ValueError('Ready dataset belongs to a different construction protocol')
    limits = construction_limits(profile, journal)
    tasks = journal['tasks']
    if not limits.get('minimum_tasks', target) <= len(tasks) <= target:
        raise GenerationPaused('Ready dataset no longer meets its authorized quantity limits')
    verify_selected_reviews(run, journal, profile['evolver']['world_agent'])
    blocked = _blocked_versions(run)
    for entry in tasks:
        spec = entry['row']['spec']
        env = spec['environment']
        if ((env['id'], env['sha256']) in blocked
                or entry['key'] != task_versions.content_key(spec)
                or task_versions.digest(run.env / 'versions' / env['sha256']) != env['sha256']):
            raise ValueError('Ready dataset contains changed or invalidated frozen content')
    ledger = [json.loads(line) for line in (run.env / 'sampling.jsonl').read_text().splitlines() if line]
    keys = [entry['key'] for entry in tasks]
    if len(set(keys)) != len(keys) or any(row['key'] in keys and row['iteration'] != index for row in ledger):
        raise ValueError('Ready dataset contains duplicate or historical Task content')
    for entry in tasks:
        if sum(row['key'] == entry['key'] and row['iteration'] == index
               and row['task_id'] == entry['row']['id']
               and row['environment'] == entry['row']['spec']['environment'] for row in ledger) != 1:
            raise ValueError('Ready dataset sampling ledger is incomplete or inconsistent')
    base = run.out / 'generation' / f'{index:03d}'
    output = base / 'final/generated'
    data = output / 'tasks.jsonl'
    quality = _read(output / 'quality.json', {})
    expected = deepcopy(tasks)
    random.Random(1000+index).shuffle(expected)
    if (quality.get('state') != 'ready' or quality.get('reset_verified') is not True
            or quality.get('accepted') != len(tasks)
            or quality.get('task_sha256') != journal.get('task_sha256')
            or hashlib.sha256(data.read_bytes()).hexdigest() != journal.get('task_sha256')
            or [json.loads(line) for line in data.read_text().splitlines() if line] != [entry['row'] for entry in expected]):
        raise ValueError('Ready final dataset differs from its completed verification receipt')
    return output, [r for turn in journal['passes'] for r in turn['results']], run.root / journal['passes'][0]['planning_output']


def construct(run, state, report, api, review_api, profile, *, corpus=None):
    from evolution.components import native
    if native(run.root):
        from .native_construction import construct as autonomous
        return autonomous(run, state, report, profile)
    world = profile['evolver'].get('world_agent') or {}
    saved = _read(run.out / 'generation' / f"{state['completed']:03d}" / 'construction.json', {})
    from . import stage_budget
    fixed_budget = stage_budget.fixed(run)
    if saved.get('state') == 'ready' and world_reviewer.enabled(world):
        return _reuse_ready_dataset(run, state, profile, saved)
    if saved and fixed_budget:
        final = stage_budget.saved(run, 'finalization')
        if final:
            stage_budget.remaining(final['deadline_epoch'], 'finalization')
        if time.time() >= saved['deadline_epoch'] and not saved.get('tasks'):
            raise stage_budget.StageBudgetExhausted('Construction deadline exhausted with no accepted Tasks')
    if saved and world_reviewer.enabled(world):
        policy = _read(run.root / '.service/service_retry_policy.json', {})
        if (policy.get('construction_deadline_policy') == 'fixed_v1'
                and not saved.get('budget_fallback') and time.time() >= saved['deadline_epoch']
                and use_accepted_after_budget(profile, saved, ConstructionBudgetExhausted(
                    'time_budget', 'Fixed construction budget exhausted; finalize retained acceptance'))):
            write_json(run.out / 'generation' / f"{state['completed']:03d}" / 'construction.json', saved)
        _resume_planner_budget(profile, saved)
        limits = construction_limits(profile, saved)
        enough = limits.get('minimum_tasks', 96) <= len(saved['tasks']) <= 96
        decided = _retained_probe_decision(saved) is not None or _one_pass_decided(saved)
        if saved.get('state') == 'ready' or (decided and enough) or (saved.get('budget_fallback') and enough):
            if not enough:
                raise GenerationPaused('Ready dataset no longer meets its authorized quantity limits')
            if decided or saved.get('state') == 'ready':
                verify_selected_reviews(run, saved, world)
            evidence = SimpleNamespace(cfg=world['behavior_probe'],
                representative=profile['rl'].get('user_end_protocol') == 'dialogue_v2')
            return _construct(run, state, report, api, review_api, profile, corpus=corpus, probe=evidence)
    if profile['evolver'].get('world_agent', {}).get('behavior_probe'):
        from .behavior_probe import PolicyProbe
        with PolicyProbe(run, state, profile) as probe:
            return _construct(run, state, report, api, review_api, profile, corpus=corpus, probe=probe)
    return _construct(run, state, report, api, review_api, profile, corpus=corpus)


def _retained_probe_decision(journal):
    """A pass decision accepts the retained subset, never its withdrawn families."""
    passes = journal.get('passes', [])
    if not passes or not passes[-1]['complete']:
        return None
    decision = journal.get('probe_reviews', {}).get(str(passes[-1]['index']))
    if decision is not None:
        withdrawn = {item['environment'] for item in decision['refine']}
        if any(t['row']['spec']['environment']['id'] in withdrawn for t in journal['tasks']):
            raise GenerationPaused('Planner-withdrawn environment remains in the selected dataset')
    return decision


def verify_selected_reviews(run, journal, config):
    """No quantity, refill, Planner decision or resume can waive acceptance."""
    accepted = {}
    for turn in journal['passes']:
        items = {i['environment']: i for i in turn['plan']['items']}
        for result in turn['results']:
            accepted[(turn['index'], result['environment'])] = (items[result['environment']], result)
    checked = {}
    for entry in journal['tasks']:
        key = (entry['construction_pass'], entry['row']['spec']['environment']['id'])
        if key not in checked:
            item, result = accepted[key]
            if result['state'] != 'ready':
                raise GenerationPaused('Selected candidate did not pass independent acceptance')
            world_reviewer.verify_acceptance(run, item, result, config)
            checked[key] = {r['id']: r for r in task_versions.preserve(run, result)}
        if checked[key].get(entry['row']['id']) != entry['row']:
            raise GenerationPaused('Selected Task differs from its reviewed candidate')
    if not _one_pass_decided(journal) and _retained_probe_decision(journal) is None:
        raise GenerationPaused('Final selected distribution lacks a completed current-pass Planner decision')


def _construct(run, state, report, api, review_api, profile, *, corpus=None, probe=None):
    """Aim for 96 Tasks, accepting the saved minimum without padding or weaker checks."""
    from lab.rl.execution import RequestScope

    index, target = state['completed'], state['setting']['budget']
    if target != 96:
        raise ValueError('The target-distribution cohort requires a 96-Task planning target')
    directory = run.root / 'evolve_context/iterations' / f'{index:03d}'
    base = run.out / 'generation' / f'{index:03d}'
    journal_path = base / 'construction.json'
    limits = profile['evolver']['construction_budget']
    components = from_profile(profile)
    iterative = components['iterative_refine']
    world_config = profile['evolver'].get('world_agent') or {}
    session_review = world_reviewer.enabled(world_config)
    minimum = limits.get('minimum_tasks', target)
    if type(minimum) is not int or not 1 <= minimum <= target:
        raise ValueError('Invalid minimum accepted Task count')
    journal = _read(journal_path, {'protocol': PROTOCOL, 'iteration': index, 'target': target, 'passes': [],
        'components': components,
        'minimum_tasks': minimum,
        'tasks': [], 'candidate_starts': 0, 'edited_environments': [], 'state': 'constructing',
        'deadline_epoch': time.time()+limits['timeout_seconds']})
    if journal['protocol'] != PROTOCOL or journal['iteration'] != index or journal['target'] != target:
        raise ValueError('Construction checkpoint belongs to a different protocol/iteration')
    if resolve(journal.get('components')) != components:
        raise ValueError('Construction resume cannot change research components')
    if not iterative and len(journal['passes']) > 1:
        raise GenerationPaused('One-pass construction cannot contain refill passes')
    limits = construction_limits(profile, journal)
    minimum = limits.get('minimum_tasks', target)
    journal['allow_underfilled_on_budget_exhaustion'] = limits.get('allow_underfilled_on_budget_exhaustion', False)
    decided = _one_pass_decided(journal) or (session_review and _retained_probe_decision(journal) is not None)
    if decided:
        journal['probe_refill_pending'] = len(journal['tasks']) < minimum
    ledger_path = run.env / 'sampling.jsonl'
    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines() if line] if ledger_path.exists() else []
    historical = {entry['key'] for entry in ledger if entry['iteration'] != index}
    keys = [entry['key'] for entry in journal['tasks']]
    if len(keys) != len(set(keys)) or historical.intersection(keys):
        raise ValueError('Resumed dataset contains duplicate or historical Task content')
    blocked = _blocked_versions(run)
    for entry in journal['tasks']:
        spec = entry['row']['spec']
        if (spec['environment']['id'], spec['environment']['sha256']) in blocked:
            raise ValueError('An invalidated version remains in the selected dataset; preserve evidence and withdraw it before resume')
        if entry['key'] != task_versions.content_key(spec) or task_versions.digest(run.env / 'versions' / spec['environment']['sha256']) != spec['environment']['sha256']:
            raise ValueError('Accepted Task content or its frozen code changed')
    if _resume_planner_budget(profile, journal):
        minimum = construction_limits(profile, journal).get('minimum_tasks', target)
    if not journal.get('budget_fallback') and len(journal['tasks']) < minimum and time.time() >= journal['deadline_epoch']:
        use_accepted_after_budget(profile, journal, ConstructionBudgetExhausted(
            'time_budget', 'Shared construction time budget exhausted; finalize retained acceptance'))
        minimum = construction_limits(profile, journal).get('minimum_tasks', target)
    scope = RequestScope()
    pending_final_review = (iterative and session_review and len(journal['tasks']) >= minimum
        and journal['passes'] and journal['passes'][-1]['complete']
        and not journal.get('probe_refill_pending')
        and str(journal['passes'][-1]['index']) not in journal.get('probe_reviews', {}))
    finalizing = (journal['state'] == 'ready' or (decided and len(journal['tasks']) >= minimum)
        or bool(journal.get('budget_fallback')) or pending_final_review)
    from . import stage_budget
    fixed_budget = stage_budget.fixed(run)
    final_deadline = None

    def final_seconds():
        nonlocal final_deadline
        if fixed_budget:
            final_deadline = stage_budget.deadline(run, 'finalization', 600)
            return stage_budget.remaining(final_deadline, 'finalization')
        return 600

    remaining_seconds = (final_seconds() if fixed_budget else
        (600 if journal.get('budget_fallback') or pending_final_review else 120)) if finalizing else max(0.001, journal['deadline_epoch']-time.time())
    scope.begin(remaining_seconds)
    timer = threading.Timer(remaining_seconds, scope.cancel)
    timer.daemon = True
    transports = [getattr(value, 'api', value) for value in (api, review_api)]
    old_scopes = [getattr(value, 'request_scope', None) for value in transports]
    for value in transports:
        value.request_scope = scope
    timer.start()

    def save():
        write_json(journal_path, journal)
        summary = selection(journal, profile['rl']['rollout_batch_size'])
        write_json(base / 'selection.json', summary)
        write_json(directory / 'generation_summary.json', summary)
        write_json(directory / 'construction.json', {'state': journal['state'], 'deadline_epoch': journal['deadline_epoch'],
            'candidate_starts': journal['candidate_starts'], **_feedback(journal, directory)})
        write_json(directory / 'changes.json', [r for turn in journal['passes'] for r in turn['results']])
        from .exposure import publish
        if linked_contract(run.root):
            publish(run, index, accepted=[{'task_id': t['row']['id'], 'environment': t['row']['spec']['environment'],
                                          'capabilities': t['capabilities']} for t in journal['tasks']])

    def decision_pending():
        return (iterative and session_review and probe is not None and len(journal['tasks']) >= minimum and journal['passes']
                and not journal.get('probe_refill_pending')
                and journal['passes'][-1]['complete']
                and str(journal['passes'][-1]['index']) not in journal.get('probe_reviews', {}))

    def review_selected(turn):
        from .probe_feedback import publish
        selected = {(t['construction_pass'], t['row']['spec']['environment']['id']) for t in journal['tasks']}
        results = {r['environment']: r for t in journal['passes'] for r in t['results']
                   if r['state'] == 'ready' and (t['index'], r['environment']) in selected}
        evidence = {'target': target, 'minimum_tasks': minimum,
            'requested_minimum_tasks': journal['minimum_tasks'],
            **({'budget_fallback': deepcopy(journal['budget_fallback'])} if journal.get('budget_fallback') else {}),
            'remaining_candidates': max(0, limits['max_candidates']-journal['candidate_starts']),
            'remaining_refills': max(0, limits['max_refills']-turn['index']),
            'require_reward_variation': probe.cfg.get('require_reward_variation', False),
            'representative_probe': probe.representative,
            'selection_feedback': {r['environment']: r['selection_feedback'] for t in journal['passes'] for r in t['results']
                                   if r.get('selection_feedback')},
            'environments': [{'environment': name, 'selected_tasks': sum(
                t['row']['spec']['environment']['id'] == name for t in journal['tasks']),
                'probe': r.get('behavior_probe', {}).get('summary'),
                'review_notes': r.get('review', {}).get('notes', []),
                **({'review': {k: r.get('review', {}).get(k) for k in ('verdict', 'route', 'checks', 'issues')}}
                   if session_review else {})} for name, r in results.items()],
            'probe_index': f'evolve_context/iterations/{index:03d}/probe_index.json'}
        if session_review:
            evidence.update(review_protocol=world_reviewer.PROTOCOL, construction_pass=turn['index'])
            evidence['allocation_signal'] = {'selected_tasks': len(journal['tasks']),
                'tasks_with_observed_probe_contrast': sum(row['selected_tasks'] for row in evidence['environments']
                    if (row['probe'] or {}).get('mixed'))}
        write_json(directory / 'probe_summary.json', evidence)
        state['phase'] = 'planning'
        run.note(evolution=state)
        decision_started = time.monotonic()
        decision_timeout = world_config['reviewer']['timeout_seconds'] if session_review else 600
        if journal.get('budget_fallback'):
            decision_timeout = min(600, profile['evolver']['session_timeout_seconds'])
        decision = planner.review_probes(run, index, evidence, materials=state['materials'],
            timeout=min(decision_timeout, scope.remaining()))
        journal['planner_seconds'] = journal.get('planner_seconds', 0)+time.monotonic()-decision_started
        journal['probe_review'] = decision
        if session_review:
            journal.setdefault('probe_reviews', {})[str(turn['index'])] = decision
        if decision['refine']:
            chosen = {r['environment'] for r in decision['refine']}
            journal.setdefault('probe_withdrawals', []).extend(
                t for t in journal['tasks'] if t['row']['spec']['environment']['id'] in chosen)
            journal['tasks'] = [t for t in journal['tasks'] if t['row']['spec']['environment']['id'] not in chosen]
        journal['probe_refill_pending'] = len(journal['tasks']) < minimum
        save()
        publish(run, journal, directory)
        if journal['probe_refill_pending'] and not evidence['remaining_refills']:
            raise ConstructionBudgetExhausted('refill_budget', 'Planner requested probe-based refinement but the original refill budget is exhausted')

    def build():
        from . import service_recovery
        service_retry = session_review and service_recovery.enabled(run)
        if service_retry and journal['passes']:
            retained = journal['passes'][-1]
            from .request_failures import classify_candidate
            for position, result in enumerate(retained['results']):
                candidate = base / 'passes' / f"{retained['index']:02d}" / result['environment']
                classified = classify_candidate(candidate, result)
                if classified is not result:
                    retained.setdefault('service_result_history', []).append(deepcopy(result))
                    retained['results'][position] = classified
            retryable = service_recovery.acceptance_wave_retries(run, index, retained,
                enough_tasks=len(journal['tasks']) >= minimum)
            if retryable:
                retained['complete'] = False
                for result in retryable:
                    result['service_retry_pending'] = True
                save()
        if len(journal['tasks']) < minimum and journal['deadline_epoch'] <= time.time():
            raise ConstructionBudgetExhausted('time_budget', 'Shared construction time budget exhausted; accepted Tasks retained')
        while len(journal['tasks']) < minimum or journal.get('probe_refill_pending') or decision_pending():
            scope.check()
            if probe is not None and probe.ready.done():
                probe.ready.result()
            if decision_pending():
                review_selected(journal['passes'][-1])
                continue
            if len(journal['tasks']) < minimum and journal['deadline_epoch'] <= time.time():
                raise ConstructionBudgetExhausted('time_budget',
                    'Final selection fell below quantity after construction deadline; accepted Tasks retained')
            turn = journal['passes'][-1] if journal['passes'] and not journal['passes'][-1]['complete'] else None
            if turn is None:
                pass_index = len(journal['passes'])
                if not iterative and pass_index:
                    raise GenerationPaused('One-pass construction completed with no trainable dataset; '
                                           'preserve results, do not repair or refill this iteration')
                if pass_index > limits['max_refills']:
                    raise ConstructionBudgetExhausted('refill_budget', 'Shared refill budget exhausted; accepted Tasks retained')
                requested, remaining_candidates = planning_capacity(journal, limits,
                    max_selected=world_config.get('max_selected_environments'))
                output = run.root / 'notes/planning' / f'{index:03d}'
                if pass_index:
                    output /= f'refill_{pass_index:02d}'
                resume_output = output.exists() and planner.can_resume_plan(run, output)
                if output.exists() and not resume_output:
                    archived = run.root / '.service/construction_abandoned' / str(time.time_ns())
                    archived.parent.mkdir(parents=True, exist_ok=True)
                    output.rename(archived)
                state['phase'] = 'planning'
                run.note(evolution=state)
                planning_started = time.monotonic()
                try:
                    rejected = {}
                    if session_review:
                        for previous_turn in journal['passes']:
                            assignments = {i['environment']: i for i in previous_turn['plan']['items']}
                            for result in previous_turn['results']:
                                if result.get('review', {}).get('route') == 'planner':
                                    rejected[result['environment']] = assignments[result['environment']]
                                else:
                                    rejected.pop(result['environment'], None)
                    plan, experience, output = planner.plan(run, iteration=index, budget=requested,
                        catalog=_read(run.env / 'catalog.json', []), report=report, materials=state['materials'],
                        timeout=min(profile['evolver']['session_timeout_seconds'], scope.remaining()),
                        environment_budget=profile['evolver']['environment_budget'],
                        feedback_contract=profile['evolver'].get('feedback_contract'),
                        experience_max_words=profile['evolver'].get('experience_max_words', 1500),
                        distribution_contract=PROTOCOL, pass_index=pass_index,
                        construction_feedback={**_feedback(journal, directory),
                            'remaining_candidates': remaining_candidates,
                            'remaining_refills': max(0, limits['max_refills']-pass_index+1)} if pass_index else None,
                        remaining_candidates=remaining_candidates,
                        world_config=profile['evolver'].get('world_agent'), minimum_tasks=minimum,
                        rejected_candidates=rejected, resume_output=resume_output)
                finally:
                    journal['planner_seconds'] = journal.get('planner_seconds', 0) + time.monotonic()-planning_started
                    save()
                planning_context.publish_plan(run, plan, experience, output, iteration=index, pass_index=pass_index)
                turn = {'index': pass_index, 'plan': plan, 'experience': experience,
                        'planning_output': str(output.relative_to(run.root)), 'results': [], 'complete': False}
                journal['passes'].append(turn)
                journal['edited_environments'] = sorted(set(journal['edited_environments']) | {
                    item['environment'] for item in plan['items'] if item['action'] in ('create', 'revise')})
                save()
            if probe is not None and probe.ready.done():
                probe.ready.result()
            state['phase'] = 'generating'
            run.note(evolution=state)
            definitions = capabilities.load(run.root) if linked_contract(run.root) else None
            if profile['evolver'].get('world_agent'):
                from .world_generation import WorldGenerator
                generator = WorldGenerator(run, api, review_api, profile['evolver']['world_agent'],
                    task_concurrency=profile['generation']['task_concurrency'], deadline=journal['deadline_epoch'],
                    cancel_event=scope.cancelled, probe=probe)
                generator.target_definitions = definitions  # Controller provenance only; never author input.
            else:
                generator = Generator(run, api, report, turn['experience'], corpus=corpus, review_api=review_api,
                    task_concurrency=profile['generation']['task_concurrency'], target_definitions=definitions)
            finished = {row['environment'] for row in turn['results'] if not row.get('service_retry_pending')}
            items = [item for item in turn['plan']['items'] if item['environment'] not in finished]

            def accept(item, result):
                name = item['environment']
                result = {**result, 'construction_pass': turn['index']}
                if result['state'] == 'ready':
                    world_reviewer.verify_acceptance(run, item, result, world_config)
                    rows = task_versions.preserve(run, result)
                    if probe is not None and (probe.cfg.get('require_reward_variation', False) or probe.representative):
                        from .behavior_probe import learning_signal_feedback
                        feedback = learning_signal_feedback(result.get('behavior_probe', {}).get('summary', {}), probe.cfg['samples'],
                            require_variation=probe.cfg.get('require_reward_variation', False), representative=probe.representative)
                        if feedback:
                            result['selection_feedback'] = feedback
                            rows = []  # Keep valid code/evidence, but do not allocate an unusable candidate.
                    blocked = _blocked_versions(run)
                    if any((r['spec']['environment']['id'], r['spec']['environment']['sha256']) in blocked for r in rows):
                        result.update(state='defect', failure_kind='invalidated_version',
                                      error='This frozen version was invalidated by confirmed evidence; revise and revalidate instead of reusing it.')
                        rows = []
                    seen = historical | {entry['key'] for entry in journal['tasks']}
                    dropped = 0
                    for row in rows:
                        key = task_versions.content_key(row['spec'])
                        if key in seen:
                            dropped += 1
                            continue
                        seen.add(key)
                        journal['tasks'].append({'row': row, 'key': key, 'construction_pass': turn['index'],
                            'source_sha256': result['code_sha256'],
                            **({'capabilities': list(item['target']['capabilities']),
                                'capability_revision': generator.target_definitions['revision'],
                                'evidence': deepcopy(item['target']['evidence'])} if linked_contract(run.root) else {})})
                    result['duplicates_dropped'] = dropped
                _promote(run, item, result, index)
                prior = next((r for r in turn['results'] if r['environment'] == name), None)
                if prior is not None:
                    if not prior.get('service_retry_pending'):
                        raise ValueError('Service retry cannot overwrite a completed candidate')
                    turn.setdefault('service_result_history', []).append(deepcopy(prior))
                    turn['results'][turn['results'].index(prior)] = result
                else:
                    turn['results'].append(result)
                save()
                print(f"ENV {name}: {result['state']}; accepted {len(journal['tasks'])}/{target}", flush=True)

            dispatch = []
            service_dispatch = set()
            for item in items:
                name = item['environment']
                candidate = base / 'passes' / f"{turn['index']:02d}" / name
                if (candidate / 'result.json').is_file():
                    saved_result = _read(candidate / 'result.json', {})
                    if service_retry:
                        from .request_failures import classify_candidate
                        saved_result = classify_candidate(candidate, saved_result)
                    pending_service = next((r for r in turn['results'] if r['environment'] == name
                                            and r.get('service_retry_pending')), None)
                    if service_retry and pending_service and service_recovery.retryable_result(saved_result):
                        dispatch.append(item)
                        service_dispatch.add(name)
                        continue
                    accept(item, saved_result)
                    continue
                if not iterative and candidate.exists():
                    result = {'environment': name, 'state': 'unavailable', 'attempts': 1,
                              'failure_kind': 'interrupted_single_pass',
                              'error': 'First-wave candidate interrupted without a completed acceptance; preserved, not resubmitted.'}
                    write_json(candidate / 'result.json', result)
                    accept(item, result)
                    continue
                if item['action'] == 'pause':
                    accept(item, {'environment': name, 'state': 'paused', 'attempts': 0, 'reason': item['reason']})
                    continue
                if probe is not None and probe.cfg.get('require_reward_variation') and item['action'] == 'retain':
                    previous = next(((t, r) for t in reversed(journal['passes'][:-1])
                        for r in t['results'] if r['environment'] == name), None)
                    if previous is not None:
                        prior_turn, prior = previous
                        old_item = next(i for i in prior_turn['plan']['items'] if i['environment'] == name)
                        if (prior.get('selection_feedback') and item['sampling']['parameters'] == old_item['sampling']['parameters']
                                and prior.get('state') == 'ready'):
                            accept(item, deepcopy(prior))
                            continue
                dispatch.append(item)
            try:
                planner.validate_start_budget([i for i in dispatch if i['environment'] not in service_dispatch],
                                              max(0, limits['max_candidates']-journal['candidate_starts']))
            except ValueError as error:
                raise ConstructionBudgetExhausted('candidate_budget', str(error)) from error
            with ThreadPoolExecutor(max_workers=api.config.concurrency) as pool:
                pending = {}
                try:
                    for item in dispatch:
                        scope.check()
                        name = item['environment']
                        candidate = base / 'passes' / f"{turn['index']:02d}" / name
                        if candidate.exists() and name not in service_dispatch:
                            candidate.rename(candidate.with_name(name+f'.interrupted-{time.time_ns()}'))
                        if name not in service_dispatch:
                            journal['candidate_starts'] += 1
                            save()
                        previous, prior_feedback = _candidate_input(run, journal, item)
                        arguments = dict(iteration=index, pass_index=turn['index'], initial_feedback=prior_feedback)
                        if name in service_dispatch:
                            arguments['service_resume'] = True
                        future = pool.submit(generator.environment, item, previous, **arguments)
                        pending[future] = item
                    for future in as_completed(pending):
                        accept(pending[future], future.result())
                except BaseException:
                    scope.cancel()
                    raise
            turn['complete'] = True
            journal['probe_refill_pending'] = False
            save()
            if service_retry and service_recovery.acceptance_wave_retries(run, index, turn,
                    enough_tasks=len(journal['tasks']) >= minimum):
                from evolution.api import APIUnavailable
                raise APIUnavailable('Independent acceptance API unavailable; preserve this assignment '
                                     'and retry incomplete service stages after cooldown, not a new candidate wave')
            if probe is not None:
                from .probe_feedback import publish
                publish(run, journal, directory)
            if iterative and probe is not None and not session_review and 'probe_review' not in journal:
                review_selected(turn)
    try:
        save()
        if not journal.get('budget_fallback'):
            try:
                build()
            except (ConstructionBudgetExhausted, planner.PlanningBlocked, TimeoutError) as error:
                if not use_accepted_after_budget(profile, journal, error):
                    raise
        if journal.get('budget_fallback'):
            if journal['passes'] and not journal['passes'][-1]['complete']:
                turn = journal['passes'][-1]
                finished = {row['environment'] for row in turn['results']}
                for item in turn['plan']['items']:
                    if item['environment'] not in finished:
                        turn['results'].append({'environment': item['environment'],
                            'state': 'unavailable', 'failure_kind': 'construction_budget',
                            'error': 'Construction budget exhausted before complete candidate admission; artifacts retained.'})
                turn.update(complete=True, stopped_on_budget=True)
            minimum = construction_limits(profile, journal)['minimum_tasks']
            journal['probe_refill_pending'] = False
            timer.cancel()
            scope.cancel()
            scope = RequestScope()
            seconds = final_seconds()
            scope.begin(seconds)
            timer = threading.Timer(seconds, scope.cancel)
            timer.daemon = True
            for value in transports:
                value.request_scope = scope
            timer.start()
            save()
            if decision_pending():
                review_selected(journal['passes'][-1])
            if not journal['tasks']:
                raise GenerationPaused('Final review left no fully accepted Tasks to train')
        if not minimum <= len(journal['tasks']) <= target:
            raise ValueError('Final Task count is outside the accepted minimum/target range')
        if session_review:
            verify_selected_reviews(run, journal, world_config)
        if probe is not None:
            probed = set()
            for turn in journal['passes']:
                for result in turn['results']:
                    measured = result.get('behavior_probe', {}).get('summary', {})
                    from .behavior_probe import learning_signal_feedback
                    informative = learning_signal_feedback(measured, probe.cfg['samples'],
                        require_variation=probe.cfg.get('require_reward_variation', False),
                        representative=probe.representative) is None
                    if result['state'] == 'ready' and measured.get('valid') == probe.cfg['samples'] and not measured.get('errors') and informative:
                        probed.update(json.loads(line)['spec']['id'] for line in
                            (run.root / result['checked_tasks']).read_text().splitlines() if line.strip())
            if any(t['row']['spec']['id'] not in probed for t in journal['tasks']):
                raise GenerationPaused('Selected environment batch lacks complete qualifying current-policy probe evidence')
        calibration_protocol = world_config.get('semantic_calibration')
        if calibration_protocol in ('runtime_rubric_v1', 'runtime_verifier_v1'):
            calibrated = set()
            for turn in journal['passes']:
                for result in turn['results']:
                    check = result.get('semantic_calibration') or {}
                    if result['state'] == 'ready' and check.get('protocol') == calibration_protocol and check.get('state') == 'ready':
                        calibrated.update(json.loads(line)['spec']['id'] for line in
                            (run.root / result['checked_tasks']).read_text().splitlines() if line.strip())
            for entry in journal['tasks']:
                spec = entry['row']['spec']
                rubric = spec.get('sampling', {}).get('rubric') or {}
                final_semantic = spec.get('sampling', {}).get('verification', {}).get('method') == 'llm'
                if (final_semantic or rubric.get('criteria') or rubric.get('guards')) and spec['id'] not in calibrated:
                    raise GenerationPaused('Selected semantic Tasks lack runtime verifier calibration; preserve and revalidate before RL')
        output = base / 'final/generated'
        selected = deepcopy(journal['tasks'])
        random.Random(1000+index).shuffle(selected)
        _lines(output / 'tasks.jsonl', [entry['row'] for entry in selected])
        verification = base / f'final_verification_{time.time_ns()}'
        if fixed_budget:
            if final_deadline is None:
                final_seconds()
            available = stage_budget.remaining(final_deadline, 'finalization') - 230
            if available <= 0:
                raise stage_budget.StageBudgetExhausted('Finalization has insufficient time for bounded CPU validation')
            quality = construction.verify_dataset(run.root, output / 'tasks.jsonl', verification,
                                                  timeout=min(120, available))
            stage_budget.remaining(final_deadline, 'finalization')
        else:
            quality = construction.verify_dataset(run.root, output / 'tasks.jsonl', verification)
        if quality['accepted'] != len(selected):
            raise ValueError('Final reconstruction did not verify every selected Task')
        write_json(output / 'quality.json', quality)
        write_json(directory / 'task_provenance.json', [{k: value for k, value in entry.items() if k != 'row'} |
            {'task_id': entry['row']['id'], 'environment': entry['row']['spec']['environment'],
             'parameters': entry['row']['spec']['sampling']['parameters']} for entry in selected])
        recorded = {entry['key'] for entry in ledger}
        ledger += [{'key': entry['key'], 'iteration': index, 'task_id': entry['row']['id'],
                    'environment': entry['row']['spec']['environment']} for entry in selected if entry['key'] not in recorded]
        _lines(ledger_path, ledger)
        journal['state'] = 'ready'
        journal['task_sha256'] = quality['task_sha256']
        save()
        return output, [r for turn in journal['passes'] for r in turn['results']], run.root / journal['passes'][0]['planning_output']
    except BaseException as error:
        journal['state'] = 'paused'
        journal['pause_reason'] = f'{type(error).__name__}: {error}'
        save()
        state['phase'] = 'generation_paused'
        run.note(evolution=state, phase='paused')
        raise
    finally:
        timer.cancel()
        for value, previous in zip(transports, old_scopes):
            value.request_scope = previous
