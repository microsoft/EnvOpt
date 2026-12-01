"""Optional automatic analysis; direct reading never synthesizes a fake report."""
import json
import time
from contextlib import nullcontext

from evolution.api import digest
from evolution.trajectory_analysis import Analyzer, analysis_settings
from evolution.trajectories import load
from . import planning_context
from .workspace import now, write_json


def _analyze_with_transport_recovery(analyzer, rows, mappings, *, wait_for_merge=None,
                                     wait_for_transport=None, scope=None):
    """Retry transient analysis failures using only validated case/node caches."""
    attempt = 0
    while True:
        if scope is not None:
            scope.check()
        result = analyzer.run(rows, mappings)
        if scope is not None:
            scope.check()
        interruption = result.get('interruption') or {}
        coverage = result.get('coverage') or {}
        transport_failure = (result.get('state') == 'unavailable'
                       and interruption.get('type') == 'APIUnavailable'
                       and not result.get('merge_errors'))
        merge_errors = result.get('merge_errors') or []
        permitted_missing = coverage.get('unavailable') or []
        retained_refusals = (len(permitted_missing) <= analyzer.config.max_skipped_trajectories
                            and all(row.get('reason') == 'provider_refusal'
                                    for row in permitted_missing))
        merge_failure = (result.get('state') in ('partial', 'unavailable')
                         and not interruption and bool(rows)
                         and coverage.get('analyzed_trajectories', 0) + len(permitted_missing) == len(rows)
                         and coverage.get('total_trajectories') == len(rows)
                         and not coverage.get('failed') and retained_refusals
                         and bool(merge_errors)
                         and all(e.get('type') in ('ModelOutputError', 'APIUnavailable')
                                 for e in merge_errors))
        recoverable = transport_failure or merge_failure
        if not recoverable:
            return result
        if attempt == 2:
            merge_transport_failure = merge_failure and all(
                e.get('type') == 'APIUnavailable' for e in merge_errors)
            if (transport_failure or merge_transport_failure) and wait_for_transport is not None:
                write_json(analyzer.directory / f'transport_wait_{time.time_ns()}.json', {
                    'at': now(), 'state': 'waiting_same_analysis',
                    'interruption': interruption,
                    'merge_errors': merge_errors,
                    'completed_cases': coverage.get('analyzed_trajectories'),
                    'strategy': 'retain_validated_caches_and_original_analysis_deadline',
                })
                wait_for_transport(result)
                attempt = 0
                continue
            if not merge_failure or wait_for_merge is None:
                return result
            wait_for_merge(result)
            attempt = 0
            continue
        delay = 20 * (attempt + 1)
        write_json(analyzer.directory / f'transport_recovery_{time.time_ns()}.json', {
            'at': now(), 'recovery': attempt + 1, 'maximum_recoveries': 2,
            'delay_seconds': delay, 'interruption': interruption,
            'completed_cases': coverage.get('analyzed_trajectories'),
            'failure_result': result,
            'strategy': ('reuse_validated_case_and_node_caches_then_failed_merge'
                         if merge_failure else 'reuse_validated_case_cache_then_remaining_analysis'),
        })
        (scope.sleep if scope is not None else time.sleep)(delay)
        attempt += 1


def _wait_for_merge(run, result):
    from . import service_recovery
    from .resume import controller_owner, require_quiescent
    import os

    if controller_owner(run) != os.getpid():
        raise ValueError('Analysis retry requires the original controller lock')
    state = run.meta['evolution']
    if state.get('phase') != 'analyzing' or state.get('active_job'):
        raise ValueError('Analysis retry cannot replace a different active stage')
    job = json.loads((run.root / '.service/jobs' / f"{state['last_job']}.json").read_text()) if state.get('last_job') else None
    require_quiescent(run, job)
    write_json(run.root / '.service/service_failures' / f'{time.time_ns()}.json', {
        'at': now(), 'iteration': state['completed'],
        'action': 'wait_then_retry_same_analysis_merge', 'failure_result': result,
    })
    service_recovery.wait(run, RuntimeError('Analysis merge unavailable after bounded corrections; retain all source coverage checks and validated caches'))
    state['phase'] = 'analyzing'
    run.note(evolution=state, phase='editing')


def prepare(run, state, api, config, allowed, *, enabled):
    checkpoint = state['last_job'] or 'baseline'
    if not enabled:
        if any((run.root / 'evolve_context/analysis').iterdir()):
            raise ValueError('Direct-reading run contains prior analysis; do not reuse a contaminated session')
        state.update(analysis_checkpoint=checkpoint, analysis_name=None, analysis_version='disabled_v1')
        return {'state': 'disabled', 'domains': []}  # Controller marker, never a published analysis.
    name = f"round_{state['completed']-1:03d}" if state['last_job'] else 'baseline'
    version = digest(analysis_settings(api.config, config))[:16]
    if state.get('analysis_checkpoint') != checkpoint or state.get('analysis_version') != version:
        source = run.root / '.service/baseline/eval_cases.json'
        if state['last_job']:
            job = json.loads((run.root / '.service/jobs' / f"{state['last_job']}.json").read_text())
            source = run.root / '.service/evaluations' / job['id'] / 'eval/eval_cases.json'
        if not source.resolve().is_relative_to(run.root):
            raise ValueError('Current checkpoint evaluation must belong to this run')
        rows, mappings = load(source, benchmark=state['setting'].get('targets', state['setting']['benchmark']), allowed_cases=allowed)
        output = run.root / '.service/analyses' / name / version
        from . import service_recovery, stage_budget
        fixed = stage_budget.fixed(run)
        budget = (stage_budget.api_scope(api, stage_budget.deadline(run, 'analysis', 7200), 'analysis')
                  if fixed else nullcontext(None))
        with budget as scope:
            if config.scope == 'per_benchmark':
                from .analysis_suite import run_suite
                result = run_suite(api, output, rows, mappings, config)
            else:
                wait_for_merge = (lambda result: _wait_for_merge(run, result)) if not fixed and service_recovery.enabled(run) else None
                wait_for_transport = (lambda result: scope.sleep(60)) if fixed and service_recovery.enabled(run) else None
                result = _analyze_with_transport_recovery(Analyzer(api, output, config=config), rows, mappings,
                                                        wait_for_merge=wait_for_merge,
                                                        wait_for_transport=wait_for_transport, scope=scope)
        if result['state'] not in ('ready', 'ready_with_unavailable'):
            raise RuntimeError(f'Incomplete trajectory analysis: {output}')
        planning_context.publish_analysis(run, output, name)
        state.update(analysis_checkpoint=checkpoint, analysis_name=name, analysis_version=version)
    return json.loads((run.root / 'evolve_context/analysis' / name / 'merge_report.json').read_text())
