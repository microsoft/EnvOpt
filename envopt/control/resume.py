"""Stage-aware resume for interrupted runs."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import time

import yaml

from .iteration_state import read, sha, finalize
from .workspace import copy_inputs, now, write_json


def controller_owner(run):
    path = run.root / '.service/api_controller.lock'
    if not path.exists():
        return None
    stat = path.stat()
    key = (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino)
    for line in Path('/proc/locks').read_text().splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[1] != 'FLOCK' or fields[3] != 'WRITE':
            continue
        major, minor, inode = fields[5].split(':')
        if (int(major, 16), int(minor, 16), int(inode)) == key:
            return int(fields[4])
    return None


def evaluation_config(run, job):
    """Never resolve a benchmark alias independently of the frozen protocol."""
    from lab.benchmarks import get_adapter
    profile = json.loads((run.root / '.service/experiment_config.json').read_text())
    from lab import eval_suite
    if eval_suite.is_suite(profile['eval']):
        cfg = eval_suite.resolve_serving(run.root, deepcopy(profile), create=False)
        if eval_suite.compose(cfg['targets']) != cfg:
            raise ValueError('Inconsistent frozen joint evaluation selection')
        saved = yaml.safe_load((Path(job['out']) / 'resolved_config.yaml').read_text())['eval']
        if saved != cfg:
            raise ValueError('Job target suite differs from the frozen experiment protocol')
        return cfg['benchmark'], cfg
    cfg = deepcopy(profile['eval'])
    if 'serving_config' in cfg:
        serving = run.root / '.service/eval_serving.yaml'
        if not serving.is_file() or yaml.safe_load(serving.read_text()) != profile.get('serving'):
            raise ValueError('Frozen per-run serving settings are missing or inconsistent')
        cfg['serving_config'] = str(serving)
    name = cfg['benchmark']
    if name != get_adapter(name).name or not cfg.get(name) or cfg.get('split') != 'dev':
        raise ValueError('Evaluation requires the canonical adapter and nonempty frozen Dev config')
    saved = yaml.safe_load((Path(job['out']) / 'resolved_config.yaml').read_text())['eval']
    if saved != cfg:
        raise ValueError('Saved job evaluation settings differ from the experiment protocol')
    return name, cfg


def validate_evaluation(run, job):
    """Validate complete fixed repeats and aggregation, not the grader's decisions."""
    if job.get('run') != str(run.root):
        from .continuation import parent_evaluation_run
        parent = parent_evaluation_run(run, job)
        original = read(parent.root / '.service/jobs' / f"{job['id']}.json")
        return validate_evaluation(parent, original)
    from lab.evaluation import _read_completed_repeat, _aggregate_metrics
    name, cfg = evaluation_config(run, job)
    from lab import eval_suite
    if eval_suite.is_suite(cfg):
        result = eval_suite.validate(run.root / '.service/evaluations' / job['id'], job['checkpoint'], cfg)
        if job.get('metrics') != result['metrics']:
            raise ValueError('Job metrics differ from the native target evaluations')
        return
    directory = run.root / '.service/evaluations' / job['id'] / 'eval'
    repeats = int(cfg['num_repeats'])
    outputs = ([_read_completed_repeat(name, directory, cfg)] if repeats == 1 else
               [_read_completed_repeat(name, directory / f'repeat_{i:03d}', cfg) for i in range(repeats)])
    expected = {key: value['mean'] for key, value in _aggregate_metrics([o['metrics'] for o in outputs]).items()}
    aggregate = read(directory / 'eval_results.json', {})
    if aggregate.get('metrics') != expected or job.get('metrics') != expected:
        raise ValueError('Completed evaluation metrics do not match all fixed repeats')
    cases = read(directory / 'eval_cases.json', [])
    selection = cfg.get(name, {}).get('task_ids_by_domain', cfg['task_ids_by_domain'])
    wanted = {f'{domain}:{case}' for domain, ids in selection.items() for case in ids}
    actual = Counter((row['case_id'], row.get('repeat_index') or 0) for row in cases)
    if actual != Counter({(case, i): 1 for case in wanted for i in range(repeats)}):
        raise ValueError('Aggregated Dev feedback does not contain exactly every case/repeat')


def _released(directory):
    from lab.runtime import gpu
    record = gpu.clean("", check_only=True)
    if not record.get("clean"):
        raise ValueError(f'Local GPUs are still busy; previous job in {directory} has not released them')


def require_quiescent(run, job=None):
    owner = controller_owner(run)
    if owner not in (None, os.getpid()):
        raise ValueError('An existing controller still owns this run; observe it instead')
    address = read(run.root / '.service/lab_address.json', {})
    pid = address.get('pid')
    if pid and Path(f'/proc/{pid}').exists():
        raise ValueError('Recorded Lab PID is alive; establish its identity before resume')
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        if path.parent.name == str(os.getpid()):
            continue
        try:
            command = path.read_bytes()
        except (OSError, PermissionError):
            continue
        if (str(run.root).encode() in command and b'docker\x00run\x00' in command
                and any(role in command for role in (b'envopt-plan-', b'envopt-world-', b'envopt-review-'))):
            raise ValueError('An old Planner/Env Builder/Reviewer process still accesses this run')
    for path in (run.root / '.service/jobs').glob('*.json'):
        other = read(path)
        if other['state'] not in ('done', 'failed') and (job is None or other['id'] != job['id']):
            raise ValueError('Another nonterminal job must be reconciled before resume')
    if job:
        recovery = job.get('operator_recovery') or {}
        if recovery:
            receipt = read(run.root / recovery['receipt'], {})
            if receipt.get('uses_gpu') is False:
                pass
            elif receipt.get('lifecycle'):
                _released(run.root / receipt['lifecycle'])
            elif receipt.get('archive'):
                _released(run.root / receipt['archive'] / 'recovery_gpu_lifecycle')
            else:
                raise ValueError('Previous recovery ownership needs operator reconciliation')
        elif (Path(job['out']) / 'lease_acquired.json').exists():
            _released(Path(job['out']) / 'gpu_lifecycle')
    index = run.meta['evolution']['completed']
    probe = run.root / '.service/behavior_probes' / f'{index:03d}'
    serving = read(probe / 'serving.json', {})
    if serving and serving.get('state') != 'closed':
        _released(probe / 'gpu_lifecycle')


def inspect(run):
    """Return a small resume plan without starting services or changing files."""
    owner = controller_owner(run)
    if owner not in (None, os.getpid()):
        return {'action': 'observe', 'controller_pid': owner, 'reason': 'Controller is still active'}
    state = run.meta['evolution']
    if state.get('workflow_protocol') != 'persistent_environment_v5':
        raise ValueError('This resume path does not migrate historical workflow protocols')
    boundary = read(run.root / '.service/api_boundary.json')
    if sha(run.root / '.service/experiment_config.json') != boundary['profile_sha256']:
        raise ValueError('Resume cannot silently change experiment settings')
    n = state['completed']
    for index in (n, n - 1):
        if index < 0:
            continue
        record = read(run.root / '.service/iteration_commits' / f'{index:03d}.json')
        if record and (index == n or boundary['evolution']['completed'] < n):
            return {'action': 'finalize', 'iteration': index, 'job': record['job']}
    if boundary['evolution']['completed'] != n:
        outcome = read(run.root / 'evolve_context/iterations' / f'{n-1:03d}/outcome.json', {})
        if (boundary['evolution']['completed'] == n - 1 and state['phase'] == 'ready'
                and outcome.get('job') == state.get('last_job')):
            return {'action': 'finalize', 'iteration': n - 1, 'job': outcome['job']}
        raise ValueError('Legacy partial finalization needs explicit reconciliation; do not roll back completed work')
    jid = state.get('active_job')
    if not jid and run.meta.get('active_round') != boundary.get('active_round'):
        jobs = [read(p) for p in (run.root / '.service/jobs').glob('*.json')]
        matches = [j for j in jobs if j.get('round_id') == run.meta.get('active_round')]
        if len(matches) > 1:
            raise ValueError('Ambiguous current submission jobs; do not guess a checkpoint')
        jid = matches[0]['id'] if matches else None
    if jid:
        job = read(run.root / '.service/jobs' / f'{jid}.json')
        if (not job or job['run'] != str(run.root) or job.get('round_id') != run.meta.get('active_round')
                or job.get('resume_job', '') != (state.get('last_job') or '')):
            raise ValueError('Active job does not belong to the pending logical iteration')
        if job['state'] == 'done':
            return {'action': 'finalize', 'iteration': n, 'job': jid}
        if job.get('training_completed'):
            return {'action': 'evaluate', 'iteration': n, 'job': jid}
        journal = read(run.out / 'generation' / f'{n:03d}/construction.json', {})
        if journal.get('state') != 'ready':
            raise ValueError('Interrupted RL is missing its accepted ready dataset')
        return {'action': 'retry_training', 'iteration': n, 'job': jid}
    journal = run.out / 'generation' / f'{n:03d}/construction.json'
    if journal.is_file():
        return {'action': 'continue_construction', 'iteration': n}
    if state['phase'] == 'analyzing':
        from . import iteration_state, versioning
        iteration_state.completed(run)
        if (versioning.revision(run.root, clean=True) != boundary['revision']
                or sha(run.root / 'evolve_context/experience.md') != boundary['experience_sha256']):
            raise ValueError('Analysis resume requires unchanged completed-boundary inputs')
        return {'action': 'continue_analysis', 'iteration': n, 'job': state.get('last_job')}
    if state['phase'] == 'ready':
        return {'action': 'continue', 'iteration': n}
    raise ValueError('No retained construction exists; explicit complete-boundary rollback is required')


def _checkpoint(job):
    hf = Path(job['checkpoint'])
    output_root = hf.parent.parent
    if (hf.parent.name != 'hf' or output_root.name != f"{job['id']}-{Path(job['run']).name}"
            or Path(job.get('training_checkpoint', '')) != output_root / 'torch_dist'):
        raise ValueError('Model/optimizer checkpoints do not belong to this training job')
    if (Path(job['out']) / 'checkpoint_manifest.json').exists():
        from lab.rl.checkpoint_manifest import validate_job
        return validate_job(job)
    weights = read(hf / 'model.safetensors.index.json', {}).get('weight_map', {})
    if not weights or any(not (hf / name).is_file() or (hf / name).stat().st_size <= 0 for name in set(weights.values())):
        raise ValueError('Saved HF checkpoint is incomplete')
    if (not job.get('training_checkpoint') or not Path(job['training_checkpoint']).is_dir()
            or not any(p.is_dir() for p in Path(job['training_checkpoint']).glob('iter_*'))):
        raise ValueError('Saved optimizer checkpoint is unavailable')
    return sha(hf / 'model.safetensors.index.json')


def recover_evaluation(run, job):
    """Use fresh leases; retain valid repeats; never invoke the RL runner."""
    from lab import service
    from lab.evaluation import _read_completed_repeat, run_eval_phase, _run_repeated_eval
    from lab.feedback import publish
    _checkpoint(job)
    name, cfg = evaluation_config(run, job)
    from lab import eval_suite
    if eval_suite.is_suite(cfg):
        return _recover_suite(run, job, cfg)
    profile_sha = sha(run.root / '.service/experiment_config.json')
    cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    old_recovery = job.get('operator_recovery') or {}
    prior = {}
    if old_recovery:
        prior = read(run.root / old_recovery['receipt'], {})
        if (prior.get('checkpoint') != job['checkpoint'] or prior.get('profile_sha256') != profile_sha
                or prior.get('benchmark_adapter') != name):
            raise ValueError('Previous recovery is not bound to this checkpoint/protocol')
    canonical = run.root / '.service/evaluations' / job['id'] / 'eval'
    sources = {}
    for i in range(cfg['num_repeats']):
        directory = canonical / f'repeat_{i:03d}'
        if (not (directory / 'eval_results.json').exists() or not (directory / 'eval_cases.json').exists()
                or (directory / 'eval_infra_failure.json').exists()):
            if not prior.get('evaluation') or prior.get('eval_config_sha256') != cfg_sha:
                continue
            previous_work = (run.root / prior['evaluation']).resolve()
            if not previous_work.is_relative_to(run.root / '.service/eval_recovery'):
                raise ValueError('Previous evaluation recovery escapes this run')
            directory = previous_work / 'eval' / f'repeat_{i:03d}'
            if (not (directory / 'eval_results.json').exists() or not (directory / 'eval_cases.json').exists()
                    or (directory / 'eval_infra_failure.json').exists()):
                continue
        _read_completed_repeat(name, directory, cfg)
        sources[i] = directory
    retained = sorted(sources)
    attempt = run.root / '.service/eval_recovery' / (job['id'] + '-' + str(time.time_ns()))
    work = attempt / 'evaluation'
    record = {'pid': os.getpid(), 'job': job['id'], 'state': 'preparing', 'started_at': now(),
              'checkpoint': job['checkpoint'], 'profile_sha256': profile_sha,
              'benchmark_adapter': name, 'eval_config_sha256': cfg_sha,
              'completed_repeats': retained, 'training_repeated': False,
              'uses_gpu': len(retained) != cfg['num_repeats'],
              'evaluation': str(work.relative_to(run.root)),
              'lifecycle': str((attempt / 'gpu_lifecycle').relative_to(run.root))}
    write_json(attempt / 'job_before.json', job)
    for source, name_ in [(Path(job['out']) / 'result.json', 'result_before.json'),
                          (run.root / '.service/controller_failure.json', 'controller_failure_before.json')]:
        if source.is_file():
            copy_inputs(source, attempt / name_)
    write_json(attempt / 'receipt.json', record)
    hashes = {}
    for i in retained:
        for filename in ('eval_results.json', 'eval_cases.json'):
            source = sources[i] / filename
            hashes[str(source)] = sha(source)
            copy_inputs(source, work / 'eval' / f'repeat_{i:03d}' / filename)
    job.update(state='evaluating', operator_recovery={'kind': 'remaining_repeats_only',
               'receipt': str((attempt / 'receipt.json').relative_to(run.root))})
    job.pop('error', None)
    job.pop('traceback', None)
    service._save_job(job)
    service._record_round(job)
    previous_environment = {}
    try:
        if len(retained) == cfg['num_repeats']:
            scored = _run_repeated_eval(name, Path(job['checkpoint']), work / 'eval', cfg,
                                       cfg['num_repeats'], completed_repeats=tuple(retained))
        else:
            service._lab_env()
            with service._benchmark_environment(job['benchmark']):
                service._preflight(job['benchmark'])
                from .stage_budget import evaluation_admission
                with service._local_gpus(attempt / 'gpu_lifecycle') as pods:
                    record.update(state='evaluating', leased_pods=pods)
                    write_json(attempt / 'receipt.json', record)
                    scored = run_eval_phase(Path(job['checkpoint']), work, cfg, benchmark=name,
                                            completed_repeats=tuple(retained))
        if sha(run.root / '.service/experiment_config.json') != profile_sha:
            raise ValueError('Experiment settings changed during evaluation recovery')
        if any(sha(Path(path)) != digest for path, digest in hashes.items()):
            raise ValueError('Retained evaluation evidence changed during recovery')
        for i in range(cfg['num_repeats']):
            if i in sources and sources[i] == canonical / f'repeat_{i:03d}':
                continue
            target = canonical / f'repeat_{i:03d}'
            if target.exists():
                archived = attempt / 'previous' / target.name
                archived.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(target), str(archived))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(work / 'eval' / target.name), str(target))
        for name_ in ('eval_results.json', 'eval_cases.json', 'case_groups.json', 'eval_infra_failure.json'):
            target = canonical / name_
            if target.exists():
                archived = attempt / 'previous' / name_
                archived.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(target), str(archived))
            source = work / 'eval' / name_
            if source.exists():
                copy_inputs(source, target)
        job['metrics'] = scored['metrics']
        validate_evaluation(run, job)
        public_eval = Path(job['out']) / 'eval'
        if public_eval.exists():
            copy_inputs(public_eval, attempt / 'previous_public_eval')
        publish(canonical, public_eval, job['metrics'],
                include_tool_events=run.meta['evolution']['setting'].get('include_tool_events', False))
    except BaseException as error:
        job.update(state='failed', error=f'{type(error).__name__}: evaluation recovery incomplete')
        service._save_job(job)
        service._record_round(job)
        record.update(state='failed', error_type=type(error).__name__, finished_at=now())
        write_json(attempt / 'receipt.json', record)
        raise
    finally:
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    job.update(state='done', traces=str(Path(job['out']) / 'eval'))
    service._save_job(job)
    service._record_round(job)
    write_json(Path(job['out']) / 'result.json', service._public_job(job))
    record.update(state='complete', finished_at=now(), leases_released=True)
    write_json(attempt / 'receipt.json', record)
    return job


def _recover_suite(run, job, cfg):
    """Keep suite evidence in place and acquire a fresh lease only for missing work."""
    from lab import service, eval_suite
    from lab.feedback import publish
    from lab.evaluation import _read_completed_repeat
    canonical = run.root / '.service/evaluations' / job['id']
    binding = canonical / 'suite.json'
    if binding.exists() and read(binding) != eval_suite._binding(job['checkpoint'], cfg):
        raise ValueError('Retained suite differs from its checkpoint/protocol')
    sources = eval_suite.completed_sources(canonical, cfg)
    need_gpu = False
    protected = {}
    for name, child in cfg['targets'].items():
        path = canonical / 'targets' / name / 'eval'
        if name in sources:
            for filename in ('eval_cases.json', 'eval_results.json'):
                protected[str(path / filename)] = sha(path / filename)
            continue
        for i in range(child['num_repeats']):
            repeat = path / f'repeat_{i:03d}' if child['num_repeats'] > 1 else path
            if (repeat / 'eval_results.json').is_file():
                _read_completed_repeat(child['benchmark'], repeat, child)
                for filename in ('eval_cases.json', 'eval_results.json'):
                    protected[str(repeat / filename)] = sha(repeat / filename)
            else:
                need_gpu = True
    attempt = run.root / '.service/eval_recovery' / (job['id'] + '-' + str(time.time_ns()))
    profile_sha = sha(run.root / '.service/experiment_config.json')
    record = {'pid': os.getpid(), 'job': job['id'], 'state': 'preparing', 'started_at': now(),
              'checkpoint': job['checkpoint'], 'profile_sha256': profile_sha, 'training_repeated': False,
              'uses_gpu': need_gpu, 'completed_targets': list(sources),
              'lifecycle': str((attempt / 'gpu_lifecycle').relative_to(run.root))}
    write_json(attempt / 'job_before.json', job)
    write_json(attempt / 'protected.json', protected)
    write_json(attempt / 'receipt.json', record)
    job.update(state='evaluating', operator_recovery={'kind': 'remaining_targets_only',
               'receipt': str((attempt / 'receipt.json').relative_to(run.root))})
    job.pop('error', None)
    job.pop('traceback', None)
    service._save_job(job)
    previous = {}
    try:
        if need_gpu:
            service._lab_env()
            from .stage_budget import evaluation_admission
            with service._local_gpus(attempt / 'gpu_lifecycle') as pods:
                record.update(state='evaluating', leased_pods=pods)
                write_json(attempt / 'receipt.json', record)
                scored = eval_suite.run(job['checkpoint'], canonical, cfg)
        else:
            scored = eval_suite.run(job['checkpoint'], canonical, cfg)
        if (sha(run.root / '.service/experiment_config.json') != profile_sha
                or any(sha(Path(p)) != digest for p, digest in protected.items())):
            raise ValueError('Frozen profile or retained evaluation evidence changed during recovery')
        job['metrics'] = scored['metrics']
        validate_evaluation(run, job)
        publish(canonical / 'eval', Path(job['out']) / 'eval', job['metrics'],
                include_tool_events=run.meta['evolution']['setting'].get('include_tool_events', False))
    except BaseException as error:
        job.update(state='failed', error=f'{type(error).__name__}: joint evaluation recovery incomplete')
        service._save_job(job)
        service._record_round(job)
        record.update(state='failed', error_type=type(error).__name__, finished_at=now())
        write_json(attempt / 'receipt.json', record)
        raise
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    job.update(state='done', traces=str(Path(job['out']) / 'eval'))
    service._save_job(job)
    service._record_round(job)
    write_json(Path(job['out']) / 'result.json', service._public_job(job))
    record.update(state='complete', finished_at=now(), leases_released=need_gpu)
    write_json(attempt / 'receipt.json', record)
    return job


def execute(run):
    """Reconcile one stopped run under its lock; caller then enters the normal loop."""
    if controller_owner(run) != os.getpid():
        raise ValueError('Resume execution requires this process to hold the controller lock')
    action = inspect(run)
    if action['action'] == 'observe':
        raise ValueError('Run already has an active controller')
    job = read(run.root / '.service/jobs' / f"{action['job']}.json") if action.get('job') else None
    require_quiescent(run, job)
    from .loop import disk_check
    disk_check(run.root)
    event = run.root / '.service/resume_events' / str(time.time_ns())
    write_json(event / 'before.json', {'run': run.meta, 'job': job, 'action': action, 'at': now()})
    if action['action'] in ('evaluate', 'finalize'):
        if action['action'] == 'evaluate':
            job = recover_evaluation(run, job)
        existing = read(run.root / 'evolve_context/iterations' / f"{action['iteration']:03d}/outcome.json")
        finalize(run, job, iteration=action['iteration'], outcome=existing)
    elif action['action'] == 'continue_analysis':
        state = run.meta['evolution']
        state['phase'] = 'ready'
        run.note(evolution=state, phase='idle')
    elif action['action'] in ('retry_training', 'continue_construction'):
        if job and job['state'] not in ('done', 'failed'):
            from lab import service
            job.update(state='failed', error='Interrupted controller; prior resources verified released before retry')
            service._save_job(job)
            service._record_round(job)
        state = run.meta['evolution']
        state.update(phase='generation_paused')
        state.pop('active_job', None)
        run.note(evolution=state, phase='paused')
    write_json(event / 'result.json', {'action': action, 'state': 'reconciled', 'at': now()})
    return action
