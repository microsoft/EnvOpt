"""Persistent world authors with a controller-owned executable/review tool."""
import ast
from copy import copy
from dataclasses import replace
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import stat
import threading
import time

from evolution.api import ProviderRefusal

from . import construction, environment_review, world_agent, world_spec, world_reviewer
from .environment_generation import Generator, allocation
from .workspace import write_json, copy_inputs
from .request_failures import probe_request_error


class ProbeRequestError(ValueError):
    """A deterministic request defect needs repair, not a service cooldown."""

    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__(evidence['error'])


def read_regular(path, limit):
    """Never follow author-created symlinks or read unbounded/non-file inputs."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > limit:
            raise ValueError(f'Expected a bounded ordinary file: {Path(path).name}')
        value = stream.read(limit+1)
        if len(value) > limit:
            raise ValueError('File grew beyond its submission limit')
        return value.decode()


class WorldTools:
    def __init__(self, run, world, output, item, api, review_api, config, *, seconds, task_concurrency, seed, cancel_event=None, probe=None, service_resume=False):
        from lab.rl.execution import RequestScope
        self.run, self.world, self.output, self.item, self.config = run, world, output, item, config
        self.probe = probe
        from evolution.components import for_run
        self.components = for_run(run.root)
        self.single_pass_result = None
        self.specification = world_spec.packet(item, verifier_contract=config.get('verifier_contract'))
        self.scope = RequestScope()
        self.scope.begin(seconds)
        self.deadline = time.monotonic()+seconds
        transport = copy(getattr(review_api, 'api', review_api))
        transport.request_scope = self.scope
        self.reviewer = Generator(run, api, {}, '', review_api=transport, task_concurrency=task_concurrency,
                                  review_protocol=environment_review.WORLD_PROTOCOL)
        if world_reviewer.enabled(config):
            self.reviewer.review_protocol = world_reviewer.PROTOCOL
            self.reviewer.review_guide_sha256 = hashlib.sha256(
                (run.code / 'evolution/world_reviewer_guide.md').read_bytes()).hexdigest()
        self.seed, self.task_concurrency = seed, task_concurrency
        self.counts = {'checks': 0, 'reviews': 0}
        self.history, self.accepted = [], None
        self.retry_submission = None
        if service_resume:
            prior = json.loads(read_regular(output / 'result.json', 200000))
            self.counts = dict(prior['tool_counts'])
            self.history = json.loads(read_regular(output / 'tool_history.json', 1000000))
            saved = output / 'service_retry_submission.json'
            if saved.is_file():
                self.retry_submission = json.loads(read_regular(saved, 12000))
            else:
                report = self.history[-1]['report']
                if not report.startswith('/reports/') or '..' in Path(report).parts:
                    raise ValueError('Invalid retained service submission path')
                directory = output / Path(report.removeprefix('/reports/')).parent
                quality = directory / 'construction/generated/quality.json'
                tasks = directory / 'construction/generated/tasks.jsonl'
                source = directory / 'bank' / (item['environment']+'.py')
                self.retry_submission = {'directory': str(directory.relative_to(output)),
                    'source_sha256': hashlib.sha256(read_regular(source, 300000).encode()).hexdigest(),
                    'quality_sha256': hashlib.sha256(quality.read_bytes()).hexdigest(),
                    'tasks_sha256': hashlib.sha256(tasks.read_bytes()).hexdigest(),
                    'specification_sha256': world_spec.digest(self.specification), 'attempt': 0}
            if self.retry_submission['specification_sha256'] != world_spec.digest(self.specification):
                raise ValueError('Service retry cannot change the assigned contract')
        previous = output / 'previous_feedback.json'
        self.previous_reviews = [json.loads(read_regular(previous, 200000))] if previous.is_file() else []
        self.reviewed = {}
        self.acceptances = {}
        self.calibrated = {}
        self.verifier_answers = {}
        self.planner_blocker = None
        self.review_unavailable = None
        self.provider_blocker = None
        self.review_evidence = None
        from evolution.components import linked_contract
        if config.get('target_review') == 'linked_dev_v1' and linked_contract(run.root):
            from .target_evidence import review_packet
            definitions = json.loads((run.root / 'evolve_context/capabilities.json').read_text())
            self.review_evidence = review_packet(run.root, item, definitions)
        self.token = secrets.token_urlsafe(32)
        self.timer = threading.Timer(seconds, self.scope.cancel)
        self.timer.daemon = True
        self.timer.start()
        self.closed = threading.Event()
        def watch_parent():
            while not self.closed.wait(.5):
                if cancel_event is not None and cancel_event.is_set():
                    self.scope.cancel()
                    return
        self.parent_watcher = threading.Thread(target=watch_parent, daemon=True)
        self.parent_watcher.start()
        tools = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.connection.settimeout(10)
                if self.path != '/world' or self.headers.get('Authorization') != 'Bearer '+tools.token:
                    self.send_error(403)
                    return
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 < size < 1024:
                        raise ValueError('Invalid tool request size')
                    value = json.loads(self.rfile.read(size))
                    if set(value) != {'action'} or value['action'] not in ('check', 'review'):
                        raise ValueError('Only check/review of the assigned world is allowed')
                    result = tools.execute(value['action'])
                except Exception as error:
                    result = {'state': 'unavailable', 'error': f'{type(error).__name__}: {error}'}
                body = json.dumps(result, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
        self.server = HTTPServer(('127.0.0.1', 0), Handler)
        self.server.timeout = 2
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/world'

    def execute(self, action):
        self.scope.check()
        if self.provider_blocker is not None:
            return self.provider_blocker
        if not self.components['iterative_refine']:
            if self.single_pass_result is not None:
                return self.single_pass_result
            action = 'review'  # The first submission runs checks + one full acceptance.
        if self.planner_blocker is not None:
            return self.planner_blocker
        if self.review_unavailable is not None:
            return self.review_unavailable
        retry = self.retry_submission
        if retry is None and self.counts['checks'] >= self.config['max_checks']:
            return {'state': 'budget_exhausted', 'error': 'Executable submission limit reached; stop and report remaining blockers.'}
        if retry is None:
            self.counts['checks'] += 1
            directory = self.output / f"submission_{self.counts['checks']:02d}"
        else:
            retry['attempt'] += 1
            used = [int(path.name.removeprefix('service_retry_'))
                    for path in self.output.glob('service_retry_*')
                    if path.is_dir() and path.name.removeprefix('service_retry_').isdigit()]
            retry['directory_index'] = max(retry['attempt'], max(used, default=0) + 1)
            directory = self.output / f"service_retry_{retry['directory_index']:04d}"
            write_json(self.output / 'service_retry_submission.json', retry)
        directory.mkdir()
        self.accepted = None
        stage = 'executable_checks'
        try:
            source = self.world / 'environment.py'
            code = read_regular(source, 300000)
            source_hash = hashlib.sha256(code.encode()).hexdigest()
            if retry is not None and source_hash != retry['source_sha256']:
                raise ValueError('Service retry cannot silently review changed source as the old submission')
            ast.parse(code)
            report = self.world / 'implementation.md'
            notes = read_regular(report, 12000)
            if len(notes.strip()) < 40:
                raise ValueError('Maintain a concise implementation.md (design, known issues, optional improvements) before submission')
            bank = directory / 'bank'
            bank.mkdir()
            snapshot = bank / (self.item['environment']+'.py')
            snapshot.write_text(code)
            request = allocation(self.item)
            rubric = self.specification['specification'].get('rubric')
            if rubric is not None:
                request['rubric'] = rubric
                request['verifier_contract'] = self.config['verifier_contract']
            semantic = rubric is not None and bool(rubric['criteria'] or rubric['guards'])
            if self.config.get('verifier_contract') == 'final_binary_v1':
                request.update(verifier_contract='final_binary_v1', verification=self.specification['specification']['verification'])
                semantic = request['verification']['method'] == 'llm'
            if retry is None:
                quality = construction.produce(self.run.root, [request], directory / 'construction',
                    seed=self.seed, timeout=min(120, max(1, int(self.scope.remaining()))), bank=bank,
                    programmatic_only=not semantic, concurrency=self.task_concurrency, interaction_checks=True)
            else:
                retained = self.output / retry['directory'] / 'construction/generated'
                if (hashlib.sha256((retained / 'quality.json').read_bytes()).hexdigest() != retry['quality_sha256']
                        or hashlib.sha256((retained / 'tasks.jsonl').read_bytes()).hexdigest() != retry['tasks_sha256']):
                    raise ValueError('Retained executable quality or Tasks changed before service retry')
                copy_inputs(retained, directory / 'construction/generated')
                quality = json.loads((directory / 'construction/generated/quality.json').read_text())
                if quality['state'] != 'ready':
                    raise ValueError('Only a successfully checked immutable submission may retry acceptance')
            result = {'state': quality['state'], 'stage': 'executable_checks', 'quality': quality}
            if quality['state'] == 'ready' and action == 'review':
                review_key = world_spec.digest({'code': source_hash, 'specification': self.specification,
                                                'tasks': quality.get('task_sha256'),
                                                **({'target_evidence': self.review_evidence} if self.review_evidence is not None else {})})
                if retry is None and review_key not in self.reviewed and self.counts['reviews'] >= self.config['max_reviews']:
                    result = {'state': 'budget_exhausted', 'error': 'Full review limit reached; report unresolved findings to the Planner.'}
                else:
                    stage = 'contract_review'
                    review = self.reviewed.get(review_key)
                    behavior = self.probe.measure(directory, self.scope) if self.probe is not None else None
                    if review is None:
                        if retry is None:
                            self.counts['reviews'] += 1
                        if behavior is not None and behavior['summary'].get('provider_refusals'):
                            refused = next(r['provider_refusals'][0] for r in behavior['trajectories'] if r.get('provider_refusals'))
                            raise ProviderRefusal(refused['code'], refused['request_id'])
                        if behavior is not None and (bad_request := probe_request_error(behavior)):
                            raise ProbeRequestError(bad_request)
                        if behavior is not None and behavior['summary']['service_errors']:
                            raise RuntimeError('Probe has unavailable episodes; inspect behavior_probe.json, not a student failure')
                        calibration = None
                        if semantic and self.config.get('semantic_calibration') in ('runtime_rubric_v1', 'runtime_verifier_v1'):
                            from .verifier_calibration import calibrate
                            from generation import rubric as runtime_rubric
                            if Path(runtime_rubric.__file__).read_bytes() != (self.run.code / 'generation/rubric.py').read_bytes():
                                raise ValueError('Calibration must use the same rubric implementation as this run')
                            if self.config.get('verifier_contract') == 'outcome_rubric_v1':
                                from generation import outcome_rubric
                                if Path(outcome_rubric.__file__).read_bytes() != (self.run.code / 'generation/outcome_rubric.py').read_bytes():
                                    raise ValueError('Calibration must use this run\'s outcome rubric implementation')
                            if self.config.get('verifier_contract') == 'final_binary_v1':
                                from generation import final_verifier
                                if Path(final_verifier.__file__).read_bytes() != (self.run.code / 'generation/final_verifier.py').read_bytes():
                                    raise ValueError('Calibration must use this run\'s final verifier implementation')
                            profile = json.loads((self.run.root / '.service/experiment_config.json').read_text())
                            grading = profile['generation']
                            judge = copy(self.reviewer.review_api)
                            judge.config = replace(judge.config, model=grading.get('judge_model', 'gpt-6.1-terra'),
                                reasoning=grading.get('judge_reasoning', 'none'), temperature=grading.get('judge_temperature', 0),
                                max_tokens=16384, stream_json=False, timeout=min(90, judge.config.timeout), attempts=1)
                            calibration = self.calibrated.get(review_key)
                            if calibration is None:
                                calibration = calibrate(directory, judge, answers=self.verifier_answers,
                                                        protocol=self.config['semantic_calibration'])
                                if calibration['state'] != 'unavailable':
                                    self.calibrated[review_key] = calibration
                            if calibration['state'] == 'unavailable':
                                raise RuntimeError('Runtime rubric calibration API failed; see semantic_calibration.json')
                        previous_findings = self.previous_reviews + [h['review'] for h in self.history if h.get('review')]
                        if world_reviewer.enabled(self.config):
                            review, receipt = world_reviewer.review(self.run, self.item, code, directory, quality,
                                self.config, scope=self.scope, behavior=behavior, calibration=calibration,
                                previous_findings=previous_findings, implementation_notes=notes,
                                target_evidence=self.review_evidence)
                            self.acceptances[review_key] = receipt
                        else:
                            review = self.reviewer.review(self.item, code, directory, quality,
                                specification=self.specification, all_tasks=True,
                                previous_findings=previous_findings, implementation_notes=notes,
                                semantic_calibration=calibration, behavior_probe=behavior,
                                **({'review_evidence': self.review_evidence} if self.review_evidence is not None else {}))
                        self.reviewed[review_key] = review
                    result = {'state': 'defect' if review['issues'] else 'ready', 'stage': 'contract_review',
                              'quality': quality, 'review': review}
                    if behavior is not None and behavior['summary']['environment_errors']:
                        result.update(state='defect', error='Current-policy execution raised an environment error; inspect behavior_probe.json and repair the reachable implementation failure.')
                    calibration = self.calibrated.get(review_key)
                    if calibration is not None:
                        result['semantic_calibration'] = calibration
                        if calibration['state'] != 'ready':
                            result.update(state='defect', error='Runtime verifier disagrees with an authored contract witness. '
                                'Align the Planner contract, public instructions and expected behavior; do not resample or weaken the rubric to obtain acceptance.')
                    if result['state'] == 'ready':
                        if read_regular(source, 300000) != code:
                            raise ValueError('Source changed during review; submit the actual final version again')
                        self.accepted = {'environment': self.item['environment'], 'state': 'ready',
                            'code_sha256': source_hash,
                            'change': notes[:600], 'limitations': ['Maintained implementation notes: env/worlds/'+self.item['environment']+'/implementation.md'],
                            'quality': quality, 'review': review,
                            **({'review_acceptance': self.acceptances[review_key]} if world_reviewer.enabled(self.config) else {}),
                            **({'semantic_calibration': calibration} if calibration is not None else {}),
                            'review_protocol': self.reviewer.review_protocol, 'review_guide_sha256': self.reviewer.review_guide_sha256,
                            **({'behavior_probe': {k: v for k, v in behavior.items()
                                                 if k not in ('trajectories', 'representative_task')}} if behavior is not None else {}),
                            'specification_sha256': world_spec.digest(self.item['specification']),
                            'source': str(snapshot.relative_to(self.run.root)),
                            'checked_tasks': str((directory / 'construction/generated/tasks.jsonl').relative_to(self.run.root))}
        except ProviderRefusal as error:
            result = {'state': 'unavailable', 'stage': 'provider_refusal', 'error': f'ProviderRefusal: {error}',
                      'provider_code': error.code, 'route': 'planner',
                      'instruction': 'Provider refused this request. Stop this candidate; preserve evidence and allocate no Tasks. Do not retry the same request, rephrase it, change models, or alter code to evade the refusal.'}
            self.provider_blocker = result
        except ProbeRequestError as error:
            result = {'state': 'defect', 'stage': 'request_validation',
                      'request_error': error.evidence, 'error': str(error),
                      'instruction': 'The current request exceeds capacity or is malformed; waiting will not fix it. '
                          'Do not resample unchanged code/parameters. Repair target-preserving tool payloads '
                          'or request construction within the existing checks; ask the Planner if workload '
                          'parameters must change. Do not truncate history, change model/context/output limits, '
                          'weaken goals or count unavailable episodes as student failures.'}
        except (SyntaxError, ValueError, TypeError, KeyError, FileNotFoundError) as error:
            result = {'state': 'unavailable' if stage == 'contract_review' else 'defect',
                      'stage': stage, 'error': f'{type(error).__name__}: {error}'}
        except Exception as error:
            result = {'state': 'unavailable', 'stage': 'service', 'error': f'{type(error).__name__}: {error}'}
        result.update(counts=dict(self.counts), report=f'/reports/{directory.name}/result.json')
        if result['state'] != 'unavailable':
            self.retry_submission = None
        if (world_reviewer.enabled(self.config) and stage == 'contract_review'
                and result['state'] == 'unavailable' and self.provider_blocker is None):
            result['instruction'] = ('Independent review could not finish within its bounded attempt. Preserve the implementation '
                'and report this blocker; do not retry it again IN THIS ASSIGNMENT or change code to evade it. '
                'This is not a permanent environment defect: a later controller-authorized assignment may recheck retained code.')
            self.review_unavailable = result
            from .service_recovery import enabled, transient_message
            if enabled(self.run) and transient_message(result.get('error')):
                self.retry_submission = retry or {'directory': str(directory.relative_to(self.output)),
                    'source_sha256': source_hash, 'specification_sha256': world_spec.digest(self.specification),
                    'quality_sha256': hashlib.sha256((directory / 'construction/generated/quality.json').read_bytes()).hexdigest(),
                    'tasks_sha256': hashlib.sha256((directory / 'construction/generated/tasks.jsonl').read_bytes()).hexdigest(),
                    'attempt': 0}
                write_json(self.output / 'service_retry_submission.json', self.retry_submission)
        write_json(directory / 'result.json', result)
        self.history.append(result)
        write_json(self.output / 'tool_history.json', self.history)
        if not self.components['iterative_refine']:
            self.single_pass_result = {k: v for k, v in result.items() if k != 'quality'} | {
                'instruction': 'This one-pass candidate is terminal for this iteration. Preserve its code and result; '
                               'do not repair, resubmit, or request another sample. Failed candidates are excluded.'}
            return self.single_pass_result
        routed_to_planner = result.get('review', {}).get('route') == 'planner' if world_reviewer.enabled(self.config) else (
            self.config.get('target_review') == 'linked_dev_v1' and any(
                issue['dimension'] == 'target_alignment' and issue['location'].startswith('specification.')
                for issue in result.get('review', {}).get('issues', [])))
        if routed_to_planner:
            self.planner_blocker = {'state': 'needs_planner', 'counts': dict(self.counts),
                'report': result['report'], 'review': result['review'],
                'instruction': 'The current specification needs a Planner decision. Write needs_planner.md and stop; do not spend more code/review submissions on the unchanged contract.'}
            return self.planner_blocker
        return {k: v for k, v in result.items() if k != 'quality'} | {
            'executable_result': {k: result.get('quality', {}).get(k) for k in ('state', 'accepted', 'requested')},
            'instruction': result.get('instruction', 'Read the complete report for failed executable checks. All review findings are included above.')}

    def close(self):
        self.closed.set()
        self.timer.cancel()
        self.scope.cancel()
        self.server.shutdown()
        self.thread.join(timeout=135)
        self.server.server_close()
        self.parent_watcher.join(timeout=1)


class WorldGenerator:
    def __init__(self, run, api, review_api, config, *, task_concurrency=32, deadline=None, cancel_event=None, probe=None):
        self.run, self.api, self.review_api = run, api, review_api
        self.config = world_spec.validate_config(config)
        self.task_concurrency, self.deadline = task_concurrency, deadline
        self.cancel_event = cancel_event
        self.probe = probe
        from evolution.components import for_run
        self.components = for_run(run.root)

    def environment(self, item, previous, *, iteration, pass_index=None, initial_feedback=None, service_resume=False):
        name = item['environment']
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in name):
            raise ValueError('Invalid world identity')
        world = self.run.env / 'worlds' / name
        private = self.run.root / '.service/world_agents' / name
        for path in (world, private):
            if path.is_symlink():
                raise ValueError('World/session directories must be ordinary directories')
            path.mkdir(parents=True, exist_ok=True)
        output = self.run.out / 'generation' / f'{iteration:03d}' / 'passes' / f'{pass_index or 0:02d}' / name
        if service_resume:
            from .service_recovery import enabled, retryable_result
            if not enabled(self.run) or not retryable_result(json.loads(read_regular(output / 'result.json', 200000))):
                raise ValueError('Only an authorized unavailable candidate may resume in place')
            archive = output / 'service_retry_history' / f'{time.time_ns()}.json'
            write_json(archive, json.loads(read_regular(output / 'result.json', 200000)))
        else:
            output.mkdir(parents=True, exist_ok=False)
        with (private / 'author.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self._environment(item, previous, world, private, output,
                                     iteration=iteration, pass_index=pass_index or 0, initial_feedback=initial_feedback,
                                     service_resume=service_resume)

    def _environment(self, item, previous, world, private, output, *, iteration, pass_index, initial_feedback, service_resume=False):
        started = time.monotonic()
        seconds = min(self.config['timeout_seconds'], max(0, self.deadline-time.time())) if self.deadline else self.config['timeout_seconds']
        if seconds <= 0:
            raise TimeoutError('Shared construction deadline reached before world author admission')
        spec = world_spec.packet(item, verifier_contract=self.config.get('verifier_contract'))
        old_spec_path = world / 'spec.json'
        old_spec = json.loads(read_regular(old_spec_path, 200000)) if old_spec_path.is_file() else {}
        unchanged_contract = (old_spec.get('specification') == spec['specification']
            and old_spec.get('sampling', {}).get('parameters') == spec['sampling']['parameters'])
        retained_source = (world / 'environment.py').is_file()
        write_json(world / 'spec.json', spec)
        old_blocker = world / 'needs_planner.md'
        if old_blocker.exists():
            read_regular(old_blocker, 12000)  # Refuse symlinks/nonregular files.
            old_blocker.replace(output / 'previous_needs_planner.md')
        for example in spec['framework_examples']:
            if not example or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in example):
                raise ValueError('Invalid framework example name')
        source = world / 'environment.py'
        if source.is_symlink():
            raise ValueError('World source cannot be a symlink')
        if item['action'] == 'retain' or not source.exists():
            source.write_text(previous)
        write_json(output / 'spec.json', spec)
        last_feedback = private / 'last_feedback.json'
        historical_feedback = {}
        if initial_feedback or last_feedback.is_file():
            historical_feedback = initial_feedback or json.loads(last_feedback.read_text())
            write_json(output / 'previous_feedback.json', historical_feedback)
        retry_unverified = (historical_feedback.get('state') == 'unavailable' or
            historical_feedback.get('state') == 'defect' and historical_feedback.get('history') == [])
        tools = WorldTools(self.run, world, output, item, self.api, self.review_api, self.config,
            seconds=seconds, task_concurrency=self.task_concurrency, seed=1000+iteration+pass_index*1000000,
            cancel_event=self.cancel_event, probe=self.probe, service_resume=service_resume)
        failure = None
        try:
            if service_resume or item['action'] == 'retain' or (self.components['iterative_refine'] and world_reviewer.enabled(self.config) and retained_source
                                             and unchanged_contract and retry_unverified):
                tools.execute('review')
            if ((item['action'] != 'retain' or self.probe is not None) and not tools.accepted
                    and tools.planner_blocker is None and tools.review_unavailable is None
                    and tools.single_pass_result is None):
                prompt = (
                    'Implement the assigned world. Read /tools/guide.md, /world/spec.json and existing implementation.md first. '
                    'This is the current authoritative specification, even when your session has older history. '
                    f'This is the controller-authorized assignment for iteration {iteration}, pass {pass_index}. '
                    'Read /reports/previous_feedback.json as historical evidence, not current service status. '
                    'Earlier service-unavailable/no-retry instructions applied to that earlier assignment; they do not forbid '
                    'one current check/review within THIS assignment budget. Do not assume the service is fixed; use the current result. '
                    'Edit environment.py locally, keep useful tests and a concise implementation.md. '
                    'If /reports/tool_history.json exists, read its latest result first; the controller may already have reviewed retained code. '
                    'Use python /tools/world_tool.py check for executable feedback; then python /tools/world_tool.py review for full independent review. '
                    'Read every returned finding and complete report; repair confirmed blockers in this workspace and resubmit. '
                    'Nonblocking notes, including imperfect batch mixtures, are feedback for the Planner, not repair obligations. '
                    f'Limits: {self.config["max_checks"]} executable submissions, {self.config["max_reviews"]} semantic reviews, {int(seconds)} seconds total. '
                    f'Already used in this assignment: {tools.counts["checks"]} checks, {tools.counts["reviews"]} reviews; these do not reset. '
                    'older session messages and /reports/previous_needs_planner.md describe past assignments, not exhausted current limits. '
                    'Reassess any previous blocker against this specification and current feedback. '
                    'Stop only with a successful review of unchanged final code, or report an explicit blocker in needs_planner.md. '
                    'Do not search for benchmark trajectories, change the specification, weaken checks or create other environments.'
                )
                if not self.components['iterative_refine']:
                    prompt = (
                        'Implement the assigned environment in one pass. Read /tools/guide.md, /world/spec.json and '
                        'existing implementation.md first; the current specification takes precedence over older history. '
                        f'This is outer iteration {iteration}, construction pass {pass_index}. '
                        'Prepare environment.py and concise implementation.md, preserving valid public information, '
                        'tool effects, lawful alternatives and goal verification. Local implementation work before '
                        'submission is allowed. Submit once using python /tools/world_tool.py review; check is an alias '
                        'for the same complete acceptance. Read the result, leave source unchanged and stop, whether '
                        'accepted or rejected. There is no second candidate, resampling or Planner repair in this '
                        'iteration. Subsequent calls return the stored result without performing more work. '
                        'Do not seek benchmark trajectories, change the specification or other environments, or weaken '
                        'checks. Report unresolved blockers in needs_planner.md; they do not authorize another attempt. '
                        f'Total assignment budget: {int(seconds)} seconds.')
                if self.config.get('verifier_contract') in ('planned_rubric_v1', 'outcome_rubric_v1'):
                    prompt += (' Follow specification.rubric exactly. Empty criteria/guards means bool/Score only; '
                               'nonempty semantic maps require Rubric with those same strings and per-Task reference facts. '
                               'Do not implement the semantic items a second time with regex. The controller supplies the judge; '
                               'environment code makes no API calls. CPU checks report semantic score bounds, not semantic acceptance. '
                               'The independent reviewer checks the supplied interaction examples and your programmatic/semantic split.')
                if self.config.get('verifier_contract') == 'outcome_rubric_v1':
                    prompt += (' Use generation.outcome_rubric.OutcomeRubric for nonempty semantic maps, copying requires exactly. '
                               'Each auxiliary criterion depends on actual programmatic result components; missing results cannot earn language credit. '
                               'Critical task constraints remain guards; optional explanations must not veto earned outcome credit. '
                               'Use the smallest implementation preserving the assigned decision. Review notes do not require repair.')
                if self.config.get('verifier_contract') == 'final_binary_v1':
                    prompt += (' This Task uses final_binary_v1. specification.verification contains only method and success_condition, '
                               'not a rubric. Programmatic-first: check returns an actual bool for the complete core goal; '
                               'LLM mode returns generation.final_verifier.FinalJudge(facts=...) and the framework binds the '
                               'exact goal and invokes its configured judge. No Score/Rubric, fractions, auxiliary items, '
                               'weights or requires. Use LLM only for essential meaning that cannot be checked reliably in code, '
                               'never to avoid implementing state/amount/object checks. No reward for setup, queries, nonempty '
                               'text, partial steps or optional explanations. Do not retain old unnecessary requirements by '
                               'merely thresholding an old score. Preserve genuine required scope/authorization. '
                               'Use controller-supplied Tasks in validate_interaction for complete and materially incomplete '
                               'endings. Semantic CPU bounds are 0/1 possibilities, not a judge verdict or partial reward. '
                               'Calibrate positive AND negative final judgments within the existing review, with no extra stage.')
                if self.config.get('semantic_calibration') == 'runtime_rubric_v1':
                    prompt += (' Full review also calibrates bounded existing semantic-dependent witnesses using the runtime judge. '
                               'Keep the same scope/trigger in the specification, public instructions and tests; include a semantic-negative '
                               'path with otherwise valid state. Repair genuine inconsistencies, not expected labels just to fit a verdict.')
                if self.probe is not None and self.probe.representative:
                    prompt += (' Runtime contracts: dialogue_v2 and cutoff_zero_v1. Both actors can call '
                               '_envopt_end_dialogue(message) independently of success; scripted Done(text) can carry '
                               'a final public report. CPU witnesses use probe.end(actor=..., message=...). '
                               'All forced cutoffs score zero in the framework, not in your verifier. '
                               'Correct code with all-cutoff probes returns to the Planner for allocation/difficulty; '
                               'do not keep revising rewards or resampling unchanged settings.')
                if world_reviewer.enabled(self.config) and self.components['iterative_refine']:
                    prompt += (' The independent Reviewer is a separate bounded native session. Address ALL env_builder '
                               'findings together, including applicable prior counterexamples, then resubmit once. '
                               'A route=planner verdict ends this implementation loop: report all unresolved findings and stop; '
                               'never change difficulty, the contract or reward semantics on your own. '
                               'Review timeout/unavailability is not approval; preserve code and report the blocker.')
                world_agent.run(self.run, world, output, private, self.config, prompt=prompt,
                    tool_url=tools.url, tool_token=tools.token, timeout=tools.scope.remaining(), cancel_event=tools.scope.cancelled)
        except Exception as error:
            failure = f'{type(error).__name__}: {error}'
        finally:
            tools.close()
        accepted = tools.accepted
        if accepted:
            try:
                if hashlib.sha256(read_regular(source, 300000).encode()).hexdigest() != accepted['code_sha256']:
                    raise ValueError('Source changed after its last successful full review')
            except (OSError, ValueError) as error:
                accepted, failure = None, str(error)
        if accepted and not failure:
            result = {**accepted, 'world_directory': str(world.relative_to(self.run.root))}
        else:
            block = world / 'needs_planner.md'
            blocker = read_regular(block, 12000) if block.is_file() and not block.is_symlink() else None
            last = tools.history[-1] if tools.history else {}
            issues = last.get('review', {}).get('issues', [])
            diagnosis = last.get('error') or '; '.join(
                f"{issue['location']}: {issue['requirement']} Repair: {issue['fix']}" for issue in issues)
            result = {'environment': item['environment'], 'state': 'unavailable' if failure else 'defect',
                'failure_kind': 'world_author' if failure else 'contract_defect',
                'error': failure or blocker or diagnosis or 'No successful full review of final code',
                'blocker': blocker,
                **({'review': last['review']} if last.get('review') else {}),
                **({'route': tools.planner_blocker['review']['route']} if tools.planner_blocker and world_reviewer.enabled(self.config) else {})}
            if tools.review_unavailable is not None:
                result.update(state='unavailable', failure_kind='review_unavailable')
            if tools.provider_blocker is not None:
                result.update(state='unavailable', failure_kind='provider_refusal', route='planner',
                              error=tools.provider_blocker['error'], provider_code=tools.provider_blocker['provider_code'],
                              instruction=tools.provider_blocker['instruction'])
        result.update(attempts=1, seconds=time.monotonic()-started, tool_counts=tools.counts,
            world_directory=str(world.relative_to(self.run.root)),
            history=[{'feedback': {k: h[k] for k in ('stage', 'error', 'review', 'report') if k in h}}
                     for h in tools.history])
        write_json(output / 'result.json', result)
        write_json(last_feedback, {'state': result['state'], 'error': result.get('error'),
                                  'history': result['history']})
        return result
